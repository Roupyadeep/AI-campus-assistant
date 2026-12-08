import csv
import io
import re
from pathlib import Path

import joblib
from flask import Flask, jsonify, request, send_from_directory


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "campus_intent_model.pkl"
ALLOWED_EXTENSIONS = {".csv", ".docx", ".gif", ".jpeg", ".jpg", ".pdf", ".png", ".txt", ".webp"}
DATE_PATTERN = re.compile(
    r"\b(?:"
    r"\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
    r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:,?\s+\d{4})?"
    r")\b",
    re.IGNORECASE,
)
EXAM_PATTERN = re.compile(r"\b(?:exam(?:ination)?s?|midterms?|finals?|tests?)\b", re.IGNORECASE)
QUERY_STOP_WORDS = {
    "are", "exam", "exams", "find", "for", "give", "is", "me", "my", "of",
    "show", "tell", "the", "what", "when", "where", "which",
}

RESPONSES = {
    "exam": "Upload your exam timetable or notice and I can look for the dates in it.",
    "events": "Upload a campus notice or event schedule and I can look for its details.",
    "timetable": "Upload your class timetable and I can look for the relevant schedule details.",
    "facilities": "Upload a campus document and I can look for the relevant information in it.",
    "student_info": "Upload a student document and I can look for the relevant information in it.",
    "faculty": "Upload a faculty document and I can look for the relevant information in it.",
}


def extract_text(filename: str, data: bytes) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {extension or 'unknown'}")

    try:
        if extension in {".txt", ".csv"}:
            decoded = data.decode("utf-8-sig")
            if extension == ".csv":
                return "\n".join(
                    ", ".join(cell.strip() for cell in row)
                    for row in csv.reader(io.StringIO(decoded))
                )
            return decoded

        if extension == ".docx":
            from docx import Document
            from docx.opc.exceptions import PackageNotFoundError
            from zipfile import BadZipFile

            try:
                document = Document(io.BytesIO(data))
            except (BadZipFile, PackageNotFoundError) as error:
                raise ValueError(f"{filename} is not a readable DOCX file.") from error
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            table_rows = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for table in document.tables
                for row in table.rows
            ]
            return "\n".join(part for part in paragraphs + table_rows if part.strip())

        if extension == ".pdf":
            from pypdf import PdfReader
            from pypdf.errors import PdfReadError

            try:
                reader = PdfReader(io.BytesIO(data))
                pages = [page.extract_text() or "" for page in reader.pages]
            except PdfReadError as error:
                raise ValueError(f"{filename} is not a readable PDF file.") from error
            missing_text_pages = [index for index, page in enumerate(pages) if not page.strip()]
            if missing_text_pages:
                import pymupdf
                import pytesseract
                from PIL import Image

                with pymupdf.open(stream=data, filetype="pdf") as pdf:
                    for index in missing_text_pages:
                        pixmap = pdf[index].get_pixmap()
                        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
                        pages[index] = _run_ocr(image, pytesseract)
            return "\n".join(pages)

        import pytesseract
        from PIL import Image, ImageOps, UnidentifiedImageError

        try:
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        except UnidentifiedImageError as error:
            raise ValueError(f"{filename} is not a readable image.") from error
        return _run_ocr(image, pytesseract)
    except UnicodeDecodeError as error:
        raise ValueError(f"{filename} is not valid UTF-8 text.") from error
    except ImportError as error:
        raise RuntimeError(
            "A document-reading dependency is missing. Install the packages in requirements.txt."
        ) from error


def _run_ocr(image, pytesseract) -> str:
    try:
        return pytesseract.image_to_string(image)
    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError(
            "Image OCR needs Tesseract installed and available on PATH. See README.md for setup."
        ) from error
    except pytesseract.TesseractError as error:
        raise ValueError(f"Image OCR failed: {error}") from error


def find_date_details(text: str, query: str = "") -> list[str]:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    query_terms = {
        term.lower()
        for term in re.findall(r"[A-Za-z0-9]{3,}", query)
        if term.lower() not in QUERY_STOP_WORDS
    }
    document_mentions_exams = any(EXAM_PATTERN.search(line) for line in lines)
    matches = []

    for index, line in enumerate(lines):
        if not DATE_PATTERN.search(line):
            continue
        context = " | ".join(part for part in lines[max(0, index - 1):index + 2] if part)
        context_terms = {term.lower() for term in re.findall(r"[A-Za-z0-9]{3,}", context)}
        if (
            document_mentions_exams
            or EXAM_PATTERN.search(context)
            or query_terms.intersection(context_terms)
        ):
            if context not in matches:
                matches.append(context)

    return matches[:12]


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {MODEL_PATH.name}; run `python train_model.py` before starting the app."
        )
    model = joblib.load(MODEL_PATH)

    @app.get("/")
    def home():
        return send_from_directory(BASE_DIR, "index.html")

    @app.post("/api/analyze")
    def analyze():
        query = request.form.get("query", "").strip()
        files = request.files.getlist("files")
        if not query and not files:
            return jsonify(error="Enter a question or attach a supported file."), 400
        if len(query) > 400:
            return jsonify(error="Questions must be 400 characters or fewer."), 400

        classification_query = query or "When are my exams?"
        intent = str(model.predict([classification_query])[0])
        confidence = float(max(model.predict_proba([classification_query])[0]))

        if not files:
            return jsonify(
                answer=RESPONSES.get(intent, "I couldn't identify a campus question."),
                confidence=confidence,
                intent=intent,
            )

        extracted = []
        for uploaded in files:
            filename = Path(uploaded.filename or "").name
            if not filename:
                return jsonify(error="An attached file is missing its filename."), 400
            try:
                content = extract_text(filename, uploaded.read())
            except (RuntimeError, ValueError) as error:
                return jsonify(error=str(error)), 422
            if not content.strip():
                return jsonify(error=f"No readable text was found in {filename}."), 422
            extracted.append((filename, content))

        combined_text = "\n".join(text for _, text in extracted)
        date_details = find_date_details(combined_text, query or classification_query)
        if date_details:
            answer = "Dates found in your uploaded file:\n" + "\n".join(
                f"- {detail}" for detail in date_details
            )
        elif intent == "exam" or EXAM_PATTERN.search(combined_text):
            answer = (
                "I couldn't identify an exam date in the readable text of the uploaded file. "
                "Please check that the timetable is clear and includes its date column."
            )
        else:
            excerpt = re.sub(r"\s+", " ", combined_text).strip()
            answer = (
                "I couldn't find a matching dated schedule entry. "
                f"Text read from your file: {excerpt[:1200]}"
            )
            if len(excerpt) > 1200:
                answer += "?"

        return jsonify(
            answer=answer,
            confidence=confidence,
            files=[filename for filename, _ in extracted],
            intent=intent,
        )

    @app.errorhandler(413)
    def file_too_large(_error):
        return jsonify(error="The upload is too large. Keep the total request under 16 MB."), _error.code

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
