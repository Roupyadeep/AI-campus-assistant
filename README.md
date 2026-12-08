## Run the campus assistant

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

Train the logistic-regression intent classifier if `campus_intent_model.pkl` is missing or you changed `queries.csv`:

```powershell
python train_model.py
```

Start the local app and open <http://127.0.0.1:5000>:

```powershell
python app.py
```

The app uses the trained logistic-regression model to classify questions. Uploaded PDFs, images, TXT, DOCX, and CSV files are read locally; exam dates in answers are quoted from the uploaded schedule, not predicted. Scanned PDFs and images require Tesseract OCR to be installed separately and available on `PATH`. Legacy `.doc` files are not supported; save them as `.docx` first. Uploads are limited to 16 MB per request.

To run the interactive command-line model test:

```powershell
python test_model.py
```
