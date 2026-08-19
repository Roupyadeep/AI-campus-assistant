import joblib

# Load trained model
model = joblib.load("campus_intent_model.pkl")

# Pre-defined answers for each intent category
RESPONSES = {
    "exam": "Your exam schedule, dates, and seating arrangements are available on the university's academic portal.",
    "events": "Information about upcoming events, hackathons, and seminars can be found on the campus notice board.",
    "timetable": "You can check your daily class timetable and room locations in your student dashboard.",
    "facilities": "The library is open 8 AM to 8 PM. The medical center, cafeteria, and placement cell are in the main campus block.",
    "student_info": "You can view your current semester, department, and ID details via your student profile page.",
    "faculty": "You can find your professors' contact details and consultation hours in the staff directory."
}

def test_bot():
    print("Campus Virtual Assistant is running! Type 'exit' to stop.")
    while True:
        try:
            query = input("\nStudent: ")
            
            if not query.strip():
                continue
                
            if query.lower() == "exit":
                print("Goodbye!")
                break

            # Predict intent
            intent = model.predict([query])[0]

            # Probability/confidence
            probabilities = model.predict_proba([query])[0]
            confidence = max(probabilities)

            # Get the response for the predicted intent
            bot_reply = RESPONSES.get(intent, "I'm sorry, I don't have an answer for that right now.")
            
            print(f"Assistant: {bot_reply}")
            print(f" [Debug -> Intent: {intent} | Confidence: {confidence * 100:.2f}%]")

        except EOFError:
            break
        except Exception as e:
            print(f"Error: {e}")
            break

if __name__ == "__main__":
    test_bot()
