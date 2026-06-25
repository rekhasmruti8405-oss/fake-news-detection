import joblib
import re

# Load model
model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    return text

while True:
    news = input("\nEnter news text (or type 'exit'): ")

    if news.lower() == "exit":
        break

    cleaned = clean_text(news)
    vect = vectorizer.transform([cleaned])

    prediction = model.predict(vect)

    print("Result:", "🟢 REAL NEWS" if prediction[0] == "REAL" else "🔴 FAKE NEWS")