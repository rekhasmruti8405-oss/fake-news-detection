from flask import Flask, render_template, request
import joblib
import re

app = Flask(__name__)

model = joblib.load("model/model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    return text

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    news = request.form['news']
    cleaned = clean_text(news)
    vect = vectorizer.transform([cleaned])
    result = model.predict(vect)[0]

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)