import joblib

# Load model
model = joblib.load("models/model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

def predict_sentiment(text):
    vec = vectorizer.transform([text])
    result = model.predict(vec)[0]
    return result


# Test manually
if __name__ == "__main__":
    while True:
        text = input("Enter text: ")
        print("Sentiment:", predict_sentiment(text))