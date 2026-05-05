import joblib

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

print("Spam Classifier Ready — type a message to check it.\n")

while True:
    message = input("Message: ")
    if message.lower() == "exit":
        break
    vec = vectorizer.transform([message])
    result = model.predict(vec)[0]
    confidence = model.predict_proba(vec)[0][result] * 100
    label = "SPAM" if result == 1 else "HAM (not spam)"
    print(f"Result: {label} — {confidence:.1f}% confidence\n")