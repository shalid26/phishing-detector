import sys
import joblib

model = joblib.load("phishing_model.joblib")
vectorizer = joblib.load("vectorizer.joblib")

def check(text):
    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    best = probs.argmax()
    return model.classes_[best], probs[best]

if len(sys.argv) > 1:
    # Mode 1: read an email from a text file
    with open(sys.argv[1], encoding="utf-8", errors="ignore") as f:
        text = f.read()
    label, conf = check(text)
    print(f"{label} ({conf:.0%} confidence)")
else:
    # Mode 2: type or paste a one-line email
    print("Paste a one-line email and press Enter. Type quit to exit.")
    while True:
        text = input("\nEmail> ").strip()
        if text.lower() == "quit":
            break
        if not text:
            continue
        label, conf = check(text)
        print(f"-> {label} ({conf:.0%} confidence)")