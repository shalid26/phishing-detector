import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Load and clean (same steps as before)
df = pd.read_csv("emails.csv")
df = df.dropna(subset=["Email Text", "Email Type"])
df = df[df["Email Text"].str.strip().str.lower() != "empty"]
df = df.drop_duplicates(subset="Email Text")

X_train, X_test, y_train, y_test = train_test_split(
    df["Email Text"], df["Email Type"],
    test_size=0.2, random_state=42, stratify=df["Email Type"]
)

vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

print(classification_report(y_test, model.predict(X_test_vec)))

# Save both pieces
joblib.dump(model, "phishing_model.joblib")
joblib.dump(vectorizer, "vectorizer.joblib")
print("Saved phishing_model.joblib and vectorizer.joblib")