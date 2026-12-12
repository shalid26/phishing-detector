import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# 1. Load and clean
df = pd.read_csv("emails.csv")
df = df.dropna(subset=["Email Text", "Email Type"])
df = df[df["Email Text"].str.strip().str.lower() != "empty"]
df = df.drop_duplicates(subset="Email Text")
print("Rows after cleaning:", len(df))

# 2. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["Email Text"], df["Email Type"],
    test_size=0.2, random_state=42, stratify=df["Email Type"]
)

# 3. Vectorize
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Compare three models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}

results = {}
for name, model in models.items():
    model.fit(X_train_vec, y_train)
    preds = model.predict(X_test_vec)
    f1 = f1_score(y_test, preds, pos_label="Phishing Email")
    results[name] = (model, preds, f1)
    print("\n" + "=" * 50)
    print(name)
    print(classification_report(y_test, preds))
    print(confusion_matrix(y_test, preds))

print("\nPhishing F1 summary:")
for name, (_, _, f1) in results.items():
    print(f"  {name}: {f1:.3f}")

# 5. Study the mistakes of the best model
best_name = max(results, key=lambda n: results[n][2])
print("\nBest model:", best_name)
best_preds = results[best_name][1]

test_df = pd.DataFrame({"text": X_test.values, "actual": y_test.values, "predicted": best_preds})
missed = test_df[(test_df["actual"] == "Phishing Email") & (test_df["predicted"] == "Safe Email")]
print("Missed phishing emails:", len(missed))
for i, row in missed.head(5).iterrows():
    print("\n--- MISSED PHISH ---")
    print(row["text"][:300])