import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the datasets
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")

# Add labels: 1 = fake, 0 = real
fake_df["label"] = 1
true_df["label"] = 0

# Combine and keep only text + label
df = pd.concat([fake_df, true_df], ignore_index=True)
df = df[["text", "label"]].dropna()

print("Total samples:", len(df))
print(df["label"].value_counts())

# 2. Split data
X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Text → TF‑IDF features
tfidf = TfidfVectorizer(stop_words="english", max_df=0.7)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

# 5. Evaluate
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# 6. Simple prediction function
def predict_news(text: str):
    vec = tfidf.transform([text])
    pred = model.predict(vec)[0]
    proba = model.predict_proba(vec)[0]
    label = "FAKE" if pred == 1 else "REAL"
    return label, proba

# Example
example = "The government announced free healthcare for all citizens starting tomorrow."
label, proba = predict_news(example)
print("\nExample text:", example)
print("Prediction:", label)
print("Probabilities [REAL, FAKE]:", proba)
while True:
    user_text = input("\nEnter a news article (or type 'exit' to quit):\n> ")
    if user_text.lower() == "exit":
        break
    label, proba = predict_news(user_text)
    print("Prediction:", label)
    print("Probabilities [REAL, FAKE]:", proba)