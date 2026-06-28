import re
import joblib
import pandas as pd
import tldextract

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import FunctionTransformer
from sklearn.linear_model import LogisticRegression

MODEL_PATH = "model.joblib"

CLICKBAIT_WORDS = [
    "shocking", "secret", "breaking", "exclusive", "proof", "exposed", "unbelievable",
    "miracle", "cure", "guaranteed", "urgent", "you won't believe", "never",
]

# Basic domain/source prior (you can expand)
SOURCE_PRIOR = {
    "bbc.co.uk": 0.90,
    "bbc.com": 0.90,
    "reuters.com": 0.92,
    "apnews.com": 0.90,
    "theguardian.com": 0.85,
    "nytimes.com": 0.88,
    "cnn.com": 0.82,
}

def get_domain(url: str) -> str:
    if not url:
        return ""
    ext = tldextract.extract(url)
    if not ext.domain:
        return ""
    # Join subdomain+domain+suffix (ignore subdomain mostly)
    return f"{ext.domain}.{ext.suffix}".lower()

def add_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    # expects columns: content, url
    content = df["content"].fillna("").astype(str)

    # length features
    char_len = content.str.len()
    word_len = content.str.split().str.len()

    # clickbait score
    lower = content.str.lower()
    clickbait_score = lower.apply(
        lambda x: sum(1 for w in CLICKBAIT_WORDS if w in x)
    )

    # punctuation/exclamation
    exclaim = content.str.count("!")
    question = content.str.count(r"\?")

    # source prior
    domains = df["url"].fillna("").astype(str).apply(get_domain)
    source_score = domains.apply(lambda d: SOURCE_PRIOR.get(d, 0.50))  # unknown=0.50

    out = pd.DataFrame({
        "char_len": char_len,
        "word_len": word_len,
        "clickbait_score": clickbait_score,
        "exclaim": exclaim,
        "question": question,
        "source_score": source_score
    })
    return out

def build_pipeline():
    # Faster TF‑IDF: only unigrams, limited features
    tfidf = TfidfVectorizer(
        stop_words="english",
        max_df=0.7,
        ngram_range=(1, 1),   # only 1-grams for speed
        max_features=30000    # limit vocab size
    )

    pre = ColumnTransformer(
        transformers=[
            ("tfidf", tfidf, "content"),
            ("num", FunctionTransformer(add_numeric_features, validate=False), ["content", "url"]),
        ],
        remainder="drop"
    )

    # Faster solver
    clf = LogisticRegression(max_iter=800, solver="liblinear")

    pipe = Pipeline(steps=[
        ("pre", pre),
        ("clf", clf)
    ])
    return pipe

def train_and_save(train_df: pd.DataFrame):
    pipe = build_pipeline()
    X = train_df[["content", "url"]]
    y = train_df["label"].astype(int)
    pipe.fit(X, y)
    joblib.dump(pipe, MODEL_PATH)
    return pipe

def load_model():
    return joblib.load(MODEL_PATH)

def predict(pipe, content: str, url: str = ""):
    X = pd.DataFrame([{"content": content, "url": url}])
    proba = pipe.predict_proba(X)[0]  # [P(real=0), P(fake=1)]
    pred = int(pipe.predict(X)[0])
    label = "FAKE" if pred == 1 else "REAL"
    return label, float(proba[0]), float(proba[1])