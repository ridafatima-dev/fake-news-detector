import pandas as pd
from database import init_db, get_conn
from model_utils import train_and_save

def load_base_dataset():
    fake_df = pd.read_csv("Fake.csv")
    true_df = pd.read_csv("True.csv")

    fake_df["label"] = 1
    true_df["label"] = 0

    df = pd.concat([fake_df, true_df], ignore_index=True)
    df = df[["title", "text", "label"]].dropna()

    df["content"] = df["title"].astype(str) + " " + df["text"].astype(str)
    df["url"] = ""
    return df[["content", "url", "label"]]

def load_feedback_as_training():
    init_db()
    conn = get_conn()
    fb = pd.read_sql_query("""
        SELECT text, url, user_label
        FROM feedback
        WHERE user_label IN ('REAL','FAKE')
    """, conn)
    conn.close()

    if fb.empty:
        return fb

    fb = fb.dropna(subset=["text", "user_label"])
    fb["content"] = fb["text"].astype(str)
    fb["url"] = fb["url"].fillna("").astype(str)
    fb["label"] = fb["user_label"].map({"REAL": 0, "FAKE": 1}).astype(int)
    return fb[["content", "url", "label"]]

def load_extra_datasets():
    dfs = []

    # ---------------- Dataset 1: fake_news_dataset.csv ----------------
    try:
        d1 = pd.read_csv("fake_news_dataset.csv")
        if {"title", "text"}.issubset(d1.columns):
            d1 = d1.dropna(subset=["text"])
            d1["content"] = d1["title"].fillna("").astype(str) + " " + d1["text"].astype(str)

            # if site_url exists, keep it
            d1["url"] = d1["site_url"].fillna("").astype(str) if "site_url" in d1.columns else ""

            # treat all as fake/bias
            d1["label"] = 1

            dfs.append(d1[["content", "url", "label"]])
            print("Loaded extra dataset: fake_news_dataset.csv ->", len(d1), "rows")
        else:
            print("fake_news_dataset.csv missing required columns (title, text). Skipping.")
    except FileNotFoundError:
        print("fake_news_dataset.csv not found. Skipping.")
    except Exception as e:
        print("Error loading fake_news_dataset.csv:", e)

    # ---------------- Dataset 2: FA-KES-Dataset.csv ----------------
    try:
        d2 = pd.read_csv("FA-KES-Dataset.csv", encoding="latin1")
        if {"article_title", "article_content", "labels"}.issubset(d2.columns):
            d2 = d2.dropna(subset=["article_content"])
            d2["content"] = d2["article_title"].fillna("").astype(str) + " " + d2["article_content"].astype(str)
            d2["url"] = ""

            # Assumption: labels=0(fake), 1(real)
            d2["label"] = d2["labels"].map({0: 0, 1: 1})
            d2 = d2.dropna(subset=["label"])
            d2["label"] = d2["label"].astype(int)

            dfs.append(d2[["content", "url", "label"]])
            print("Loaded extra dataset: FA-KES-Dataset.csv ->", len(d2), "rows")
        else:
            print("FA-KES-Dataset.csv missing required columns. Skipping.")
    except FileNotFoundError:
        print("FA-KES-Dataset.csv not found. Skipping.")
    except Exception as e:
        print("Error loading FA-KES-Dataset.csv:", e)

    if not dfs:
        return pd.DataFrame(columns=["content", "url", "label"])

    extra_df = pd.concat(dfs, ignore_index=True)
    print("Total extra samples:", len(extra_df))
    return extra_df

if __name__ == "__main__":
    base_df = load_base_dataset()
    extra_df = load_extra_datasets()
    fb_df = load_feedback_as_training()

    parts = [base_df]

    if not extra_df.empty:
        parts.append(extra_df)

    if not fb_df.empty:
        parts.append(fb_df)
        parts.append(fb_df)
        print(f"Using feedback samples: {len(fb_df)} (oversampled x2)")
    else:
        print("No feedback found.")

    train_df = pd.concat(parts, ignore_index=True)
    print("TOTAL training samples:", len(train_df))
    print("Label distribution:\n", train_df["label"].value_counts())

    print("Training model...")
    train_and_save(train_df)
    print("Model trained and saved -> model.joblib")