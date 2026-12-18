"""Train the SMS Spam Classifier (TF-IDF + Multinomial Naive Bayes).

Run:  python train.py
Output: models/spam_model.joblib and models/vectorizer.joblib
"""
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
MODEL_DIR = BASE_DIR / "models"


def load_data(path):
    """Load the dataset. Works with our sample file AND the Kaggle file (v1/v2 columns)."""
    df = pd.read_csv(path, encoding="latin-1")
    if {"v1", "v2"}.issubset(df.columns):  # Kaggle SMS Spam Collection format
        df = df.rename(columns={"v1": "label", "v2": "message"})
    df = df[["label", "message"]].dropna().drop_duplicates()
    df["label"] = df["label"].str.strip().str.lower()
    return df


def clean_text(text):
    """Lowercase, replace URLs with 'url', keep only letters/digits, squeeze spaces."""
    text = str(text).lower()
    text = re.sub(r"(https?://\S+|www\.\S+)", " url ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    df = load_data(DATA_PATH)
    print(f"Loaded {len(df)} messages -> {df['label'].value_counts().to_dict()}")

    df["clean"] = df["message"].apply(clean_text)
    y = (df["label"] == "spam").astype(int)  # spam = 1, ham = 0

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB(alpha=0.5)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"], zero_division=0))
    print("Confusion Matrix (rows = actual, cols = predicted) [Ham, Spam]:")
    print(confusion_matrix(y_test, y_pred))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "spam_model.joblib")
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
    print(f"\nSaved model and vectorizer to '{MODEL_DIR}/'")


if __name__ == "__main__":
    main()
