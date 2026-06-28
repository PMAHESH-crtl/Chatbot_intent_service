from pathlib import Path
import json
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from joblib import dump
import nltk
from nltk.tokenize import word_tokenize

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "intents.json"
MODEL_DIR = ROOT / "models"
MODEL_FILE = MODEL_DIR / "intent_classifier.joblib"


def download_nltk_resources():
    nltk.download("punkt", quiet=True)


def tokenize_text(text: str):
    return word_tokenize(text.lower())


def load_dataset(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    examples = []
    labels = []
    for intent in data.get("intents", []):
        tag = intent.get("tag")
        for pattern in intent.get("patterns", []):
            examples.append(pattern)
            labels.append(tag)

    return examples, labels


def build_pipeline():
    return Pipeline(
        [
            ("vect", CountVectorizer(tokenizer=tokenize_text, ngram_range=(1, 2))),
            ("tfidf", TfidfTransformer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def main():
    download_nltk_resources()
    MODEL_DIR.mkdir(exist_ok=True)

    X, y = load_dataset(DATA_FILE)

    if not X:
        raise ValueError("No training data found in data/intents.json")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Classification report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    dump(pipeline, MODEL_FILE)
    print(f"Model saved to {MODEL_FILE}")


if __name__ == "__main__":
    main()
