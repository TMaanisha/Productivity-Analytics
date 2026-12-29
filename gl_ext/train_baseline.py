"""Train a fast local scikit-learn baseline classifier directly from dataset.zip."""
import os
import random
import zipfile
from collections import Counter
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_ZIP = os.path.join(os.path.dirname(SCRIPT_DIR), "dataset.zip")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "model_baseline")
MODEL_FILE = os.path.join(OUTPUT_DIR, "model.joblib")


def load_data_from_zip(zip_path: str):
    categories = {"productive": 0, "unproductive": 1}
    data = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            if info.is_dir() or not info.filename.endswith(".txt"):
                continue
            parts = info.filename.replace("\\", "/").split("/")
            if len(parts) < 2:
                continue
            category = parts[-2].lower()
            if category not in categories:
                continue
            text = zf.read(info.filename).decode("utf-8", errors="replace").strip()
            if len(text.split()) >= 50:
                data.append((text, categories[category]))

    # Remove exact duplicates while preserving order (matches train.ipynb)
    data = list(dict.fromkeys(data))
    return data


def main():
    print(f"Loading dataset from: {DATASET_ZIP}")
    data = load_data_from_zip(DATASET_ZIP)
    print(f"Total unique samples (>= 50 words): {len(data)}")

    random.seed(42)
    random.shuffle(data)

    split_idx = int(0.8 * len(data))
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    X_train, y_train = zip(*train_data)
    X_val, y_val = zip(*val_data)

    print("Train distribution:", Counter(y_train))
    print("Val distribution:  ", Counter(y_val))

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=20000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )

    print("Training TF-IDF + LogisticRegression baseline...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_val)
    acc = accuracy_score(y_val, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_val, preds, average="binary"
    )
    print(f"Validation Accuracy : {acc:.4f}")
    print(f"Validation Precision: {precision:.4f}")
    print(f"Validation Recall   : {recall:.4f}")
    print(f"Validation F1       : {f1:.4f}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_FILE)
    print(f"Saved baseline model to: {MODEL_FILE}")


if __name__ == "__main__":
    main()
