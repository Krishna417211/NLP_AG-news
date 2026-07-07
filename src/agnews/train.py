"""Train the AG News classifier and commit the artifact.

Steps (extends the notebook with a classifier + evaluation):
    1. Download AG News (auto, no Kaggle needed).
    2. Clean + preprocess Title+Description (notebook's clean_text/preprocess).
    3. Fit TfidfVectorizer(max_features=5000) (from the notebook).
    4. Fit LogisticRegression on the TF-IDF features (the added step).
    5. Evaluate on the official test split and print accuracy.
    6. Save artifacts/model.joblib + artifacts/model_info.json (both committed).

Run:  python -m agnews.train
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from agnews.data import CLASS_NAMES, load_dataframe
from agnews.model import ARTIFACT_PATH, NewsClassifier
from agnews.pipeline import get_preprocessor

INFO_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model_info.json"


def _prepare(df):
    pre = get_preprocessor()
    return [pre.transform(t) for t in df["text"].tolist()]


def main() -> None:
    t0 = time.time()
    print("Loading data...")
    train_df = load_dataframe("train")
    test_df = load_dataframe("test")

    print(f"Preprocessing {len(train_df)} train + {len(test_df)} test rows (this takes a minute)...")
    X_train_text = _prepare(train_df)
    X_test_text = _prepare(test_df)
    y_train = train_df["Class Index"].tolist()
    y_test = test_df["Class Index"].tolist()

    print("Fitting TF-IDF (max_features=5000)...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    print("Training LogisticRegression...")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=[CLASS_NAMES[i] for i in sorted(CLASS_NAMES)]))

    model = NewsClassifier(vectorizer, clf)
    model.save(ARTIFACT_PATH)
    print(f"Saved model -> {ARTIFACT_PATH}")

    info = {
        "name": "agnews-tfidf-logreg",
        "task": "news topic classification (4 classes)",
        "classes": CLASS_NAMES,
        "features": "TfidfVectorizer(max_features=5000)",
        "classifier": "LogisticRegression(max_iter=1000)",
        "dataset": "AG News (Zhang et al. 2015), 120k train / 7.6k test",
        "test_accuracy": round(float(acc), 4),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "train_seconds": round(time.time() - t0, 1),
    }
    INFO_PATH.write_text(json.dumps(info, indent=2))
    print(f"Saved info -> {INFO_PATH}")


if __name__ == "__main__":
    main()
