"""AG News topic classifier.

The notebook stopped at TF-IDF feature extraction (it built a
``TfidfVectorizer(max_features=5000)`` but never trained a model). To turn this
into a real input -> output service, we add the natural next step: a
``LogisticRegression`` classifier on top of those TF-IDF features. This is the
only addition beyond the notebook, and it is documented in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib

from agnews.data import CLASS_NAMES
from agnews.pipeline import get_preprocessor

ARTIFACT_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "model.joblib"


@dataclass
class Prediction:
    text: str
    class_index: int
    category: str
    confidence: float
    probabilities: dict[str, float]


class NewsClassifier:
    """TF-IDF + LogisticRegression wrapper with predict helpers."""

    def __init__(self, vectorizer, classifier) -> None:
        self.vectorizer = vectorizer
        self.classifier = classifier
        self._pre = get_preprocessor()

    # --- persistence -------------------------------------------------------
    def save(self, path: Path = ARTIFACT_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "classifier": self.classifier}, path)

    @classmethod
    def load(cls, path: Path = ARTIFACT_PATH) -> "NewsClassifier":
        if not path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {path}. Run `python -m agnews.train` first."
            )
        blob = joblib.load(path)
        return cls(blob["vectorizer"], blob["classifier"])

    # --- inference ---------------------------------------------------------
    def predict(self, text: str) -> Prediction:
        processed = self._pre.transform(text)
        features = self.vectorizer.transform([processed])
        proba = self.classifier.predict_proba(features)[0]
        classes = list(self.classifier.classes_)
        best_idx = int(proba.argmax())
        class_index = int(classes[best_idx])
        probabilities = {CLASS_NAMES[int(c)]: float(p) for c, p in zip(classes, proba)}
        return Prediction(
            text=text,
            class_index=class_index,
            category=CLASS_NAMES[class_index],
            confidence=float(proba[best_idx]),
            probabilities=probabilities,
        )

    def predict_many(self, texts: list[str]) -> list[Prediction]:
        return [self.predict(t) for t in texts]


_MODEL: NewsClassifier | None = None


def get_model() -> NewsClassifier:
    global _MODEL
    if _MODEL is None:
        _MODEL = NewsClassifier.load()
    return _MODEL
