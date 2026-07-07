"""Text preprocessing, copied faithfully from the notebook.

Two stages, exactly as in ``AG_news.ipynb``:
    * ``clean_text``  -> strip URLs, lowercase, expand a couple of contractions,
      keep letters only, collapse whitespace.
    * ``preprocess``  -> NLTK word-tokenize, drop English stopwords, lemmatize.
"""

from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_NLTK_READY = False


def ensure_nltk() -> None:
    """Download the NLTK data the notebook relied on (once, cached).

    Needs internet on first run only; afterwards the data is cached under
    ``~/nltk_data``. Called automatically by the pipeline.
    """
    global _NLTK_READY
    if _NLTK_READY:
        return
    for pkg in ("punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:  # pragma: no cover - best effort
            pass
    _NLTK_READY = True


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = text.lower()
    text = text.replace("don't", "do not").replace("can't", "can not")
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class Preprocessor:
    """Stateful preprocessor (loads stopwords + lemmatizer once)."""

    def __init__(self) -> None:
        ensure_nltk()
        self._stop = set(stopwords.words("english"))
        self._lemmatizer = WordNetLemmatizer()

    def preprocess(self, text: str) -> str:
        tokens = word_tokenize(text)
        tokens = [w for w in tokens if w not in self._stop]
        tokens = [self._lemmatizer.lemmatize(w) for w in tokens]
        return " ".join(tokens)

    def transform(self, text: str) -> str:
        """Full pipeline: clean then preprocess."""
        return self.preprocess(clean_text(text))


_PRE: Preprocessor | None = None


def get_preprocessor() -> Preprocessor:
    global _PRE
    if _PRE is None:
        _PRE = Preprocessor()
    return _PRE
