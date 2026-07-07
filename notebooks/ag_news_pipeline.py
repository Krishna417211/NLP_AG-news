"""Clean, importable conversion of ``AG_news.ipynb``.

The original notebook: loaded AG News, built ``text = Title + Description``,
cleaned + preprocessed it, and fit a ``TfidfVectorizer(max_features=5000)``,
printing the feature-matrix shape. It stopped there (no classifier).

This script reproduces that flow using the refactored :mod:`agnews` package,
then (unlike the notebook) trains and evaluates a classifier via
``agnews.train`` so you get an end-to-end result. The original ``.ipynb`` is
kept untouched in the repo root.

Run:
    python notebooks/ag_news_pipeline.py            # feature extraction only
    python notebooks/ag_news_pipeline.py --train    # + train & evaluate
"""

from __future__ import annotations

import sys

from sklearn.feature_extraction.text import TfidfVectorizer

from agnews.data import load_dataframe
from agnews.pipeline import get_preprocessor


def main() -> None:
    df = load_dataframe("train")
    pre = get_preprocessor()

    print(f"Preprocessing {len(df)} rows...")
    df["final_text"] = [pre.transform(t) for t in df["text"]]

    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df["final_text"])
    print("Shape of Features:", X.shape)
    print("Sample Processed Text:\n", df["final_text"].head())

    if "--train" in sys.argv:
        from agnews.train import main as train_main

        train_main()


if __name__ == "__main__":
    main()
