"""AG News dataset loading with automatic download.

The original notebook read a local ``/content/train.csv`` (the Kaggle AG News
export). That file is not in the repo, so this module downloads the dataset in
code from a public mirror and caches it under ``data/``. No Kaggle account is
required.

AG News is a 4-class news-topic dataset (Zhang et al., 2015):
    1 = World, 2 = Sports, 3 = Business, 4 = Sci/Tech
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Public mirror of the AG News CSVs (no header; columns: class, title, description).
_MIRROR = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv"
_URLS = {"train": f"{_MIRROR}/train.csv", "test": f"{_MIRROR}/test.csv"}

CLASS_NAMES = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
COLUMNS = ["Class Index", "Title", "Description"]


def download_dataset(force: bool = False) -> dict[str, Path]:
    """Download train/test CSVs into ``data/`` if not already present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for split, url in _URLS.items():
        dest = DATA_DIR / f"{split}.csv"
        if force or not dest.exists():
            print(f"Downloading AG News {split} -> {dest}")
            urllib.request.urlretrieve(url, dest)
        paths[split] = dest
    return paths


def load_dataframe(split: str = "train") -> pd.DataFrame:
    """Load a split as a DataFrame with a combined ``text`` column.

    Mirrors the notebook: ``text = Title + " " + Description``.
    """
    paths = download_dataset()
    df = pd.read_csv(paths[split], header=None, names=COLUMNS)
    df["text"] = df["Title"].astype(str) + " " + df["Description"].astype(str)
    return df
