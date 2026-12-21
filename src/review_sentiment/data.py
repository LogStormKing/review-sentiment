"""Downloads and cleans the reviews."""

import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from review_sentiment.text import normalize

DATA_DIR = Path("data")
SOURCE = (
    "https://huggingface.co/datasets/turkish-nlp-suite/beyazperde-all-movie-reviews"
    "/resolve/ba9bf2f104e7dfaac3b520049eecffc0ed01ebb5/dataset/"
)
# A fixed version and its hashes, so that everyone trains on exactly the same data.
FILES = {
    "train.json": "225bd5d50087c5694bc2fc5b011072b0195d49209ef46e4ea51d1448a1aa5b55",
    "valid.json": "18cf1d4fe0cfcf08b8db629cc7d2cc15bda4cd647d14bd9d552df4dec2b29994",
    "test.json": "003e2bacadb001fd7cfb8183b500ee4348fb07894f0ceadf275f4a544da84734",
}

MAX_NEGATIVE_STARS = 2.0
MIN_POSITIVE_STARS = 4.0


def download(folder: Path = DATA_DIR) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        path = folder / name
        if path.exists():
            continue
        print(f"Downloading {name} ...")
        with urllib.request.urlopen(SOURCE + name, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"{name} is not the expected file")
        path.write_bytes(content)


def load(folder: Path = DATA_DIR) -> pd.DataFrame:
    """Read all three files. Their split is not used, see `model.split`."""
    rows = []
    for name in FILES:
        with (folder / name).open(encoding="utf-8") as file:
            rows += [json.loads(line) for line in file if line.strip()]
    return clean(pd.DataFrame(rows, columns=["movie", "text", "star"]))


def clean(reviews: pd.DataFrame) -> pd.DataFrame:
    """Remove advertisements, reviews without words and repeated reviews."""
    reviews = reviews.dropna()
    normalized = reviews["text"].map(normalize)
    advertisement = normalized.str.contains("whatsap")
    has_words = normalized.str.contains(r"[a-z]{2}")
    keep = has_words & ~advertisement & ~normalized.duplicated()
    return reviews[keep].reset_index(drop=True)


def with_labels(reviews: pd.DataFrame) -> pd.DataFrame:
    """Keep clear opinions only. Reviews with 2.5 to 3.5 stars praise and criticize at the same time."""
    positive = reviews["star"] >= MIN_POSITIVE_STARS
    negative = reviews["star"] <= MAX_NEGATIVE_STARS
    return reviews.assign(positive=positive)[positive | negative].reset_index(drop=True)
