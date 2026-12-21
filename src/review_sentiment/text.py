"""Prepares Turkish text for the model."""

import re

# Python lower-cases "I" to "i", but in Turkish it is "ı". "İ" would even become two characters.
_TURKISH_LOWER = str.maketrans({"I": "ı", "İ": "i"})
# Many people type without Turkish letters ("guzel" for "güzel").
_ASCII = str.maketrans("çğıöşüâîû", "cgiosuaiu")

_NUMBER = r"\d+(?:[.,]\d+)?"
_SCORES = re.compile(
    rf"""
    {_NUMBER}\s*(?:/|\\|üzerinden|uzerinden)\s*{_NUMBER}          # 10/7, 10 üzerinden 7
    | \b(?:puan|not|yıldız|yildiz)\w*\s*[:=-]?\s*{_NUMBER}        # puanım 8, notum: 7
    | {_NUMBER}\s*(?:puan|yıldız|yildiz)\w*                       # 8 puan, 5 yıldız
    | \b10\s*(?:da|de|dan|den|numara)\b\s*(?:{_NUMBER})?          # 10 da 8, 10 numara
    """,
    re.VERBOSE,
)


def lower(text: str) -> str:
    return text.translate(_TURKISH_LOWER).lower()


def remove_scores(text: str) -> str:
    """Remove written scores. They repeat the star rating, and the model should read the review instead."""
    return _SCORES.sub(" ", text)


def normalize(text: str) -> str:
    """Lower-case, without scores, numbers and Turkish letters."""
    text = remove_scores(lower(text)).translate(_ASCII)
    return " ".join(re.sub(r"\d+", " ", text).split())
