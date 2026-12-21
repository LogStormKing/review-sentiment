"""Shows which words decided about a review."""

import re
from dataclasses import dataclass

from sklearn.pipeline import Pipeline

# Explaining a review takes one prediction per word, so very long ones are cut.
MAX_WORDS = 400


@dataclass(frozen=True)
class Word:
    text: str
    # Above zero: speaks for a positive review. Below zero: for a negative one.
    influence: float


@dataclass(frozen=True)
class Verdict:
    # From 0 (surely negative) to 1 (surely positive).
    probability: float
    words: list[Word]

    @property
    def positive(self) -> bool:
        return self.probability >= 0.5

    @property
    def confidence(self) -> float:
        return max(self.probability, 1 - self.probability)


def explain(model: Pipeline, review: str) -> Verdict:
    """Leave out one word at a time and see how much the decision changes."""
    parts = re.findall(r"\S+", review)[:MAX_WORDS]
    if not parts:
        raise ValueError("The review is empty")
    shortened = [" ".join(parts[:index] + parts[index + 1 :]) for index in range(len(parts))]
    whole, *without = model.decision_function([" ".join(parts), *shortened])
    probability = float(model.predict_proba([" ".join(parts)])[0, 1])
    words = [Word(text, float(whole - score)) for text, score in zip(parts, without, strict=True)]
    return Verdict(probability, words)
