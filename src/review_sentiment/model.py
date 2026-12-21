"""Compares models, trains the best one and measures it on movies it has never seen."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, make_pipeline, make_union

from review_sentiment.data import download, load, with_labels
from review_sentiment.text import lower, normalize, remove_scores

MODEL_PATH = Path("models/model.joblib")
METRICS_PATH = Path("models/metrics.json")
SEED = 42


def words(preprocessor=normalize) -> TfidfVectorizer:
    """Single words and pairs of words."""
    return TfidfVectorizer(preprocessor=preprocessor, ngram_range=(1, 2), min_df=3, sublinear_tf=True)


def word_parts() -> TfidfVectorizer:
    """Pieces of 2 to 5 letters. Turkish puts meaning into endings: beğendim, beğenmedim, beğenmeyen."""
    return TfidfVectorizer(
        preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), min_df=5, sublinear_tf=True
    )


def _regression() -> LogisticRegression:
    # There are more than twice as many positive reviews. "balanced" makes both classes count the same.
    return LogisticRegression(alpha=0.33, class_weight="balanced", max_iter=1000)


def _keep_letters(text: str) -> str:
    return remove_scores(lower(text))


def candidates() -> dict[str, Pipeline]:
    return {
        "always positive": make_pipeline(words(), DummyClassifier(strategy="most_frequent")),
        "words, naive bayes": make_pipeline(words(), ComplementNB()),
        "words with Turkish letters": make_pipeline(words(_keep_letters), _regression()),
        "words": make_pipeline(words(), _regression()),
        "word parts": make_pipeline(word_parts(), _regression()),
        "words and word parts": make_pipeline(make_union(words(), word_parts()), _regression()),
    }


def split(reviews: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Put 20% of the movies aside. A random split would let the model remember names of movies and actors."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train, test = next(splitter.split(reviews, groups=reviews["movie"]))
    return reviews.iloc[train], reviews.iloc[test]


def compare(train: pd.DataFrame, jobs: int = 5) -> dict[str, float]:
    """Average macro F1 of every candidate in cross-validation, on training data only."""
    return {
        name: cross_val_score(
            model,
            train["text"],
            train["positive"],
            groups=train["movie"],
            cv=GroupKFold(5),
            scoring="f1_macro",
            n_jobs=jobs,
        ).mean()
        for name, model in candidates().items()
    }


def evaluate(model: Pipeline, test: pd.DataFrame) -> dict:
    predicted = model.predict(test["text"])
    actual = test["positive"]
    return {
        "reviews": len(test),
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(actual, predicted, average="macro"),
        "found_negative": recall_score(actual, predicted, pos_label=False),
        "found_positive": recall_score(actual, predicted, pos_label=True),
        "confusion": confusion_matrix(actual, predicted).tolist(),
    }


def main() -> None:
    download()
    reviews = load()
    train, test = split(reviews)
    clear_train = with_labels(train)
    print(f"{len(reviews)} reviews, {len(clear_train)} clear ones for training")

    scores = compare(clear_train)
    for name, score in sorted(scores.items(), key=lambda item: item[1]):
        print(f"{name:28} {score:.3f}")
    best = max(scores, key=scores.get)

    model = candidates()[best].fit(clear_train["text"], clear_train["positive"])
    result = evaluate(model, with_labels(test))
    by_star = pd.Series(model.predict_proba(test["text"])[:, 1]).groupby(test["star"].to_numpy()).mean()
    metrics = {"model": best, "cross_validation": scores, "test": result, "by_star": by_star.to_dict()}
    print(json.dumps({"test": result, "by_star": metrics["by_star"]}, indent=2))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
