"""Command line: review-sentiment "Filmi hiç beğenmedim" """

import argparse
import sys

import joblib

from review_sentiment.explain import explain
from review_sentiment.model import MODEL_PATH


def main() -> int:
    for stream in (sys.stdin, sys.stdout):
        # The Windows console would otherwise break Turkish letters in pipes.
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="Tell whether a Turkish movie review is positive or negative."
    )
    parser.add_argument(
        "review", nargs="?", help="the review; without it, one review per line is read from stdin"
    )
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print("There is no model yet. Run: python -m review_sentiment.model", file=sys.stderr)
        return 1
    model = joblib.load(MODEL_PATH)

    for review in [args.review] if args.review is not None else sys.stdin:
        if not review.strip():
            continue
        verdict = explain(model, review)
        direction = 1 if verdict.positive else -1
        strongest = sorted(verdict.words, key=lambda word: -direction * word.influence)[:3]
        reasons = ", ".join(word.text for word in strongest if direction * word.influence > 0)
        label = "positive" if verdict.positive else "negative"
        print(f"{label} {verdict.confidence:.0%}  because of: {reasons or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
