# Review sentiment

[![CI](https://github.com/LogStormKing/review-sentiment/actions/workflows/ci.yml/badge.svg)](https://github.com/LogStormKing/review-sentiment/actions/workflows/ci.yml)

Tells whether a Turkish movie review is positive or negative, and shows which words decided it.

![The web interface marks positive words green and negative words red](docs/app.jpg)

On 5,804 reviews of movies it had never seen, the model was right **92%** of the time.

## Try it

You need Python 3.12 or newer. The first command after the installation downloads the reviews (23 MB) and trains the
model, which takes a few minutes.

```sh
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[app,dev]"

python -m review_sentiment.model     # download, compare, train
review-sentiment "Filmi hiç beğenmedim"
streamlit run app.py                 # web interface
pytest
```

## Results

Macro F1 is the average of the scores for positive and negative reviews. It does not reward a model for always
choosing the more common answer. These are averages of a 5-fold cross-validation:

| Model | Macro F1 |
| --- | ---: |
| Always "positive" | 0.412 |
| Words, naive Bayes | 0.861 |
| Parts of words, logistic regression | 0.888 |
| Words with Turkish letters kept, logistic regression | 0.890 |
| Words, logistic regression | 0.894 |
| **Words and parts of words, logistic regression** | **0.899** |

The best one was then trained on all training data and tested once more on movies that had been set aside:

| Test result | |
| --- | ---: |
| Accuracy | 92.0% |
| Macro F1 | 0.908 |
| Negative reviews found | 88.1% |
| Positive reviews found | 93.8% |

When the model is at least 90% sure (69% of the reviews), it is right 98% of the time.

Reviews with 2.5 to 3.5 stars are not part of the training or of these numbers. As a check, the model rated them
anyway: on average 47% positive for 2.5 stars, 56% for 3 and 77% for 3.5.

## Decisions

- **Written scores are removed.** About 21% of the reviews mention a score such as "10/7". With them, the macro F1 rises
  from 0.899 to 0.907, but only because the model reads the score instead of the text.
- **No movie is in both training and test data.** Otherwise the model could remember names of movies and actors.
- **"I" becomes "ı".** Python's `lower()` turns it into "i", which is a different letter in Turkish.
- **"güzel" and "guzel" are the same word.** Many people type without Turkish letters.
- **Parts of words are used.** Turkish puts negation inside the word: *beğendim* (I liked it), *beğenmedim* (I did not).
- **Advertisements are removed.** The same messages for WhatsApp groups appeared dozens of times.

## Limits

- Short negations with *değil* often go wrong: the model takes "güzel değil" (not good) for positive.
- It does not recognize irony.
- It only knows movie reviews. For reviews of products or restaurants, it is unreliable.
- Some labels are wrong. Many of the model's most confident mistakes are reviews like "terrible, do not watch it" that
  came with 4 stars.

## Data

[BeyazPerde All Movie Reviews](https://huggingface.co/datasets/turkish-nlp-suite/beyazperde-all-movie-reviews) by Duygu
Altinok, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and described in
[A Diverse Set of Freely Available Linguistic Resources for Turkish](https://aclanthology.org/2023.acl-long.768/)
(ACL 2023). The reviews were written by real people, so this repository does not contain them. The program downloads a
fixed version and checks its hash.
