import pytest

from review_sentiment.text import lower, normalize, remove_scores


def test_lowers_turkish_letters():
    assert lower("ISPARTA İYİ") == "ısparta iyi"


def test_ignores_missing_turkish_letters():
    assert normalize("ÇOK GÜZEL, ŞAŞIRDIM") == normalize("cok guzel, sasirdim") == "cok guzel, sasirdim"


@pytest.mark.parametrize(
    "review",
    [
        "10/7",
        "7,5 / 10",
        "10 üzerinden 8",
        "puanım 8",
        "puanım: 8.5",
        "8 puan",
        "5 yıldız",
        "10 da 9",
        "10 numara",
    ],
)
def test_removes_scores(review):
    assert remove_scores(f"güzel film {review} izleyin").split() == ["güzel", "film", "izleyin"]


def test_keeps_other_words():
    assert normalize("Noter sahnesi 2 saat sürdü") == "noter sahnesi saat surdu"
