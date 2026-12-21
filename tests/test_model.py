import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from review_sentiment import cli, model
from review_sentiment.data import clean, with_labels
from review_sentiment.explain import explain

GOOD = ["Çok beğendim", "Harika bir film", "Mükemmel oyunculuk", "Bayıldım, süper"]
BAD = ["Hiç beğenmedim", "Berbat bir film", "Çok kötü oyunculuk", "Sıkıldım, rezalet"]


@pytest.fixture(scope="module")
def reviews():
    """Small made-up data: 8 opinions about each of 12 movies."""
    rows = [
        (f"movie {movie}", f"{text} sahne{chr(97 + movie)}", star)
        for movie in range(12)
        for texts, star in ((GOOD, 5.0), (BAD, 1.0))
        for text in texts
    ]
    return pd.DataFrame(rows, columns=["movie", "text", "star"])


@pytest.fixture(scope="module")
def trained(reviews):
    data = with_labels(reviews)
    return model.candidates()["words and word parts"].fit(data["text"], data["positive"])


def test_clean_removes_useless_reviews():
    rows = [
        ("a", "Güzel film 10/8", 4.0),
        ("b", "GUZEL FILM 10/9", 4.5),  # The same without case, letters and score.
        ("a", "Whatsapp grubumuza katılın", 3.0),
        ("a", "10/10", 5.0),
        ("a", "", 1.0),
        ("a", None, 1.0),
    ]
    cleaned = clean(pd.DataFrame(rows, columns=["movie", "text", "star"]))
    assert cleaned["text"].tolist() == ["Güzel film 10/8"]


def test_labels_leave_out_the_middle():
    rows = pd.DataFrame({"movie": "a", "text": "x", "star": [0.5, 2.0, 2.5, 3.5, 4.0, 5.0]})
    assert with_labels(rows)["positive"].tolist() == [False, False, True, True]


def test_no_movie_is_in_both_parts(reviews):
    train, test = model.split(reviews)
    assert len(train) + len(test) == len(reviews)
    assert not set(train["movie"]) & set(test["movie"])


def test_comparison_beats_guessing(reviews):
    scores = model.compare(with_labels(reviews), jobs=1)
    assert scores["always positive"] < 0.5 < scores["words and word parts"]


def test_model_understands_negation(trained):
    assert explain(trained, "Filmi beğendim").positive
    assert not explain(trained, "Filmi beğenmedim").positive


def test_explanation_points_to_the_right_word(trained):
    verdict = explain(trained, "Film berbat")
    assert [word.text for word in verdict.words] == ["Film", "berbat"]
    assert verdict.words[1].influence < 0
    assert verdict.words[1].influence < verdict.words[0].influence
    with pytest.raises(ValueError, match="empty"):
        explain(trained, "  ")


@pytest.fixture
def saved(trained, tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    joblib.dump(trained, path)
    monkeypatch.setattr(model, "MODEL_PATH", path)
    monkeypatch.setattr(cli, "MODEL_PATH", path)


def test_command_line(saved, monkeypatch, capfd):
    monkeypatch.setattr("sys.argv", ["review-sentiment", "Berbat, hiç beğenmedim"])
    monkeypatch.setattr("sys.stdin", open(0, encoding="utf-8", closefd=False))  # noqa: SIM115
    assert cli.main() == 0
    assert capfd.readouterr().out.startswith("negative")


def test_app_escapes_reviews(saved):
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    assert not app.exception
    attack = "<script>alert(1)</script> berbat"
    app.text_area[0].set_value(attack).run()
    assert not app.exception
    assert app.metric[0].label == "Negative"
    shown = " ".join(str(element.proto) for element in app.get("html"))
    assert "<script>" not in shown
    assert "&lt;script&gt;" in shown
