"""Web interface: streamlit run app.py"""

import html

import joblib
import streamlit as st

from review_sentiment.explain import MAX_WORDS, Verdict, explain
from review_sentiment.model import MODEL_PATH

EXAMPLES = {
    "Positive": "Oyunculuklar harika, senaryo sürükleyici. Sonunu tahmin edemedim, tavsiye ederim.",
    "Negative": "İki saatimi boşa harcadım. Senaryo zayıf, oyunculuk vasat. Hiç beğenmedim.",
    "Mixed": "Görüntüler çok güzel ama hikaye sıkıcı. Yine de bir kez izlenebilir.",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def highlight(verdict: Verdict) -> str:
    """Color each word by its influence. Reviews come from users, so the text must be escaped."""
    strongest = max(abs(word.influence) for word in verdict.words) or 1
    spans = []
    for word in verdict.words:
        color = "46, 160, 95" if word.influence > 0 else "222, 82, 60"
        opacity = 0.75 * abs(word.influence) / strongest
        spans.append(
            f'<span style="background: rgba({color}, {opacity:.2f}); padding: 0.15em 0.2em; '
            f'border-radius: 0.25em">{html.escape(word.text)}</span>'
        )
    return f'<p style="font-size: 1.15rem; line-height: 2">{" ".join(spans)}</p>'


st.set_page_config(page_title="Turkish review sentiment", page_icon=":material/reviews:")
st.title("Is this review positive?")
st.write("Write a Turkish movie review. The model shows its verdict and the words behind it.")

if not MODEL_PATH.exists():
    st.error("There is no model yet. Run `python -m review_sentiment.model` first.")
    st.stop()

if "review" not in st.session_state:
    st.session_state.review = EXAMPLES["Mixed"]
with st.container(horizontal=True):
    for label, example in EXAMPLES.items():
        if st.button(label):
            st.session_state.review = example
review = st.text_area("Review", key="review", height=130, max_chars=5000)

if review.strip():
    result = explain(load_model(), review)
    st.metric("Positive" if result.positive else "Negative", f"{result.confidence:.0%} sure")
    st.html(highlight(result))
    st.caption("Green words speak for a positive review, red words for a negative one.")
    if result.confidence < 0.7:
        st.info("The model is not sure. This is common for reviews that praise and criticize.")
    if len(result.words) == MAX_WORDS:
        st.caption(f"Only the first {MAX_WORDS} words were read.")
