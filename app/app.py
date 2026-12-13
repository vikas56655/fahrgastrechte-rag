"""Streamlit front end: streamlit run app/app.py"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from fahrgast.answer import DISCLAIMER, answer
from fahrgast.chunking import article_label
from fahrgast.index import Index
from fahrgast.models import default_models

INDEX = Path(os.environ.get("FAHRGAST_INDEX", "data/index"))
OFFLINE = os.environ.get("FAHRGAST_OFFLINE") == "1"

st.set_page_config(page_title="Fahrgastrechte-Assistent", page_icon="🚆", layout="centered")
st.title("Fahrgastrechte-Assistent")
st.caption(
    "Fragen zu Verspätung, Entschädigung und Erstattung im Bahnverkehr, beantwortet aus der "
    "EU-Verordnung 2021/782. Questions in English work too."
)


@st.cache_resource
def load():
    embedder, llm = default_models(OFFLINE)
    return Index.load(INDEX), embedder, llm


if not (INDEX / "chunks.jsonl").exists():
    st.error("No index found. Run `make data` and `make index` first.")
    st.stop()

index, embedder, llm = load()
if llm.name.startswith("extractive"):
    st.warning(
        "Offline mode: answers quote the best-matching sentence and are much weaker than with Gemini. "
        "Set GEMINI_API_KEY for real answers."
    )

examples = [
    "Mein ICE hatte 75 Minuten Verspätung. Wie viel Entschädigung bekomme ich?",
    "Muss die Bahn mir bei langer Verspätung ein Hotel bezahlen?",
    "Can I get a refund if my train will be more than an hour late?",
]
choice = st.selectbox("Beispiel / example", ["–"] + examples)
question = st.text_input("Ihre Frage / your question", value="" if choice == "–" else choice)

if question:
    with st.spinner("Suche in den Quellen …"):
        result = answer(question, index, embedder, llm)
    if result.abstained:
        st.info(result.text)
    else:
        st.markdown(result.text)
    st.caption(DISCLAIMER[result.lang])
    st.subheader("Quellen" if result.lang == "de" else "Sources")
    for n, hit in enumerate(result.sources, 1):
        c = hit.chunk
        cited = "✅ cited" if n in result.cited else ""
        with st.expander(
            f"[{n}] {article_label(c.article)}{' – ' + c.title if c.title else ''} · {c.lang.upper()} {cited}"
        ):
            st.text(c.text)
            st.markdown(f"[Official text]({c.url})")
