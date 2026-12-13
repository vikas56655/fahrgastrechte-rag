"""Grounded answering with numbered citations and explicit abstention."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from fahrgast.chunking import article_label
from fahrgast.index import Hit, Index

ABSTAIN = "NOT_IN_SOURCES"

SYSTEM = f"""You answer questions about rail passenger rights in Germany and the EU.
Rules:
1. Use ONLY the numbered sources in the prompt. Do not use outside knowledge.
2. After every claim, cite its source number in square brackets, for example [2].
3. If the sources do not answer the question, reply with exactly {ABSTAIN} and nothing else.
4. Answer in the language of the question (German or English), in at most 5 sentences.
5. State numbers, percentages and time limits exactly as the sources give them.
6. This is general information, not legal advice; do not tell the user what they will be paid in their specific case
   unless the sources make it unambiguous."""

DISCLAIMER = {
    "de": "Allgemeine Information, keine Rechtsberatung. Maßgeblich ist der Gesetzestext.",
    "en": "General information, not legal advice. The legal text is authoritative.",
}

GERMAN_HINTS = re.compile(r"\b(ich|mein|meine|der|die|das|und|nicht|wie|was|kann|bekomme|zug|verspätung)\b", re.I)


def detect_lang(text: str) -> str:
    return "de" if len(GERMAN_HINTS.findall(text)) >= 2 or re.search(r"[äöüß]", text) else "en"


@dataclass
class Answer:
    question: str
    lang: str
    text: str
    abstained: bool
    sources: list[Hit]
    cited: list[int] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)

    @property
    def cited_hits(self) -> list[Hit]:
        return [self.sources[n - 1] for n in self.cited if 1 <= n <= len(self.sources)]


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        blocks.append(f"[{n}] {c.source_id} · {article_label(c.article)}\n{c.text}")
    return "SOURCES:\n" + "\n\n".join(blocks) + f"\n\nQUESTION: {question}"


def parse_citations(text: str, n_sources: int) -> tuple[list[int], list[int]]:
    numbers = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        numbers.extend(int(x) for x in group.split(","))
    seen = list(dict.fromkeys(numbers))
    valid = [n for n in seen if 1 <= n <= n_sources]
    invalid = [n for n in seen if not 1 <= n <= n_sources]
    return valid, invalid


def answer(question: str, index: Index, embedder, llm, k: int = 5, same_language: bool = True) -> Answer:
    lang = detect_lang(question)
    hits = index.search(question, embedder, k=k, lang=lang if same_language else None)
    if not hits:  # e.g. no source in that language: fall back to all languages
        hits = index.search(question, embedder, k=k)
    raw = llm.generate(SYSTEM, build_prompt(question, hits))
    abstained = raw.strip().upper().startswith(ABSTAIN)
    cited, invalid = ([], []) if abstained else parse_citations(raw, len(hits))
    # An answer with no valid citation is treated as unsupported.
    if not abstained and not cited:
        abstained = True
    text = (
        ("Dazu finde ich in den Quellen keine Antwort." if lang == "de" else "The sources do not answer this question.")
        if abstained
        else raw
    )
    return Answer(question, lang, text, abstained, hits, cited, invalid)
