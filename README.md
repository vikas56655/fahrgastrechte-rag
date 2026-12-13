# Fahrgastrechte-RAG

**A bilingual (German/English) retrieval-augmented assistant for rail passenger rights in the EU and Germany. Every answer cites the article it comes from, and the system says so when the sources don't cover a question.**

[![Tests](https://github.com/vikas56655/fahrgastrechte-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/vikas56655/fahrgastrechte-rag/actions/workflows/ci.yml)
![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-000000?style=flat-square&logo=python&logoColor=white)
![Gemini](https://img.shields.io/badge/LLM-Gemini-000000?style=flat-square)
![License: MIT](https://img.shields.io/badge/license-MIT-000000?style=flat-square)

> *"Mein ICE hatte 75 Minuten Verspätung. Wie viel Entschädigung bekomme ich?"*
> → an answer grounded in **Regulation (EU) 2021/782, Article 19**, with the passage cited and a link to the official text.

> **Status.** Pipeline, evaluation harness and tests are complete. Evaluation results on the real legal text are produced by `make eval` with a Gemini key and are not yet published in this README. The evaluation questions were drafted by hand and their expected articles should be checked against the regulation.

## Why this design

| Decision | Reason |
|---|---|
| **Article-aware chunking** | Law is cited by article, so chunks never cross an article boundary and each one carries its article number and heading. |
| **Hybrid retrieval (BM25 + embeddings, fused with RRF)** | Legal questions mix exact terms ("Artikel 19", "60 Minuten") with paraphrase ("my train was very late"). Keyword search catches the first, embeddings the second. Reciprocal rank fusion combines them without tuning weights. |
| **German compound handling** | "Fahrpreisentschädigung" should match "Entschädigung": BM25 also indexes character 5-grams of long words, and umlauts are folded. |
| **Same-language retrieval** | A German question searches the German text first, so quotes and citations match the user's language. |
| **Mandatory citations** | The model must cite source numbers. An answer with no valid citation is treated as unsupported and replaced with a refusal. |
| **Explicit abstention** | Out-of-scope questions (ticket prices, routes) get "the sources don't answer this", not a guess. |
| **Measured, not assumed** | A labelled question set scores retrieval (hit@k, MRR) and answer behaviour (correct refusals, valid citations, required figures). |

## Architecture

```mermaid
flowchart LR
  S[EUR-Lex HTML<br/>DE + EN] --> L[loaders.py]
  L --> C[chunking.py<br/>article-aware]
  C --> I[(index.py<br/>BM25 + Gemini embeddings)]
  Q[Question] --> D[detect language]
  D --> I
  I -->|top-k, RRF| P[answer.py<br/>numbered sources]
  P --> G[Gemini]
  G --> V{valid citations?}
  V -->|yes| A[Answer + sources]
  V -->|no| R[Refusal]
  E[eval/questions.jsonl] --> M[evaluate.py<br/>hit@k, MRR, refusals]
  I --> M
  G --> M
```

## Quick start

```sh
git clone https://github.com/vikas56655/fahrgastrechte-rag.git
cd fahrgastrechte-rag
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env              # then put your key in .env
export $(grep -v '^#' .env | xargs)

make data     # downloads the regulation (DE + EN) from EUR-Lex into data/raw/
make index    # chunks and embeds it into data/index/
fahrgast ask "Mein Zug hatte 75 Minuten Verspätung. Wie viel Entschädigung bekomme ich?"
make eval     # writes reports/eval_report.md
make app      # Streamlit UI
```

No key? `make offline-demo` runs the whole pipeline on small test fixtures with a hashing embedder and an extractive answerer. It shows that the plumbing works; its answers are not representative.

## Evaluation

`eval/questions.jsonl` holds 16 in-scope questions (8 German, 8 English) labelled with the article that answers them, plus 4 out-of-scope questions that must be refused.

| Metric | What it checks |
|---|---|
| hit@1, hit@3, hit@5, MRR | Is the labelled article among the top retrieved chunks, and how high? |
| Correct refusals | Out-of-scope questions get "not in the sources" |
| Answered rate | In-scope questions are not refused |
| Cited an expected article | At least one citation points at the labelled article |
| Valid citations | Every cited number refers to a retrieved source |
| Required figures | Key numbers (for example 25 % or 50 %) appear in the answer |

Factual correctness beyond these checks still needs a human: `reports/eval_report.json` lists every answer next to its sources for review.

## Project structure

```
fahrgast/
  sources.py    official sources and URLs
  loaders.py    HTML / PDF / text → plain text
  chunking.py   article-aware chunking
  index.py      BM25 + embeddings, reciprocal rank fusion
  models.py     Gemini embedder and LLM, offline stand-ins
  answer.py     prompt, citations, refusals
  evaluate.py   retrieval and answer metrics
  cli.py        fahrgast download | ingest | ask | eval
app/app.py      Streamlit UI
eval/           labelled question set
tests/          unit tests and fixtures (CI on Python 3.11–3.13)
docs/           how it works
```

## Limits

- Covers Regulation (EU) 2021/782. National rules (the EVO, operator conditions such as DB's Beförderungsbedingungen) can be added in `sources.py`; the EVO is listed but must be downloaded by hand.
- General information, **not legal advice**. The legal text is authoritative.
- Gemini model names change over time; set `GEMINI_MODEL` and `GEMINI_EMBED_MODEL` if the defaults are retired.

## Roadmap

- [ ] Publish evaluation results on the full regulation
- [ ] Add the EVO and DB's passenger conditions
- [ ] LLM-as-judge faithfulness check, validated against a human-labelled sample
- [ ] Link with [RailIntel Germany](https://github.com/vikas56655/railintel-germany): "How late was my train, and what am I owed?"

## Sources

- [Regulation (EU) 2021/782](https://eur-lex.europa.eu/eli/reg/2021/782/oj) on rail passengers' rights and obligations, via EUR-Lex. © European Union; reuse is authorised under the [EUR-Lex legal notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html).

---

Independent portfolio project by [Vikas Singh](https://vikas56655.github.io). Not affiliated with Deutsche Bahn. MIT licence for the code.
