from pathlib import Path

import pytest

from fahrgast import evaluate, ingest
from fahrgast.answer import ABSTAIN, answer, build_prompt, detect_lang, parse_citations
from fahrgast.chunking import split_articles, window
from fahrgast.index import Index, tokenize
from fahrgast.models import ExtractiveLLM, HashingEmbedder

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def embedder():
    return HashingEmbedder()


@pytest.fixture(scope="module")
def index(tmp_path_factory, embedder):
    return ingest.build(embedder, raw=FIXTURES, out=tmp_path_factory.mktemp("index"))


class FixedLLM:
    """Returns a canned reply, to test how answers are post-processed."""

    name = "fixed"

    def __init__(self, reply):
        self.reply = reply

    def generate(self, system, prompt):
        self.prompt = prompt
        return self.reply


def test_articles_split_on_headings_not_references():
    text = "Intro\nArticle 1\nScope\nSee Article 19 for details.\nArticle 19\nCompensation\nBody text."
    articles = [(a, t) for a, t, _ in split_articles(text)]
    assert articles == [("preamble", ""), ("1", "Scope"), ("19", "Compensation")]


def test_german_paragraph_and_annex_headings():
    text = "§ 8\nFahrpreiserstattung\nText.\nANHANG II\nInformationen\nMehr Text."
    assert [a for a, _, _ in split_articles(text)] == ["§ 8", "annex-II"]


def test_long_articles_are_windowed_with_overlap():
    body = "\n".join(f"Paragraph {i} " + "x" * 90 for i in range(30))
    pieces = window(body, size=500, overlap=50)
    assert len(pieces) > 1
    assert all(len(p) <= 650 for p in pieces)


def test_chunks_keep_article_and_heading(index):
    chunk = next(c for c in index.chunks if c.source_id == "eu2021_782_en" and c.article == "19")
    assert chunk.text.startswith("Article 19 – Compensation for the ticket price")
    assert chunk.url.startswith("https://eur-lex.europa.eu/")


def test_tokenizer_handles_umlauts_and_compounds():
    tokens = tokenize("Fahrräder und Fahrpreisentschädigung")
    assert "fahrrad" in tokens
    assert any(t.startswith("#") and "entsc" in t for t in tokens)


def test_index_round_trip(index, embedder, tmp_path):
    index.save(tmp_path)
    loaded = Index.load(tmp_path)
    assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
    with pytest.raises(ValueError, match="Index built with"):
        loaded.search("test", HashingEmbedder(dim=64))


@pytest.mark.parametrize(
    ("question", "lang", "article"),
    [
        ("How much compensation do I get for a 90 minute delay?", "en", "19"),
        ("Can I get a refund instead of continuing my journey?", "en", "18"),
        ("Mein Zug war 80 Minuten zu spät. Wie viel Entschädigung bekomme ich?", "de", "19"),
        ("Darf ich mein Fahrrad mitnehmen?", "de", "6"),
    ],
)
def test_retrieval_finds_the_right_article(index, embedder, question, lang, article):
    hits = index.search(question, embedder, k=3, lang=lang)
    assert hits[0].chunk.article == article
    assert all(h.chunk.lang == lang for h in hits)


def test_language_detection():
    assert detect_lang("Wie viel Entschädigung bekomme ich?") == "de"
    assert detect_lang("How much compensation do I get?") == "en"


def test_citations_are_parsed_and_validated():
    assert parse_citations("Yes [1], and also [2, 3]. Not [9].", n_sources=3) == ([1, 2, 3], [9])


def test_prompt_numbers_every_source(index, embedder):
    hits = index.search("compensation", embedder, k=3)
    prompt = build_prompt("Q?", hits)
    assert all(f"[{n}]" in prompt for n in (1, 2, 3))
    assert prompt.rstrip().endswith("QUESTION: Q?")


def test_answer_without_citation_counts_as_abstention(index, embedder):
    result = answer("How much compensation?", index, embedder, FixedLLM("You get 25 percent."))
    assert result.abstained


def test_explicit_abstention(index, embedder):
    result = answer("What does a BahnCard cost?", index, embedder, FixedLLM(ABSTAIN))
    assert result.abstained and result.cited == []


def test_valid_answer_keeps_citations(index, embedder):
    result = answer("How much compensation for 90 minutes?", index, embedder, FixedLLM("25 % [1]. Also [7]."))
    assert not result.abstained
    assert result.cited == [1] and result.invalid_citations == [7]


def test_offline_pipeline_answers_and_refuses(index, embedder):
    llm = ExtractiveLLM()
    good = answer("How much compensation for a delay of 60 to 119 minutes?", index, embedder, llm)
    assert not good.abstained and "25" in good.text
    refused = answer("What is the best restaurant at Köln Hbf?", index, embedder, llm)
    assert refused.abstained


def test_evaluation_report(index, embedder):
    report = evaluate.run(Path("eval/questions.jsonl"), index, embedder, ExtractiveLLM())
    assert report["retrieval"]["questions"] == 16
    assert 0 <= report["retrieval"]["mrr"] <= 1
    assert report["answers"]["correct_abstention_rate"] is not None
    assert "| hit@1 |" in evaluate.to_markdown(report)


def test_rate_limiter_and_retry_delay(monkeypatch):
    from fahrgast import models

    slept = []
    monkeypatch.setattr(models.time, "sleep", lambda s: slept.append(s))
    limiter = models.RateLimiter(per_minute=3)
    limiter.wait(2)
    limiter.sent[0] = (limiter.sent[0][0] - 61, 2)  # pretend the first call was a minute ago
    limiter.wait(2)
    assert slept == []
    err = Exception("429 RESOURCE_EXHAUSTED ... Please retry in 56.0093s.")
    assert models._retry_delay(err) == pytest.approx(58.0093)
    assert models._retry_delay(ValueError("bad input")) is None
