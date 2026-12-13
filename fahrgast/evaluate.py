"""Evaluation harness.

Retrieval is scored against hand-labelled articles: a question about
compensation should retrieve Article 19, in either language version.
Answers are scored on behaviour that can be checked without a human:

* **citation validity**: every cited number points at a retrieved source;
* **cited the right article**: at least one citation is an expected article;
* **required facts**: key numbers (for example "25" for 25 %) appear;
* **abstention**: out-of-scope questions get "not in the sources", in-scope ones do not.

Factual correctness beyond that still needs a human read; ``--dump`` writes
every answer next to its sources for that review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from fahrgast.answer import answer


@dataclass
class Question:
    id: str
    lang: str
    question: str
    answerable: bool
    expected_articles: list[str]
    must_contain: list[str]


def load_questions(path: Path) -> list[Question]:
    with Path(path).open(encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


def _label(hit) -> str:
    return f"{hit.chunk.family}:{hit.chunk.article}"


def retrieval_metrics(questions, index, embedder, ks=(1, 3, 5)) -> dict:
    answerable = [q for q in questions if q.answerable]
    hits_at = {k: 0 for k in ks}
    reciprocal = 0.0
    per_question = []
    for q in answerable:
        labels = [_label(h) for h in index.search(q.question, embedder, k=max(ks), lang=q.lang)]
        rank = next((i + 1 for i, lab in enumerate(labels) if lab in q.expected_articles), None)
        for k in ks:
            hits_at[k] += rank is not None and rank <= k
        reciprocal += 1 / rank if rank else 0.0
        per_question.append({"id": q.id, "rank": rank, "retrieved": labels})
    n = len(answerable) or 1
    return {
        "questions": len(answerable),
        **{f"hit@{k}": hits_at[k] / n for k in ks},
        "mrr": reciprocal / n,
        "per_question": per_question,
    }


def answer_metrics(questions, index, embedder, llm, k: int = 5) -> dict:
    rows = []
    for q in questions:
        a = answer(q.question, index, embedder, llm, k=k)
        cited_labels = [_label(h) for h in a.cited_hits]
        rows.append(
            {
                "id": q.id,
                "question": q.question,
                "answerable": q.answerable,
                "abstained": a.abstained,
                "answer": a.text,
                "cited": cited_labels,
                "invalid_citations": a.invalid_citations,
                "cited_expected": bool(set(cited_labels) & set(q.expected_articles)),
                "facts_present": all(fact in a.text for fact in q.must_contain) if not a.abstained else False,
                "sources": [h.chunk.id for h in a.sources],
            }
        )
    inscope = [r for r in rows if r["answerable"]]
    oos = [r for r in rows if not r["answerable"]]
    with_facts = [r for r, q in zip(rows, questions, strict=True) if q.answerable and q.must_contain]
    answered = [r for r in inscope if not r["abstained"]]

    def share(items, predicate):
        return sum(1 for r in items if predicate(r)) / len(items) if items else None

    return {
        "answered_rate": share(inscope, lambda r: not r["abstained"]),
        "correct_abstention_rate": share(oos, lambda r: r["abstained"]),
        "cited_expected_article": share(answered, lambda r: r["cited_expected"]),
        "citations_all_valid": share(answered, lambda r: not r["invalid_citations"]),
        "required_facts_present": share(with_facts, lambda r: r["facts_present"]),
        "rows": rows,
    }


def run(questions_path: Path, index, embedder, llm, with_answers: bool = True) -> dict:
    questions = load_questions(questions_path)
    report = {
        "embedder": embedder.name,
        "llm": llm.name if with_answers else None,
        "retrieval": retrieval_metrics(questions, index, embedder),
    }
    if with_answers:
        report["answers"] = answer_metrics(questions, index, embedder, llm)
    return report


def to_markdown(report: dict) -> str:
    r = report["retrieval"]
    lines = [
        "# Evaluation report",
        "",
        f"Embedder: `{report['embedder']}` · LLM: `{report['llm']}`",
        "",
        "## Retrieval",
        "",
        f"{r['questions']} in-scope questions (German and English).",
        "",
        "| hit@1 | hit@3 | hit@5 | MRR |",
        "|---|---|---|---|",
        f"| {r['hit@1']:.0%} | {r['hit@3']:.0%} | {r['hit@5']:.0%} | {r['mrr']:.2f} |",
        "",
    ]
    if "answers" in report:
        a = report["answers"]

        def pct(x):
            return "–" if x is None else f"{x:.0%}"

        lines += [
            "## Answers",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| In-scope questions answered (not abstained) | {pct(a['answered_rate'])} |",
            f"| Out-of-scope questions correctly refused | {pct(a['correct_abstention_rate'])} |",
            f"| Answers citing an expected article | {pct(a['cited_expected_article'])} |",
            f"| Answers with only valid citations | {pct(a['citations_all_valid'])} |",
            f"| Answers containing the required figures | {pct(a['required_facts_present'])} |",
            "",
        ]
    return "\n".join(lines)
