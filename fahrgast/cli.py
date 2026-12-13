"""Command line: fahrgast download | ingest | ask | eval"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fahrgast import evaluate, ingest
from fahrgast.answer import DISCLAIMER, answer
from fahrgast.chunking import article_label
from fahrgast.index import Index
from fahrgast.models import default_models


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="fahrgast", description="Rail passenger rights assistant (RAG)")
    p.add_argument("--offline", action="store_true", help="hashing embedder and extractive answers, no API calls")
    p.add_argument("--index", type=Path, default=ingest.INDEX)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="fetch the official source documents into data/raw")
    ing = sub.add_parser("ingest", help="chunk the sources and build the index")
    ing.add_argument("--raw", type=Path, default=ingest.RAW)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=5)
    ev = sub.add_parser("eval", help="run the evaluation set")
    ev.add_argument("--questions", type=Path, default=Path("eval/questions.jsonl"))
    ev.add_argument("--out", type=Path, default=Path("reports"))
    ev.add_argument("--retrieval-only", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "download":
        for line in ingest.download():
            print(line)
        return 0

    embedder, llm = default_models(args.offline)
    if args.cmd == "ingest":
        index = ingest.build(embedder, raw=args.raw, out=args.index)
        print(f"Indexed {len(index.chunks)} chunks with {embedder.name} into {args.index}")
        return 0

    index = Index.load(args.index)
    if args.cmd == "ask":
        result = answer(args.question, index, embedder, llm, k=args.k)
        print(result.text, "\n")
        for n, hit in enumerate(result.sources, 1):
            mark = "*" if n in result.cited else " "
            print(f" {mark}[{n}] {hit.chunk.source_id} {article_label(hit.chunk.article)} – {hit.chunk.title}")
        print(f"\n{DISCLAIMER[result.lang]}")
        return 0

    if args.cmd == "eval":
        report = evaluate.run(args.questions, index, embedder, llm, with_answers=not args.retrieval_only)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.out / "eval_report.md").write_text(evaluate.to_markdown(report), encoding="utf-8")
        print(evaluate.to_markdown(report))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
