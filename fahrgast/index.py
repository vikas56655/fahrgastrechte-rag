"""Hybrid retrieval: BM25 keyword search fused with dense embeddings.

Legal questions mix exact terms ("Artikel 19", "60 Minuten", "Fahrradmitnahme")
with paraphrase ("my train was very late"). BM25 catches the first, embeddings
the second; reciprocal rank fusion (RRF) combines them without tuning weights.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from fahrgast.chunking import Chunk

STOPWORDS = set(
    """
der die das und oder ein eine einer eines einem den dem des ist sind wird werden mit von zu zur zum
im in auf für bei aus an als auch nicht nach wenn so wie es sie er ich mein meine mir mich
the a an and or of to in on for with by from is are be was were it this that as at if my me i
""".split()
)
UMLAUTS = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "ß": "ss"})
SUFFIXES = ("ungen", "ung", "heit", "keit", "en", "er", "es", "e", "s")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with light German/English suffix stripping and compound n-grams."""
    tokens = []
    text = text.lower().translate(UMLAUTS)
    for token in re.findall(r"\w+", text):
        if token in STOPWORDS or (len(token) < 2 and not token.isdigit()):
            continue
        if not token.isdigit():
            for suffix in SUFFIXES:
                if len(token) > len(suffix) + 3 and token.endswith(suffix):
                    token = token[: -len(suffix)]
                    break
        tokens.append(token)
        # German compounds ("Fahrpreisentschädigung", "Verspätung"): add character
        # 5-grams of long words so parts of a compound can still match.
        if len(token) >= 8 and not token.isdigit():
            tokens.extend(f"#{token[i : i + 5]}" for i in range(len(token) - 4))
    return tokens


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class Index:
    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray, embedder_name: str):
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        self.chunks = chunks
        self.embeddings = embeddings
        self.embedder_name = embedder_name
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> Index:
        if not chunks:
            raise ValueError("No chunks to index. Did ingest find any source files?")
        return cls(chunks, embedder.embed([c.text for c in chunks], query=False), embedder.name)

    def save(self, folder: Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        np.save(folder / "embeddings.npy", self.embeddings)
        (folder / "meta.json").write_text(json.dumps({"embedder": self.embedder_name, "chunks": len(self.chunks)}))

    @classmethod
    def load(cls, folder: Path) -> Index:
        folder = Path(folder)
        with (folder / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f]
        meta = json.loads((folder / "meta.json").read_text())
        return cls(chunks, np.load(folder / "embeddings.npy"), meta["embedder"])

    def search(
        self, query: str, embedder, k: int = 5, lang: str | None = None, rrf_k: int = 60, pool: int = 30
    ) -> list[Hit]:
        """Top ``k`` chunks by reciprocal rank fusion of BM25 and cosine similarity."""
        if embedder.name != self.embedder_name:
            raise ValueError(f"Index built with {self.embedder_name}, queried with {embedder.name}")
        allowed = np.array([lang is None or c.lang == lang for c in self.chunks])
        bm25_scores = np.where(allowed, self.bm25.get_scores(tokenize(query)), -np.inf)
        dense_scores = np.where(allowed, self.embeddings @ embedder.embed([query], query=True)[0], -np.inf)
        bm25_order = [i for i in np.argsort(-bm25_scores)[:pool] if np.isfinite(bm25_scores[i]) and bm25_scores[i] > 0]
        dense_order = [i for i in np.argsort(-dense_scores)[:pool] if np.isfinite(dense_scores[i])]
        fused: dict[int, float] = {}
        for order in (bm25_order, dense_order):
            for rank, i in enumerate(order):
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
        best = sorted(fused, key=fused.get, reverse=True)[:k]
        return [
            Hit(
                self.chunks[i],
                fused[i],
                bm25_order.index(i) + 1 if i in bm25_order else None,
                dense_order.index(i) + 1 if i in dense_order else None,
            )
            for i in best
        ]
