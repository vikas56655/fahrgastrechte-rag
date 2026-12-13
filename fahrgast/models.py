"""Embedding and generation back ends.

Gemini is used for real runs. The ``Hashing`` embedder and ``Extractive`` LLM
need no network or key: they make the tests and CI deterministic and let the
pipeline run end to end offline, with clearly weaker quality.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from typing import Protocol

import numpy as np

DEFAULT_EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-001")
DEFAULT_CHAT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray: ...


class LLM(Protocol):
    name: str

    def generate(self, system: str, prompt: str) -> str: ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class HashingEmbedder:
    """Bag-of-words feature hashing. Offline and deterministic; no semantics."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0 if (h >> 64) % 2 else -1.0
        return _normalise(out)


class GeminiEmbedder:
    def __init__(self, model: str = DEFAULT_EMBED_MODEL, batch_size: int = 50, dim: int | None = 768):
        from google import genai

        self.client = genai.Client()  # reads GEMINI_API_KEY from the environment
        self.model = model
        self.batch_size = batch_size
        self.dim = dim
        self.name = f"gemini:{model}:{dim or 'full'}"

    def embed(self, texts: list[str], *, query: bool) -> np.ndarray:
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT",
            output_dimensionality=self.dim,
        )
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            for attempt in range(4):
                try:
                    result = self.client.models.embed_content(model=self.model, contents=batch, config=config)
                    break
                except Exception:  # rate limits on the free tier: back off and retry
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt * 5)
            vectors.extend(e.values for e in result.embeddings)
        return _normalise(np.asarray(vectors, dtype=np.float32))


class GeminiLLM:
    def __init__(self, model: str = DEFAULT_CHAT_MODEL):
        from google import genai

        self.client = genai.Client()
        self.model = model
        self.name = f"gemini:{model}"

    def generate(self, system: str, prompt: str) -> str:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0.0),
        )
        return (response.text or "").strip()


class ExtractiveLLM:
    """Offline stand-in: quotes the best-matching sentence of the first source."""

    name = "extractive-offline"

    def generate(self, system: str, prompt: str) -> str:
        from fahrgast.index import tokenize

        def overlap(a: set, b: set) -> float:
            words = {t for t in a & b if not t.startswith("#")}
            grams = {t for t in a & b if t.startswith("#")}
            return len(words) + 0.2 * len(grams)

        q_tokens = set(tokenize(prompt.split("QUESTION:", 1)[-1]))
        blocks = re.findall(r"\[(\d+)\][^\n]*\n(.*?)(?=\n\[\d+\]|\nQUESTION:)", prompt, flags=re.S)
        best, best_score = None, 0
        for number, body in blocks:
            for sentence in re.split(r"(?<=[.;])\s+|\n", body):
                score = overlap(q_tokens, set(tokenize(sentence)))
                if score > best_score:
                    best, best_score = (number, sentence.strip()), score
        if not best or best_score < 2:
            return "NOT_IN_SOURCES"
        return f"{best[1]} [{best[0]}]"


def default_models(offline: bool) -> tuple[Embedder, LLM]:
    if offline or not os.environ.get("GEMINI_API_KEY"):
        return HashingEmbedder(), ExtractiveLLM()
    return GeminiEmbedder(), GeminiLLM()
