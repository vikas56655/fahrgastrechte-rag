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


class RateLimiter:
    """Sliding-window limiter: at most ``per_minute`` units in any 60 seconds.

    The Gemini free tier counts every text in an embedding batch as one request
    (100 per minute for embeddings at the time of writing) and allows only a few
    generation calls per minute, so calls are paced instead of failing.
    """

    def __init__(self, per_minute: int):
        self.per_minute = max(1, per_minute)
        self.sent: list[tuple[float, int]] = []

    def wait(self, units: int = 1) -> None:
        units = min(units, self.per_minute)
        while True:
            now = time.monotonic()
            self.sent = [(t, n) for t, n in self.sent if now - t < 60]
            used = sum(n for _, n in self.sent)
            if used + units <= self.per_minute:
                self.sent.append((now, units))
                return
            time.sleep(max(0.5, 60 - (now - self.sent[0][0]) + 0.5))


def _retry_delay(exc: Exception) -> float | None:
    """Seconds to wait if ``exc`` is a rate-limit error, else None."""
    text = str(exc)
    if "429" not in text and "RESOURCE_EXHAUSTED" not in text:
        return None
    match = re.search(r"retry in ([\d.]+)s|'retryDelay': '(\d+)s'", text)
    seconds = float(next(g for g in match.groups() if g)) if match else 60.0
    return seconds + 2


def _call_with_retry(fn, attempts: int = 6):
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            delay = _retry_delay(exc)
            if delay is None or attempt == attempts - 1:
                raise
            print(f"  rate limit reached, waiting {delay:.0f}s …", flush=True)
            time.sleep(delay)


EMBED_LIMIT = RateLimiter(int(os.environ.get("GEMINI_EMBED_PER_MINUTE", "90")))
CHAT_LIMIT = RateLimiter(int(os.environ.get("GEMINI_CHAT_PER_MINUTE", "8")))


class GeminiEmbedder:
    def __init__(self, model: str = DEFAULT_EMBED_MODEL, batch_size: int = 20, dim: int | None = 768):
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
            EMBED_LIMIT.wait(len(batch))
            result = _call_with_retry(
                lambda batch=batch: self.client.models.embed_content(model=self.model, contents=batch, config=config)
            )
            vectors.extend(e.values for e in result.embeddings)
            if len(texts) > self.batch_size:
                print(f"  embedded {min(start + self.batch_size, len(texts))}/{len(texts)} chunks", flush=True)
        return _normalise(np.asarray(vectors, dtype=np.float32))


class GeminiLLM:
    def __init__(self, model: str = DEFAULT_CHAT_MODEL):
        from google import genai

        self.client = genai.Client()
        self.model = model
        self.name = f"gemini:{model}"

    def generate(self, system: str, prompt: str) -> str:
        from google.genai import types

        CHAT_LIMIT.wait()
        response = _call_with_retry(
            lambda: self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system, temperature=0.0),
            )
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
