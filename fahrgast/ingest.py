"""Download sources, chunk them and build the search index."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from fahrgast.chunking import chunk_source
from fahrgast.index import Index
from fahrgast.loaders import load_text
from fahrgast.sources import SOURCES

RAW = Path("data/raw")
INDEX = Path("data/index")


def download(raw: Path = RAW) -> list[str]:
    """Fetch each source's official page into ``raw``. Returns messages for the user."""
    import requests

    raw.mkdir(parents=True, exist_ok=True)
    messages = []
    for source in SOURCES:
        target = raw / source.filename
        if target.exists():
            messages.append(f"exists   {target}")
            continue
        if source.filename.endswith(".pdf"):
            messages.append(f"manual   {source.title}: download the PDF from {source.url} and save it as {target}")
            continue
        try:
            response = requests.get(source.url, timeout=60, headers={"User-Agent": "fahrgastrechte-rag/0.1"})
            response.raise_for_status()
        except Exception as exc:  # network errors: tell the user how to do it by hand
            messages.append(f"failed   {source.id}: {exc}. Save {source.url} as {target} manually.")
            continue
        target.write_bytes(response.content)
        manifest = {
            "source": source.id,
            "url": source.url,
            "sha256": hashlib.sha256(response.content).hexdigest(),
            "retrieved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        target.with_suffix(".json").write_text(json.dumps(manifest, indent=2))
        messages.append(f"saved    {target}")
    return messages


def build(embedder, raw: Path = RAW, out: Path = INDEX) -> Index:
    chunks = []
    for source in SOURCES:
        # Accept the expected file or any supported file with the same name stem.
        candidates = [raw / source.filename] + sorted(
            p for p in raw.glob(f"{source.id}.*") if p.suffix.lower() in (".html", ".htm", ".pdf", ".txt", ".md")
        )
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            continue
        chunks.extend(chunk_source(load_text(path), source))
    index = Index.build(chunks, embedder)
    index.save(out)
    return index
