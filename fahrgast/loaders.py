"""Turn downloaded HTML, PDF or text files into plain text."""

from __future__ import annotations

import re
from pathlib import Path


def load_text(path: Path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".html", ".htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = soup.get_text("\n")
    elif suffix == ".pdf":
        from pypdf import PdfReader

        text = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    elif suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {path.name}")
    return normalise(text)


def normalise(text: str) -> str:
    """Collapse whitespace inside lines, drop empty lines, unify dashes and spaces."""
    text = text.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)
