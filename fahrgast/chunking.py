"""Article-aware chunking.

Legal text is cited by article, so chunks never cross an article boundary.
Each chunk records which article it belongs to; long articles are split into
overlapping windows that keep the article heading at the top, so a retrieved
window still says where it comes from.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

HEADING = re.compile(
    r"^(?:(?P<kind>Artikel|Article|Art\.)\s+(?P<num>\d+[a-z]?)"
    r"|§\s*(?P<para>\d+[a-z]?)"
    r"|(?P<annex>ANHANG|ANNEX)\s+(?P<annex_num>[IVX]+))\b\.?\s*(?P<rest>.*)$"
)


def article_label(article: str) -> str:
    """Human-readable label: "Article 19", "§ 8", "Annex II" or "Preamble"."""
    if article == "preamble":
        return "Preamble"
    if article.startswith("annex-"):
        return f"Annex {article[6:]}"
    return article if article.startswith("§") else f"Article {article}"


@dataclass
class Chunk:
    id: str
    source_id: str
    family: str
    lang: str
    article: str  # "19", "§ 8", "annex-II" or "preamble"
    title: str  # the article's heading line, if any
    text: str
    url: str

    def to_dict(self) -> dict:
        return asdict(self)


def split_articles(text: str) -> list[tuple[str, str, str]]:
    """Return (article, title, body) for each article in ``text``.

    Text before the first heading becomes the ``preamble`` (recitals). A
    heading must sit on its own line, which is how EUR-Lex and gesetze-im-internet
    render them; references inside sentences ("see Article 19") are not headings.
    """
    lines = text.splitlines()
    sections: list[tuple[str, str, list[str]]] = [("preamble", "", [])]
    for i, line in enumerate(lines):
        match = HEADING.match(line)
        is_heading = match and (len(line) < 120) and not line.rstrip().endswith((",", ";"))
        if is_heading:
            if match.group("num"):
                article = match.group("num")
            elif match.group("para"):
                article = f"§ {match.group('para')}"
            else:
                article = f"annex-{match.group('annex_num')}"
            rest = match.group("rest").strip()
            title = rest or (lines[i + 1] if i + 1 < len(lines) and not HEADING.match(lines[i + 1]) else "")
            sections.append((article, title, []))
        else:
            sections[-1][2].append(line)
    out = []
    for article, title, body in sections:
        body_text = "\n".join(body).strip()
        if title and body_text.startswith(title):
            body_text = body_text[len(title) :].strip()
        if body_text:
            out.append((article, title, body_text))
    return out


def window(text: str, size: int, overlap: int) -> list[str]:
    """Split on paragraph boundaries into pieces of about ``size`` characters."""
    if len(text) <= size:
        return [text]
    paragraphs = text.split("\n")
    pieces, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 1 > size:
            pieces.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current}\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def chunk_source(text: str, source, size: int = 1400, overlap: int = 200) -> list[Chunk]:
    """Chunk one source document into article-scoped windows."""
    chunks: list[Chunk] = []
    for article, title, body in split_articles(text):
        label = article_label(article)
        for n, piece in enumerate(window(body, size, overlap)):
            header = f"{label}{' – ' + title if title else ''}"
            chunks.append(
                Chunk(
                    id=f"{source.id}:{article}:{n}",
                    source_id=source.id,
                    family=source.family,
                    lang=source.lang,
                    article=article,
                    title=title,
                    text=f"{header}\n{piece}",
                    url=source.url,
                )
            )
    return chunks
