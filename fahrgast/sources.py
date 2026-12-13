"""The legal sources the assistant answers from.

Only primary sources are used: the EU rail passenger rights regulation in
German and English, and optionally the German railway transport ordinance
(EVO). Each source keeps its official URL so every answer can link back to it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    id: str  # stable id used in chunk ids and evaluation labels
    family: str  # the same law in different languages shares a family
    title: str
    lang: str  # "de" or "en"
    url: str
    filename: str  # expected file name in data/raw/


SOURCES: tuple[Source, ...] = (
    Source(
        id="eu2021_782_en",
        family="eu2021_782",
        title="Regulation (EU) 2021/782 on rail passengers' rights and obligations",
        lang="en",
        url="https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32021R0782",
        filename="eu2021_782_en.html",
    ),
    Source(
        id="eu2021_782_de",
        family="eu2021_782",
        title="Verordnung (EU) 2021/782 über die Rechte und Pflichten der Fahrgäste im Eisenbahnverkehr",
        lang="de",
        url="https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=CELEX:32021R0782",
        filename="eu2021_782_de.html",
    ),
    Source(
        id="evo_de",
        family="evo",
        title="Eisenbahn-Verkehrsordnung (EVO)",
        lang="de",
        url="https://www.gesetze-im-internet.de/evo/",
        filename="evo_de.pdf",
    ),
)


def by_id(source_id: str) -> Source:
    for source in SOURCES:
        if source.id == source_id:
            return source
    raise KeyError(source_id)
