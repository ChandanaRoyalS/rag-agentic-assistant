"""Data structures shared by the ingestion stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Block:
    """A unit of content. ``lines`` are the smallest pieces a chunk may be split between:
    a whole paragraph, one list item, one table row, or one line of code."""

    kind: str  # paragraph | list | table | note | code
    lines: tuple[str, ...]


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]  # headings below the title; () for text before the first heading
    blocks: tuple[Block, ...]

    @property
    def name(self) -> str:
        return " > ".join(self.path)


@dataclass(frozen=True)
class ParsedDocument:
    title: str
    sections: tuple[Section, ...]


@dataclass(frozen=True)
class SourceDocument:
    """A file to ingest, with whatever metadata is known before reading it."""

    doc_id: str
    path: Path
    source: str  # path as recorded on chunks, relative to the project root when inside it
    fmt: str  # md | html | txt
    title: str | None  # None means: use the title found in the file
    doc_type: str = "document"
    product: str = ""
    region: str = "global"
    status: str = "current"
    version: str = ""
    effective: str = ""
    updated: str = ""


@dataclass(frozen=True)
class Skipped:
    source: str
    reason: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    title: str
    doc_type: str
    product: str
    region: str
    status: str
    version: str
    effective: str
    updated: str
    section: str  # first heading in the chunk (a path such as "Setup > Windows"), or ""
    sections: list[str]  # every section heading the chunk contains, in order
    section_index: int  # position in the document of the first section, from 0
    chunk_index: int  # position of the chunk in the document, from 0
    part: int  # 1-based part number when one long section was split
    parts: int  # how many chunks that section was split into (1 = not split)
    token_count: int
    content_hash: str
    text: str

    def to_json(self) -> dict[str, object]:
        return asdict(self)

    @property
    def embedding_text(self) -> str:
        """What gets embedded: the chunk preceded by its document title for context."""
        return embedding_text(self.title, self.text)


def embedding_text(title: str, text: str) -> str:
    return f"{title}\n\n{text}"
