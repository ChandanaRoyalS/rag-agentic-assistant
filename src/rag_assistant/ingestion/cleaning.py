"""Text normalization and boilerplate detection, shared by every loader."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

from rag_assistant.ingestion.models import Block, ParsedDocument, Section

# Code points are written as numbers so no invisible character hides in this file.
_TRANSLATE: dict[int, str | None] = {
    # spaces that are not U+0020
    0x00A0: " ",  # no-break space
    0x2002: " ",  # en space
    0x2003: " ",  # em space
    0x2007: " ",  # figure space
    0x2009: " ",  # thin space
    0x200A: " ",  # hair space
    0x202F: " ",  # narrow no-break space
    # invisible characters
    0x00AD: None,  # soft hyphen
    0x200B: None,  # zero-width space
    0x200C: None,  # zero-width non-joiner
    0x200D: None,  # zero-width joiner
    0x2060: None,  # word joiner
    0xFEFF: None,  # byte-order mark
    # typographic quotes
    0x2018: "'",
    0x2019: "'",
    0x201A: "'",
    0x201C: '"',
    0x201D: '"',
    0x201E: '"',
}
_WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Canonical Unicode, plain spaces and quotes, single spaces, no edge whitespace."""
    text = unicodedata.normalize("NFC", text).translate(_TRANSLATE)
    return _WHITESPACE.sub(" ", text).strip()


#: Lines and paragraphs that are page furniture, not content. Matched against
#: normalized text. Extend per corpus with ``ingestion.boilerplate_patterns``.
BOILERPLATE: tuple[str, ...] = (
    r"(?i)^was this (article|page|answer) helpful\b",
    r"(?i)^(©|\(c\)|copyright\b).*\ball rights reserved\b",
    r"(?i)^last (updated|modified|reviewed)\b",
    r"(?i)^document( id)?: \S+$",
    r"^[A-Z][A-Z ]{0,40} HELP CENT(ER|RE)$",
    r"(?i)^exported from .* on \d{4}-\d{2}-\d{2}$",
    r"(?i)^\[end of document\]$",
    r"(?i)\bpage \d+ of \d+$",
    r"(?i)^we use cookies\b",
)


class BoilerplateFilter:
    def __init__(self, extra_patterns: Iterable[str] = ()) -> None:
        self._patterns = [re.compile(p) for p in (*BOILERPLATE, *extra_patterns)]
        self.removed = 0

    def matches(self, text: str) -> bool:
        if any(p.search(text) for p in self._patterns):
            self.removed += 1
            return True
        return False


_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_STRONG = re.compile(r"(\*\*|__)(.+?)\1")
_MD_EMPHASIS = re.compile(r"(?<![\w*_])([*_])(\S(?:.*?\S)?)\1(?![\w*_])")
_MD_CODE = re.compile(r"`([^`]*)`")


def strip_inline_markdown(text: str) -> str:
    """Remove link targets and emphasis markers, keeping the visible words."""
    text = _MD_LINK.sub(r"\1", text)
    text = _MD_STRONG.sub(r"\2", text)
    text = _MD_EMPHASIS.sub(r"\2", text)
    return _MD_CODE.sub(r"\1", text)


def sentence_case(heading: str) -> str:
    """Soften an ALL-CAPS heading. Acronyms inside it lose their capitals."""
    return heading.capitalize() if heading.isupper() and len(heading) > 3 else heading


class DocumentBuilder:
    """Collects what a loader finds into a :class:`ParsedDocument`.

    Loaders call :meth:`heading`, :meth:`paragraph`, :meth:`list_items`,
    :meth:`table`, :meth:`note` and :meth:`code` in reading order. The builder normalizes
    text, drops boilerplate, and keeps track of the heading path.
    """

    def __init__(self, boilerplate: BoilerplateFilter) -> None:
        self._boilerplate = boilerplate
        self.title: str | None = None
        self._path: tuple[str, ...] = ()
        self._blocks: list[Block] = []
        self._sections: list[Section] = []

    def _flush(self) -> None:
        if self._blocks:
            self._sections.append(Section(self._path, tuple(self._blocks)))
            self._blocks = []

    def heading(self, level: int, text: str) -> None:
        text = normalize_text(text)
        if not text:
            return
        if level <= 1 and self.title is None and not self._sections and not self._blocks:
            self.title = text
            return
        self._flush()
        depth = min(max(level - 2, 0), len(self._path))
        self._path = (*self._path[:depth], text)

    def paragraph(self, text: str) -> None:
        text = normalize_text(text)
        if text and not self._boilerplate.matches(text):
            self._blocks.append(Block("paragraph", (text,)))

    def note(self, text: str) -> None:
        text = normalize_text(text)
        text = re.sub(r"(?i)^note:\s*", "", text)
        if text:
            self._blocks.append(Block("note", (f"Note: {text}",)))

    def list_items(self, items: Sequence[str], *, ordered: bool) -> None:
        cleaned = [t for t in (normalize_text(i) for i in items) if t]
        if cleaned:
            lines = tuple(
                f"{n}. {item}" if ordered else f"- {item}" for n, item in enumerate(cleaned, 1)
            )
            self._blocks.append(Block("list", lines))

    def code(self, lines: Sequence[str]) -> None:
        """Preformatted text: one unit per line, indentation dropped, never boilerplate."""
        cleaned = tuple(t for t in (normalize_text(line) for line in lines) if t)
        if cleaned:
            self._blocks.append(Block("code", cleaned))

    def table(self, header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
        """Each row becomes one self-describing line: ``Header: cell | Header: cell``."""
        names = [normalize_text(h) for h in header]
        lines: list[str] = []
        for row in rows:
            cells = [normalize_text(c) for c in row]
            if not any(cells):
                continue
            pairs = [
                f"{names[i]}: {cell}" if i < len(names) and names[i] else cell
                for i, cell in enumerate(cells)
            ]
            lines.append(" | ".join(pairs))
        if lines:
            self._blocks.append(Block("table", tuple(lines)))

    def build(self, fallback_title: str) -> ParsedDocument:
        self._flush()
        return ParsedDocument(self.title or fallback_title, tuple(self._sections))
