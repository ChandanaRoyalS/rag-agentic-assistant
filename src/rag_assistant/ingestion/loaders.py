"""Parsers for Markdown, HTML and plain text.

Each parser reads one format and reports headings, paragraphs, lists, tables
and notes to a :class:`DocumentBuilder`. Page furniture (navigation, scripts,
front matter, export headers and footers) is dropped here; the builder applies
text normalization and the shared boilerplate patterns.

Only the standard library is used, so loading works offline with no extras.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser

from rag_assistant.ingestion.cleaning import (
    BoilerplateFilter,
    DocumentBuilder,
    normalize_text,
    sentence_case,
    strip_inline_markdown,
)
from rag_assistant.ingestion.models import ParsedDocument

SUPPORTED: dict[str, str] = {
    ".md": "md",
    ".markdown": "md",
    ".html": "html",
    ".htm": "html",
    ".txt": "txt",
}


def parse(
    text: str, fmt: str, *, fallback_title: str, boilerplate: BoilerplateFilter
) -> ParsedDocument:
    builder = DocumentBuilder(boilerplate)
    if fmt == "md":
        _parse_markdown(text, builder)
    elif fmt == "html":
        _parse_html(text, builder)
    elif fmt == "txt":
        _parse_plain(text, builder, boilerplate)
    else:
        raise ValueError(f"unsupported format: {fmt}")
    return builder.build(fallback_title)


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #

_FRONT_MATTER = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.DOTALL)
_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")
_BULLET = re.compile(r"^[-*+]\s+(.*)$")
_ORDERED = re.compile(r"^\d+[.)]\s+(.*)$")
_RULE = re.compile(r"^(-{3,}|\*{3,}|_{3,})$")
_TABLE_DIVIDER = re.compile(r"^[\s|:-]+$")
_FENCE = re.compile(r"^(`{3,}|~{3,})")


def _md_starts_block(line: str) -> bool:
    return bool(
        _ATX.match(line)
        or _BULLET.match(line)
        or _ORDERED.match(line)
        or line.startswith(("|", ">"))
    )


def _parse_markdown(text: str, builder: DocumentBuilder) -> None:
    lines = [line.rstrip() for line in _FRONT_MATTER.sub("", text, count=1).splitlines()]
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            builder.paragraph(strip_inline_markdown(" ".join(paragraph)))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        following = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if not line:
            flush()
            i += 1
            continue

        # Fenced code is kept line by line and never read as headings or lists.
        if match := _FENCE.match(line):
            flush()
            fence = match.group(1)
            i += 1
            code: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith(fence):
                code.append(lines[i])
                i += 1
            i += 1  # the closing fence, or the end of the file
            builder.code(code)
            continue

        # Setext headings: a line of text underlined with = or -.
        if not paragraph and following and not _md_starts_block(line):
            if set(following) == {"="}:
                builder.heading(1, strip_inline_markdown(line))
                i += 2
                continue
            if set(following) == {"-"} and len(following) >= 2:
                builder.heading(2, strip_inline_markdown(line))
                i += 2
                continue

        if _RULE.match(line):
            flush()
            i += 1
            continue

        if match := _ATX.match(line):
            flush()
            builder.heading(len(match.group(1)), strip_inline_markdown(match.group(2)))
            i += 1
            continue

        if line.startswith("|"):
            flush()
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip()
                if not _TABLE_DIVIDER.match(row):
                    cells = row.strip("|").split("|")
                    rows.append([strip_inline_markdown(c.strip()) for c in cells])
                i += 1
            if rows:
                builder.table(rows[0], rows[1:])
            continue

        if _BULLET.match(line) or _ORDERED.match(line):
            flush()
            ordered = bool(_ORDERED.match(line))
            pattern = _ORDERED if ordered else _BULLET
            items: list[str] = []
            while i < len(lines) and lines[i].strip():
                current = lines[i].strip()
                if match := pattern.match(current):
                    items.append(match.group(1))
                elif lines[i].startswith((" ", "\t")) and items:
                    items[-1] += " " + current  # wrapped continuation of the item
                else:
                    break
                i += 1
            builder.list_items([strip_inline_markdown(item) for item in items], ordered=ordered)
            continue

        if line.startswith(">"):
            flush()
            quoted: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quoted.append(lines[i].strip().lstrip(">").strip())
                i += 1
            content = strip_inline_markdown(" ".join(quoted))
            if re.match(r"(?i)note:", content):
                builder.note(content)
            else:
                builder.paragraph(content)
            continue

        # A breadcrumb trail above the title is navigation, not content.
        if builder.title is None and line.startswith("[") and " > " in line:
            i += 1
            continue

        paragraph.append(line)
        i += 1
    flush()


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #

_VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "wbr",
}
_SKIP_TAGS = {
    "head",
    "script",
    "style",
    "nav",
    "aside",
    "footer",
    "form",
    "button",
    "noscript",
    "svg",
    "iframe",
}
_SKIP_MARKER = re.compile(
    r"cookie|banner|feedback|sidebar|breadcrumb|(?:^|[\s_-])(?:meta|nav|menu|footer|advert)(?:$|[\s_-])",
    re.IGNORECASE,
)
_NOTE_MARKER = re.compile(r"callout|admonition|(?:^|[\s_-])note(?:$|[\s_-])", re.IGNORECASE)
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_TEXT_BLOCKS = {"p", "li", "td", "th", "blockquote", "pre", "dt", "dd", *_HEADINGS}
_PAGE_WRAPPERS = {"html", "body", "main", "article"}
_CONTAINERS = {"div", "section", "ul", "ol", "dl", "table", "tr", *_PAGE_WRAPPERS}
_BLOCK_LEVEL = _TEXT_BLOCKS | _CONTAINERS
# Elements that may hold other blocks, and the tags that end them when the
# author left the end tag out (HTML allows that for li, td, th, dt and dd).
_ENDED_BY: dict[str, frozenset[str]] = {
    "li": frozenset({"li", "ul", "ol", *_HEADINGS}),
    "td": frozenset({"td", "th", "tr", "table"}),
    "th": frozenset({"td", "th", "tr", "table"}),
    "dt": frozenset({"dt", "dd"}),
    "dd": frozenset({"dt", "dd"}),
    "blockquote": frozenset(),
}


class _ArticleParser(HTMLParser):
    def __init__(self, builder: DocumentBuilder) -> None:
        super().__init__(convert_charrefs=True)
        self._builder = builder
        self._stack: list[tuple[str, bool]] = []  # (tag, starts a skipped subtree)
        self._skip = 0
        self._capture: str | None = None  # tag whose text is being collected, or "note"
        self._buffer: list[str] = []
        self._note_depth = 0
        self._loose: list[str] = []  # text outside any block element
        self._list: tuple[bool, list[str]] | None = None  # (ordered, items); nested lists flatten
        self._list_depth = 0
        self._rows: list[tuple[list[str], bool]] | None = None
        self._row: list[str] = []
        self._row_is_header = False

    # -- helpers ------------------------------------------------------------ #

    def _flush_loose(self) -> None:
        if self._loose:
            self._builder.paragraph("".join(self._loose))
            self._loose = []

    def _pop_to(self, tag: str) -> bool:
        """Close ``tag`` and anything left open inside it. True if a skipped subtree ended."""
        ended_skip = False
        while self._stack:
            name, skipped = self._stack.pop()
            if skipped:
                self._skip -= 1
                ended_skip = True
            if name == tag:
                break
        return ended_skip

    def _emit_capture(self) -> None:
        """Hand the text block being collected to the builder."""
        tag, text = self._capture, "".join(self._buffer)
        self._capture, self._buffer = None, []
        if tag is None:
            return
        if tag == "note":
            self._builder.note(text)
        elif tag in _HEADINGS:
            self._builder.heading(_HEADINGS[tag], text)
        elif tag == "li" and self._list is not None:
            self._list[1].append(text)
        elif tag in ("td", "th"):
            self._row.append(text)
        elif tag == "pre":
            self._builder.code(text.splitlines())
        else:
            self._builder.paragraph(text)

    def _end_row(self) -> None:
        if self._capture in ("td", "th"):
            self._emit_capture()
        if self._row and self._rows is not None:
            self._rows.append((self._row, self._row_is_header))
        self._row, self._row_is_header = [], False

    def _end_table(self) -> None:
        self._end_row()
        rows, self._rows = self._rows, None
        if rows:
            has_header = rows[0][1]
            header = rows[0][0] if has_header else []
            self._builder.table(header, [cells for cells, _ in rows[1 if has_header else 0 :]])

    def _end_list(self) -> None:
        if self._capture == "li":
            self._emit_capture()
        found, self._list, self._list_depth = self._list, None, 0
        if found is not None:
            self._builder.list_items(found[1], ordered=found[0])

    # -- parser events ------------------------------------------------------ #

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            if tag == "br":
                self.handle_data(" ")
            return
        found = dict(attrs)
        marker = f"{found.get('id') or ''} {found.get('class') or ''}"

        # A new block ends an open one whose end tag was left out.
        capture = self._capture
        if (
            not self._skip
            and capture is not None
            and capture != "note"
            and tag in _ENDED_BY.get(capture, _BLOCK_LEVEL)
        ):
            self._pop_to(capture)
            self._emit_capture()

        # Page-level wrappers are never skipped by class name: a body tagged
        # "has-sidebar" still holds the article.
        skipped = tag in _SKIP_TAGS or (
            tag not in _PAGE_WRAPPERS and bool(_SKIP_MARKER.search(marker))
        )
        self._stack.append((tag, skipped))
        if skipped:
            self._skip += 1
        if self._skip:
            return
        if self._capture is not None:
            # Inside a note, list item or table cell: nested blocks only separate words.
            if tag in _BLOCK_LEVEL:
                self._buffer.append(" ")
            return

        if tag in _TEXT_BLOCKS:
            self._flush_loose()
            self._capture, self._buffer = tag, []
            if tag == "th":
                self._row_is_header = True
        elif tag in ("ul", "ol"):
            self._flush_loose()
            if self._list is None:
                self._list = (tag == "ol", [])
            self._list_depth += 1
        elif tag == "table":
            self._flush_loose()
            self._rows = []
        elif tag == "tr":
            self._end_row()
        elif tag == "div" and _NOTE_MARKER.search(marker):
            self._flush_loose()
            self._capture, self._buffer, self._note_depth = "note", [], len(self._stack)
        elif tag in _CONTAINERS:
            self._flush_loose()

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID or not any(name == tag for name, _ in self._stack):
            return  # void element, or an end tag with nothing open to close
        depth_before = len(self._stack)
        ended_skip = self._pop_to(tag)
        if self._skip or ended_skip:
            return

        if self._capture == "note":
            if depth_before <= self._note_depth:
                self._emit_capture()
            return
        if tag == self._capture:
            self._emit_capture()
        elif tag in ("ul", "ol"):
            self._list_depth -= 1
            if self._list_depth <= 0:
                self._end_list()
            elif self._capture == "li":
                self._emit_capture()
        elif tag == "tr":
            self._end_row()
        elif tag == "table":
            self._end_table()
        elif tag in _CONTAINERS:
            if self._capture is not None:
                self._emit_capture()
            self._flush_loose()

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        if self._capture is not None:
            self._buffer.append(data)
        elif data.strip() or self._loose:  # keep spacing once loose text has started
            self._loose.append(data)

    def close(self) -> None:
        super().close()
        if self._capture is not None:
            self._emit_capture()
        self._end_list()
        if self._rows is not None:
            self._end_table()
        self._flush_loose()


def _parse_html(text: str, builder: DocumentBuilder) -> None:
    parser = _ArticleParser(builder)
    parser.feed(text)
    parser.close()


# --------------------------------------------------------------------------- #
# Plain text
# --------------------------------------------------------------------------- #

_UNDERLINE = re.compile(r"^(=+|-+)$")
_TABLE_RULE = re.compile(r"^-+(?:\s{2,}-+)+$")
_NUMBERED_HEADING = re.compile(r"^(\d+)\. (\S.*)$")
_TXT_ITEM = re.compile(r"^\s+(?:([*-])|(\d+)[.)])\s+(.*)$")


def _is_underline_of(rule: str, line: str) -> bool:
    """True when ``rule`` underlines ``line`` rather than being a full-width separator.

    An underline is as long as its heading. Exporters that cap line width cut the
    underline of a long heading short, so a rule of 40 or more characters under a
    longer line also counts.
    """
    if not _UNDERLINE.match(rule) or len(rule) < 3:
        return False
    heading = len(line.strip())
    return len(rule) == heading or heading > len(rule) >= 40


def _parse_plain(text: str, builder: DocumentBuilder, boilerplate: BoilerplateFilter) -> None:
    groups: list[list[str]] = [[]]
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.strip():
            groups[-1].append(line)
        elif groups[-1]:
            groups.append([])

    expected_number = 1
    for group in groups:
        if not group:
            continue

        # "Heading" over "=====" or "-----" of the same length.
        if len(group) >= 2 and _is_underline_of(group[1], group[0]):
            level = 1 if group[1].startswith("=") else 2
            builder.heading(level, sentence_case(normalize_text(group[0])))
            group = group[2:]
            if not group:
                continue

        # "3. Heading" alone in its block, numbered in sequence.
        match = _NUMBERED_HEADING.match(group[0]) if len(group) == 1 else None
        if match and int(match.group(1)) == expected_number:
            builder.heading(2, match.group(2))
            expected_number += 1
            continue

        if len(group) >= 2 and _TABLE_RULE.match(group[1]):
            starts = [m.start() for m in re.finditer(r"-+", group[1])]
            bounds = [*starts[1:], None]

            def cells(
                line: str, starts: list[int] = starts, bounds: list[int | None] = bounds
            ) -> list[str]:
                return [line[a:b].strip() for a, b in zip(starts, bounds, strict=True)]

            builder.table(cells(group[0]), [cells(line) for line in group[2:]])
            continue

        if _TXT_ITEM.match(group[0]):
            items: list[str] = []
            ordered = False
            for line in group:
                if match := _TXT_ITEM.match(line):
                    ordered = match.group(2) is not None
                    items.append(match.group(3))
                elif items:
                    items[-1] += " " + line.strip()
            builder.list_items(items, ordered=ordered)
            continue

        # Separator lines and export headers/footers are dropped line by line,
        # because they share a block with each other, not with real sentences.
        kept = [
            line.strip()
            for line in group
            if not _UNDERLINE.match(line.strip()) and not boilerplate.matches(normalize_text(line))
        ]
        if not kept:
            continue
        paragraph = " ".join(kept)
        if re.match(r"(?i)note:", paragraph):
            builder.note(paragraph)
        else:
            builder.paragraph(paragraph)
