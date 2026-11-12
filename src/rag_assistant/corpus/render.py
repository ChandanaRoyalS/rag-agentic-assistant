"""Turn a :class:`Document` into Markdown, HTML or plain text.

Real knowledge bases are messy, so each format has variants that differ the
way exports from different tools do: front matter or none, two heading styles,
page chrome around HTML articles, hard-wrapped text, curly quotes and
non-breaking spaces. The ingestion pipeline has to cope with all of it.
"""

from __future__ import annotations

import html
import re
import textwrap

from rag_assistant.corpus.model import (
    Block,
    Bullets,
    Document,
    Paragraph,
    Steps,
    Table,
    number,
)
from rag_assistant.corpus.world import COMPANY, DOMAIN, PRODUCTS

FORMATS: tuple[str, ...] = ("md", "html", "txt")
EXPORT_DATE = "2026-11-01"

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_NUMBER_UNIT = re.compile(
    r"(\d) (days?|hours?|minutes?|seconds?|months?|years?|GB|MB|characters|times|business days)\b"
)
_PRODUCT_NAMES = {p.key: p.name for p in PRODUCTS} | {"account": "Account", "all": "General"}
_TYPE_NAMES = {
    "policy": "Policies",
    "how-to": "How-to guides",
    "faq": "FAQ",
    "troubleshooting": "Troubleshooting",
    "release-note": "Release notes",
    "reference": "Reference",
}
_POPULAR = ("Reset your password", "Contact support", "Billing basics", "Service status")


def choose_format(doc: Document, seed: int) -> str:
    """About half Markdown, three in ten HTML, two in ten plain text."""
    bucket = number(0, 9, seed, doc.doc_id, "format")
    return "md" if bucket < 5 else "html" if bucket < 8 else "txt"


def render(doc: Document, seed: int) -> tuple[str, str]:
    """Return ``(format, text)`` for a document."""
    fmt = choose_format(doc, seed)
    fancy = number(0, 2, seed, doc.doc_id, "typography") == 0
    if fmt == "md":
        text = _markdown(doc, number(0, 2, seed, doc.doc_id, "variant"))
        return fmt, _typography(text) if fancy else text
    if fmt == "html":
        return fmt, _html(doc, number(0, 1, seed, doc.doc_id, "variant"), fancy)
    return fmt, _plain(doc, number(0, 1, seed, doc.doc_id, "variant"))


#: How many layout variants each format has.
VARIANTS: dict[str, int] = {"md": 3, "html": 2, "txt": 2}


def render_as(doc: Document, fmt: str, variant: int, *, fancy: bool = False) -> str:
    """Render a document in a chosen format and layout variant.

    ``fancy`` adds typographic quotes and no-break spaces (Markdown and HTML only).
    Used to check that every layout of one document is ingested to the same content.
    """
    if not 0 <= variant < VARIANTS.get(fmt, 0):
        raise ValueError(f"no variant {variant} for format {fmt!r}")
    if fmt == "md":
        text = _markdown(doc, variant)
        return _typography(text) if fancy else text
    if fmt == "html":
        return _html(doc, variant, fancy)
    return _plain(doc, variant)


def _typography(text: str) -> str:
    """Curly apostrophes and non-breaking spaces, as a word processor would add."""
    return _NUMBER_UNIT.sub("\\1\u00a0\\2", text.replace("'", "\u2019"))


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #


def _md_block(block: Block, bullet: str, step_suffix: str) -> str:
    if isinstance(block, Paragraph):
        return block.text
    if isinstance(block, Bullets):
        return "\n".join(f"{bullet} {item}" for item in block.items)
    if isinstance(block, Steps):
        return "\n".join(f"{i}{step_suffix} {item}" for i, item in enumerate(block.items, 1))
    if isinstance(block, Table):
        lines = [
            "| " + " | ".join(block.headers) + " |",
            "|" + "|".join(" --- " for _ in block.headers) + "|",
        ]
        lines += ["| " + " | ".join(row) + " |" for row in block.rows]
        return "\n".join(lines)
    return f"> **Note:** {block.text}"


def _markdown(doc: Document, variant: int) -> str:
    parts: list[str] = []
    setext = variant == 1
    bullet = "*" if variant == 1 else "-"
    step_suffix = ")" if variant == 1 else "."

    if variant == 0:
        title = doc.title.replace('"', "'")
        parts.append(
            "---\n"
            f'title: "{title}"\n'
            f"category: {_TYPE_NAMES[doc.doc_type]}\n"
            f"last_updated: {doc.updated}\n"
            "---"
        )
    if variant == 1:
        parts.append(
            f"[Help Center](https://help.{DOMAIN}) > {_PRODUCT_NAMES[doc.product]} > "
            f"{_TYPE_NAMES[doc.doc_type]}"
        )

    parts.append(f"{doc.title}\n{'=' * len(doc.title)}" if setext else f"# {doc.title}")
    if variant == 2:
        parts.append(f"*Last updated: {doc.updated}*  ")
    parts.append(doc.summary)

    for sec in doc.sections:
        parts.append(f"{sec.heading}\n{'-' * len(sec.heading)}" if setext else f"## {sec.heading}")
        parts.extend(_md_block(block, bullet, step_suffix) for block in sec.blocks)

    if variant == 0:
        parts.append(
            "---\n\nWas this article helpful? "
            f"[Yes](https://help.{DOMAIN}/feedback?v=yes) | "
            f"[No](https://help.{DOMAIN}/feedback?v=no)"
        )
    elif variant == 1:
        parts.append(f"_Last updated on {doc.updated}_")
    else:
        parts.append(f"© 2026 {COMPANY}, Inc. All rights reserved.")

    separator = "\n\n\n" if variant == 2 else "\n\n"
    return separator.join(parts) + "\n"


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #


def _inline_html(text: str, fancy: bool) -> str:
    escaped = html.escape(_typography(text) if fancy else text, quote=False)
    escaped = _BOLD.sub(r"<strong>\1</strong>", escaped)
    if fancy:
        escaped = escaped.replace("\u00a0", "&nbsp;").replace("€", "&euro;").replace("£", "&pound;")
    return escaped


def _html_block(block: Block, fancy: bool) -> str:
    def inline(text: str) -> str:
        return _inline_html(text, fancy)

    if isinstance(block, Paragraph):
        return f"<p>{inline(block.text)}</p>"
    if isinstance(block, Bullets):
        return "<ul>\n" + "\n".join(f"  <li>{inline(i)}</li>" for i in block.items) + "\n</ul>"
    if isinstance(block, Steps):
        return "<ol>\n" + "\n".join(f"  <li>{inline(i)}</li>" for i in block.items) + "\n</ol>"
    if isinstance(block, Table):
        head = "".join(f"<th>{inline(h)}</th>" for h in block.headers)
        rows = "\n".join(
            "  <tr>" + "".join(f"<td>{inline(c)}</td>" for c in row) + "</tr>" for row in block.rows
        )
        return f"<table>\n  <thead><tr>{head}</tr></thead>\n  <tbody>\n{rows}\n  </tbody>\n</table>"
    return f'<div class="callout callout-note"><strong>Note:</strong> {inline(block.text)}</div>'


def _html(doc: Document, variant: int, fancy: bool) -> str:
    def inline(text: str) -> str:
        return _inline_html(text, fancy)

    body: list[str] = [f"<h1>{inline(doc.title)}</h1>"]
    body.append(f'<p class="meta">Last updated: {doc.updated}</p>')
    body.append(f"<p>{inline(doc.summary)}</p>")
    for i, sec in enumerate(doc.sections, 1):
        attrs = f' id="section-{i}" class="article-heading"' if variant == 1 else ""
        body.append(f"<h2{attrs}>{inline(sec.heading)}</h2>")
        body.extend(_html_block(block, fancy) for block in sec.blocks)
    article = "\n".join(body)

    if variant == 0:
        content = f"<main>\n<article>\n{article}\n</article>\n</main>"
    else:
        content = (
            f'<div id="content" class="article-body">\n{article}\n'
            '<div class="feedback">Was this article helpful? '
            "<button>Yes</button> <button>No</button></div>\n</div>"
        )
    popular = "\n".join(
        f'    <li><a href="/popular/{i}">{t}</a></li>' for i, t in enumerate(_POPULAR)
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{inline(doc.title)} | {COMPANY} Help Center</title>\n"
        "<style>body{font-family:sans-serif;margin:0}.nav{background:#f4f4f4;padding:8px}"
        ".callout{border-left:4px solid #888;padding:8px}</style>\n"
        "<script>window.analytics=window.analytics||[];"
        f'analytics.push(["page","{doc.doc_id}"]);</script>\n'
        "</head>\n<body>\n"
        '<div id="cookie-banner">We use cookies to improve this site. '
        '<a href="/cookies">Manage cookies</a></div>\n'
        f'<nav class="nav"><a href="/">Help Center</a> &rsaquo; '
        f'<a href="/{doc.product}">{_PRODUCT_NAMES[doc.product]}</a> &rsaquo; '
        f"{_TYPE_NAMES[doc.doc_type]}</nav>\n"
        f"{content}\n"
        f'<aside class="sidebar">\n  <h4>Popular articles</h4>\n  <ul>\n{popular}\n  </ul>\n</aside>\n'
        f"<footer>\n  <p>&copy; 2026 {COMPANY}, Inc. All rights reserved.</p>\n"
        '  <p><a href="/privacy">Privacy</a> | <a href="/terms">Terms</a> | '
        '<a href="/status">Status</a></p>\n</footer>\n'
        "</body>\n</html>\n"
    )


# --------------------------------------------------------------------------- #
# Plain text
# --------------------------------------------------------------------------- #


def _wrap(text: str, width: int, first: str = "", rest: str = "") -> str:
    return textwrap.fill(
        _BOLD.sub(r"\1", text),
        width=width,
        initial_indent=first,
        subsequent_indent=rest,
        break_on_hyphens=False,
        break_long_words=False,
    )


def _plain_block(block: Block, width: int) -> str:
    if isinstance(block, Paragraph):
        return _wrap(block.text, width)
    if isinstance(block, Bullets):
        return "\n".join(_wrap(item, width, "  * ", "    ") for item in block.items)
    if isinstance(block, Steps):
        return "\n".join(
            _wrap(item, width, f"  {i}. ", "     ") for i, item in enumerate(block.items, 1)
        )
    if isinstance(block, Table):
        cells = [block.headers, *block.rows]
        widths = [max(len(row[c]) for row in cells) for c in range(len(block.headers))]

        def line(row: tuple[str, ...]) -> str:
            return "  ".join(cell.ljust(widths[c]) for c, cell in enumerate(row)).rstrip()

        rule = "  ".join("-" * w for w in widths)
        return "\n".join([line(block.headers), rule, *(line(row) for row in block.rows)])
    return _wrap(block.text, width, "NOTE: ", "      ")


def _plain(doc: Document, variant: int) -> str:
    width = 76 if variant == 0 else 68
    parts: list[str] = []
    if variant == 0:
        parts.append(
            f"{COMPANY.upper()} HELP CENTER\nDocument: {doc.doc_id}\n"
            f"Last updated: {doc.updated}\n{'=' * width}"
        )
        title = doc.title.upper()
    else:
        parts.append(f"Exported from the {COMPANY} knowledge base on {EXPORT_DATE}")
        title = doc.title
    parts.append(f"{title}\n{'=' * min(len(title), width)}")
    parts.append(_wrap(doc.summary, width))

    for i, sec in enumerate(doc.sections, 1):
        if variant == 0:
            heading = sec.heading.upper()
            parts.append(f"{heading}\n{'-' * min(len(heading), width)}")
        else:
            parts.append(f"{i}. {sec.heading}")
        parts.extend(_plain_block(block, width) for block in sec.blocks)

    if variant == 0:
        parts.append(f"{'-' * width}\n{COMPANY}, Inc. | help.{DOMAIN} | Page 1 of 1")
    else:
        parts.append("[End of document]")
    return "\n\n".join(parts) + "\n"
