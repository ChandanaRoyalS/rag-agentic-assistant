"""Cleaning rules and the Markdown, HTML and plain-text loaders."""

from __future__ import annotations

import pytest

from rag_assistant.corpus.generate import all_documents
from rag_assistant.corpus.render import VARIANTS, render_as
from rag_assistant.ingestion.cleaning import (
    BoilerplateFilter,
    normalize_text,
    sentence_case,
    strip_inline_markdown,
)
from rag_assistant.ingestion.loaders import parse
from rag_assistant.ingestion.models import ParsedDocument

# Odd characters are built from code points so none hides in this file.
NBSP = chr(0x00A0)
THIN_SPACE = chr(0x2009)
ZERO_WIDTH_SPACE = chr(0x200B)
SOFT_HYPHEN = chr(0x00AD)
BOM = chr(0xFEFF)
LEFT_QUOTE, RIGHT_QUOTE = chr(0x201C), chr(0x201D)
APOSTROPHE = chr(0x2019)
COMBINING_ACUTE = chr(0x0301)
COPYRIGHT = chr(0x00A9)


def load(text: str, fmt: str, *extra_patterns: str) -> ParsedDocument:
    return parse(
        text, fmt, fallback_title="fallback", boilerplate=BoilerplateFilter(extra_patterns)
    )


def outline(parsed: ParsedDocument) -> list[tuple[str, list[tuple[str, tuple[str, ...]]]]]:
    return [(s.name, [(b.kind, b.lines) for b in s.blocks]) for s in parsed.sections]


def all_text(parsed: ParsedDocument) -> str:
    lines = [parsed.title]
    for section in parsed.sections:
        lines.append(section.name)
        lines.extend(line for block in section.blocks for line in block.lines)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #


def test_normalize_replaces_odd_spaces_and_collapses_whitespace() -> None:
    raw = f"  within{NBSP}14{THIN_SPACE}days \t\n of   purchase  "

    assert normalize_text(raw) == "within 14 days of purchase"


def test_normalize_removes_invisible_characters() -> None:
    raw = f"{BOM}pass{ZERO_WIDTH_SPACE}word re{SOFT_HYPHEN}set"

    assert normalize_text(raw) == "password reset"


def test_normalize_straightens_typographic_quotes() -> None:
    raw = f"Select {LEFT_QUOTE}Save{RIGHT_QUOTE}; it{APOSTROPHE}s instant"

    assert normalize_text(raw) == 'Select "Save"; it\'s instant'


def test_normalize_composes_accented_characters() -> None:
    decomposed = f"cafe{COMBINING_ACUTE}"

    assert normalize_text(decomposed) == "caf" + chr(0x00E9)
    assert len(normalize_text(decomposed)) == 4


@pytest.mark.parametrize(
    "line",
    [
        "Was this article helpful? Yes / No",
        f"{COPYRIGHT} 2026 Example Co. All rights reserved.",
        "Copyright 2026 Example Co. All rights reserved.",
        "Last updated: 2026-01-01",
        "Document: kb-1042",
        "EXAMPLE HELP CENTER",
        "Exported from the Example knowledge base on 2026-01-01",
        "[End of document]",
        "Example Co, Inc. | help.example | Page 1 of 1",
        "We use cookies to improve your experience.",
    ],
)
def test_page_furniture_is_recognized(line: str) -> None:
    assert BoilerplateFilter().matches(line)


@pytest.mark.parametrize(
    "line",
    [
        "Refunds are issued within 14 days of purchase.",
        "The last update to your plan takes effect immediately.",
        "Copyright questions go to the legal team.",
        "Documents are kept for seven years.",
        "Cookies keep you signed in for 30 days.",
        "Export the report, then open the help center.",
    ],
)
def test_ordinary_sentences_are_kept(line: str) -> None:
    assert not BoilerplateFilter().matches(line)


def test_extra_boilerplate_patterns_and_the_removed_count() -> None:
    boilerplate = BoilerplateFilter([r"^Internal use only$"])

    assert boilerplate.matches("Internal use only")
    assert not boilerplate.matches("For internal use only, see the wiki.")
    assert boilerplate.matches("Last updated: 2026-01-01")
    assert boilerplate.removed == 2


def test_inline_markdown_is_removed_but_the_words_stay() -> None:
    raw = 'See [the **billing** page](https://x.example/b "tip"), use `Save`, *then* wait.'

    assert strip_inline_markdown(raw) == "See the billing page, use Save, then wait."


def test_inline_markdown_leaves_underscores_and_arithmetic_alone() -> None:
    raw = "Set retry_count_max to 2 * 3 * 4."

    assert strip_inline_markdown(raw) == raw


def test_sentence_case_softens_shouting_headings_only() -> None:
    assert sentence_case("REFUND POLICY") == "Refund policy"
    assert sentence_case("Refund Policy") == "Refund Policy"
    assert sentence_case("FAQ") == "FAQ"


# --------------------------------------------------------------------------- #
# Loaders, one hand-written article per format
# --------------------------------------------------------------------------- #

MARKDOWN = f"""---
title: Refunds
tags: [billing]
---

[Home](https://x.example) > [Billing](https://x.example/b) > Refunds

# Refund **policy**

Refunds are issued within{NBSP}`14 days` of [purchase](https://x.example/p).
This line continues the paragraph.

## Eligibility

- Annual plans
- Monthly plans, if *unused*

### Exceptions

1. Gift cards
2. Custom contracts

> **Note:** Taxes are not refunded.

| Plan | Window |
|:-----|-------:|
| Team | 14 days |
| Pro  | 30 days |

***

Contact
-------

Email us and it{APOSTROPHE}s handled within a day.

Was this article helpful? Yes / No

{COPYRIGHT} 2026 Example Co. All rights reserved.
"""

HTML = """<!DOCTYPE html>
<html><head><title>Refunds | Help</title><style>p{color:red}</style>
<script>var tracking = "do not keep";</script></head>
<body class="has-sidebar">
<nav><a href="/">Home</a> <a href="/billing">Billing</a></nav>
<div class="cookie-banner">We use cookies to improve your experience.</div>
<main>
<h1>Refund&nbsp;policy</h1>
<p>Refunds are issued within <code>14&nbsp;days</code> of
   <a href="/p">purchase</a>.
   This line continues the paragraph.</p>
<h2>Eligibility</h2>
<ul><li>Annual plans</li><li>Monthly plans, if <em>unused</em></li></ul>
<h3>Exceptions</h3>
<ol><li>Gift cards</li><li>Custom contracts</li></ol>
<div class="note"><p><strong>Note:</strong> Taxes are not refunded.</p></div>
<table><thead><tr><th>Plan</th><th>Window</th></tr></thead>
<tbody><tr><td>Team</td><td>14 days</td></tr><tr><td>Pro</td><td>30 days</td></tr></tbody></table>
<h2>Contact</h2>
<p>Email us and it&rsquo;s handled within a day.</p>
</main>
<aside><h3>Popular articles</h3><ul><li>Reset your password</li></ul></aside>
<script>window.dataLayer = [{"page": "refunds"}];</script>
<style>.late { display: none }</style>
<noscript>Enable scripting for chat.</noscript>
<div id="feedback">Was this article helpful?</div>
<footer><p>&copy; 2026 Example Co. All rights reserved.</p></footer>
<!-- a comment to drop -->
</body></html>
"""

PLAIN = """EXAMPLE HELP CENTER
Document: kb-1
Last updated: 2026-01-01
============================================================

REFUND POLICY
=============

Refunds are issued within 14 days of
purchase. This line continues the paragraph.

ELIGIBILITY
-----------

  * Annual plans
  * Monthly plans, if
    unused

EXCEPTIONS
----------

  1. Gift cards
  2. Custom contracts

NOTE: Taxes are not
      refunded.

Plan  Window
----  -------
Team  14 days
Pro   30 days

CONTACT
-------

Email us and it's handled within a day.

------------------------------------------------------------
Example Co, Inc. | help.example | Page 1 of 1
"""

EXPECTED_BODY = [
    (
        "",
        [
            (
                "paragraph",
                (
                    "Refunds are issued within 14 days of purchase. "
                    "This line continues the paragraph.",
                ),
            )
        ],
    ),
    ("Eligibility", [("list", ("- Annual plans", "- Monthly plans, if unused"))]),
    (
        "Eligibility > Exceptions",
        [
            ("list", ("1. Gift cards", "2. Custom contracts")),
            ("note", ("Note: Taxes are not refunded.",)),
            ("table", ("Plan: Team | Window: 14 days", "Plan: Pro | Window: 30 days")),
        ],
    ),
    ("Contact", [("paragraph", ("Email us and it's handled within a day.",))]),
]
NOISE = (
    "tracking",
    "color:red",
    "dataLayer",
    "display",
    "scripting",
    "cookies",
    "Home",
    "tags:",
    "billing]",
    "helpful",
    "rights reserved",
    "Popular",
    "Reset your password",
    "comment",
    "Last updated",
    "kb-1",
    "HELP CENTER",
    "Page 1",
    "x.example",
    "**",
    "`",
    "<",
    "&",
    "|:-",
    "---",
    "===",
    NBSP,
    APOSTROPHE,
)


@pytest.mark.parametrize("fmt, text", [("md", MARKDOWN), ("html", HTML)])
def test_markdown_and_html_keep_structure_and_drop_noise(fmt: str, text: str) -> None:
    parsed = load(text, fmt)

    assert parsed.title == "Refund policy"
    assert outline(parsed) == EXPECTED_BODY
    for noise in NOISE:
        assert noise not in all_text(parsed), noise


def test_plain_text_keeps_structure_and_drops_noise() -> None:
    parsed = load(PLAIN, "txt")

    # Plain text has no heading levels, so "Exceptions" is a sibling, not a child.
    expected = [(name.split(" > ")[-1], blocks) for name, blocks in EXPECTED_BODY]
    assert parsed.title == "Refund policy"
    assert outline(parsed) == expected
    for noise in NOISE:
        assert noise not in all_text(parsed), noise


def test_heading_path_follows_nesting_and_resets_on_a_shallower_heading() -> None:
    parsed = load(
        "# T\n\n## A\n\na\n\n### B\n\nb\n\n#### C\n\nc\n\n### D\n\nd\n\n## E\n\ne\n", "md"
    )

    assert [s.name for s in parsed.sections] == ["A", "A > B", "A > B > C", "A > D", "E"]


def test_a_heading_with_nothing_under_it_makes_no_section() -> None:
    parsed = load("# T\n\n## Empty\n\n## Full\n\ntext\n", "md")

    assert [s.name for s in parsed.sections] == ["Full"]


def test_markdown_fenced_code_is_kept_line_by_line_and_not_read_as_structure() -> None:
    text = (
        "# T\n\nRun:\n\n```bash\n# install first\n- pip install x\n\n    x --serve\n```\n\nDone.\n"
    )

    assert outline(load(text, "md")) == [
        (
            "",
            [
                ("paragraph", ("Run:",)),
                ("code", ("# install first", "- pip install x", "x --serve")),
                ("paragraph", ("Done.",)),
            ],
        )
    ]


def test_markdown_unclosed_code_fence_runs_to_the_end_of_the_file() -> None:
    assert outline(load("# T\n\n~~~\n# still code\n", "md")) == [
        ("", [("code", ("# still code",))])
    ]


def test_html_preformatted_text_keeps_its_lines() -> None:
    parsed = load("<h1>T</h1><pre>curl -X POST /v1/tickets\n  -d status=open</pre>", "html")

    assert outline(parsed) == [("", [("code", ("curl -X POST /v1/tickets", "-d status=open"))])]


def test_markdown_nested_lists_are_flattened_and_wrapped_items_rejoined() -> None:
    text = "# T\n\n- Parent\n  - Child\n- Next\n\n1. First item that\n   wraps\n2. Second\n"

    assert outline(load(text, "md")) == [
        (
            "",
            [
                ("list", ("- Parent", "- Child", "- Next")),
                ("list", ("1. First item that wraps", "2. Second")),
            ],
        )
    ]


def test_markdown_with_windows_line_endings() -> None:
    assert outline(load("# T\r\n\r\n## A\r\n\r\ntext\r\n", "md")) == [
        ("A", [("paragraph", ("text",))])
    ]


def test_title_falls_back_when_the_file_has_no_top_heading() -> None:
    assert load("Just a sentence.\n", "md").title == "fallback"
    assert load("<p>Just a sentence.</p>", "html").title == "fallback"
    assert load("Just a sentence.\n", "txt").title == "fallback"


def test_html_line_breaks_and_loose_text_become_spaced_paragraphs() -> None:
    parsed = load("<h1>T</h1><div>First line.<br>Second <b>bold</b> line.</div>", "html")

    assert outline(parsed) == [("", [("paragraph", ("First line. Second bold line.",))])]


def test_html_body_is_kept_even_when_its_class_looks_like_page_furniture() -> None:
    parsed = load('<body class="nav-open cookie-consent"><h1>T</h1><p>Kept.</p></body>', "html")

    assert outline(parsed) == [("", [("paragraph", ("Kept.",))])]


@pytest.mark.parametrize(
    "html, expected",
    [
        pytest.param(
            "<h2>A</h2><p>one<p>two<ul><li>x<li>y</ul><h2>B</h2><p>three",
            [
                ("A", [("paragraph", ("one",)), ("paragraph", ("two",)), ("list", ("- x", "- y"))]),
                ("B", [("paragraph", ("three",))]),
            ],
            id="end tags left out",
        ),
        pytest.param(
            "<table><tr><th>Plan<th>Window<tr><td>Team<td>14 days<tr><td>Pro<td>30 days</table>",
            [("", [("table", ("Plan: Team | Window: 14 days", "Plan: Pro | Window: 30 days"))])],
            id="table without end tags",
        ),
        pytest.param(
            "<ul><li>Parent<ul><li>Child a</li><li>Child b</li></ul></li><li>Next</li></ul>",
            [("", [("list", ("- Parent", "- Child a", "- Child b", "- Next"))])],
            id="nested list is flattened in reading order",
        ),
        pytest.param(
            "<ol><li><p>First</p><p>more</p></li><li><p>Second</p></li></ol>",
            [("", [("list", ("1. First more", "2. Second"))])],
            id="paragraphs inside list items",
        ),
        pytest.param(
            '<div class="callout"><p>One.</p><p>Two.</p></div><p>after</p>',
            [("", [("note", ("Note: One. Two.",)), ("paragraph", ("after",))])],
            id="note holding two paragraphs",
        ),
        pytest.param(
            "</div></p><p>kept</p></section><h2>A</h2><p>also kept</p>",
            [("", [("paragraph", ("kept",))]), ("A", [("paragraph", ("also kept",))])],
            id="stray end tags",
        ),
        pytest.param(
            "<p>one <b>bold<p>two</p>",
            [("", [("paragraph", ("one bold",)), ("paragraph", ("two",))])],
            id="unclosed inline tag",
        ),
        pytest.param(
            "<nav><ul><li>Home<li>Billing</nav><p>kept</p>",
            [("", [("paragraph", ("kept",))])],
            id="unclosed tags inside a skipped block",
        ),
    ],
)
def test_html_that_is_not_tidy(
    html: str, expected: list[tuple[str, list[tuple[str, tuple[str, ...]]]]]
) -> None:
    assert outline(load(f"<h1>T</h1>{html}", "html")) == expected


def test_empty_files_parse_to_nothing() -> None:
    for fmt in ("md", "html", "txt"):
        parsed = load("", fmt)
        assert parsed.title == "fallback"
        assert parsed.sections == ()


def test_plain_text_numbered_headings_must_run_in_sequence() -> None:
    text = (
        "Title\n=====\n\nIntro.\n\n1. Setup\n\nDo this.\n\n2. Use\n\nThen this.\n\n"
        "7. A lone numbered line stays a paragraph\n"
    )
    parsed = load(text, "txt")

    assert [s.name for s in parsed.sections] == ["", "Setup", "Use"]
    assert parsed.sections[-1].blocks[-1].lines == ("7. A lone numbered line stays a paragraph",)


def test_plain_text_long_heading_with_a_cut_underline_is_still_a_heading() -> None:
    title = "A very long title that an exporter wrapped at a fixed width of forty characters"
    parsed = load(f"{title}\n{'=' * 40}\n\nBody.\n", "txt")

    assert parsed.title == title
    assert outline(parsed) == [("", [("paragraph", ("Body.",))])]


def test_configured_patterns_remove_extra_boilerplate() -> None:
    text = "# T\n\nInternal use only\n\nReal content.\n"

    assert "Internal use only" in all_text(load(text, "md"))
    assert "Internal use only" not in all_text(load(text, "md", r"^Internal use only$"))


def test_unknown_format_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported format"):
        load("x", "pdf")


# --------------------------------------------------------------------------- #
# The same document in every layout
# --------------------------------------------------------------------------- #


def _shape(parsed: ParsedDocument) -> tuple[object, ...]:
    # Headings are compared without case: one plain-text layout prints them in capitals.
    return (
        parsed.title.lower(),
        tuple(
            (s.name.lower(), tuple((b.kind, b.lines) for b in s.blocks)) for s in parsed.sections
        ),
    )


def test_every_layout_of_every_corpus_document_parses_to_the_same_content() -> None:
    """Seven layouts across three formats, each with and without fancy typography."""
    layouts = [
        (fmt, variant, fancy)
        for fmt, count in VARIANTS.items()
        for variant in range(count)
        for fancy in (False, True)
    ]
    documents = all_documents()
    assert len(documents) >= 400

    for doc in documents:
        reference = _shape(load(render_as(doc, "md", 0), "md"))
        assert len(reference[1]) >= 2, doc.doc_id  # type: ignore[arg-type]
        for fmt, variant, fancy in layouts:
            parsed = load(render_as(doc, fmt, variant, fancy=fancy), fmt)
            assert _shape(parsed) == reference, (doc.doc_id, fmt, variant, fancy)
