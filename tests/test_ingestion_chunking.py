"""Chunk boundaries, splitting, overlap, metadata and deterministic IDs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from rag_assistant.ingestion.chunking import (
    chunk_document,
    count_tokens,
    pack_sections,
    split_section,
)
from rag_assistant.ingestion.models import Block, Chunk, ParsedDocument, Section, SourceDocument

SOURCE = SourceDocument(
    doc_id="kb-1",
    path=Path("kb-1.md"),
    source="docs/kb-1.md",
    fmt="md",
    title="Refund policy",
    doc_type="policy",
    product="pay",
    region="eu",
    status="current",
    version="3",
    effective="2026-01-01",
    updated="2026-02-01",
)


def para(*texts: str) -> tuple[Block, ...]:
    return tuple(Block("paragraph", (text,)) for text in texts)


def sentences(first: int, last: int) -> list[str]:
    """Distinct ten-token sentences: 'Step 7 covers topic number 7 in full detail.'"""
    return [f"Step {n} covers topic number {n} in full detail." for n in range(first, last + 1)]


def document(*sections: Section) -> ParsedDocument:
    return ParsedDocument("Refund policy", tuple(sections))


def chunks_of(
    parsed: ParsedDocument, size: int, overlap: int = 0, source: SourceDocument = SOURCE
) -> list[Chunk]:
    return chunk_document(parsed, source, chunk_size=size, chunk_overlap=overlap)


THREE_SECTIONS = document(
    Section((), para("Refunds are issued within 14 days.")),
    Section(("Eligibility",), para("Annual and monthly plans are eligible.")),
    Section(("Eligibility", "Exceptions"), para("Gift cards are not refunded.")),
)

# --------------------------------------------------------------------------- #
# Token estimate
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text, expected",
    [
        ("", 0),
        ("   \n ", 0),
        ("cat", 1),
        ("password", 2),  # 8 letters -> 2
        ("internationalization", 4),  # 20 letters -> 4
        ("14", 1),
        ("12345", 2),  # 5 digits -> 2
        ("Hello, world!", 4),
        ("DSK-4402", 4),  # letters, hyphen, four digits
        ("snake_case", 3),
    ],
)
def test_token_estimate(text: str, expected: int) -> None:
    assert count_tokens(text) == expected


def test_token_estimate_adds_up_across_whitespace() -> None:
    a, b = "Refunds are issued within 14 days.", "Contact support@example.test today!"

    assert count_tokens(f"{a}\n\n{b}") == count_tokens(a) + count_tokens(b)


# --------------------------------------------------------------------------- #
# Section boundaries
# --------------------------------------------------------------------------- #


def test_a_short_document_is_one_chunk_that_names_every_section() -> None:
    [chunk] = chunks_of(THREE_SECTIONS, size=400)

    assert chunk.text == (
        "Refunds are issued within 14 days.\n\n"
        "Eligibility\nAnnual and monthly plans are eligible.\n\n"
        "Eligibility > Exceptions\nGift cards are not refunded."
    )
    assert chunk.sections == ["Eligibility", "Eligibility > Exceptions"]
    assert chunk.section == "Eligibility"
    assert (chunk.section_index, chunk.chunk_index, chunk.part, chunk.parts) == (0, 0, 1, 1)
    assert chunk.token_count == count_tokens(chunk.text)


def test_when_sections_do_not_fit_together_the_break_falls_between_them() -> None:
    chunks = chunks_of(THREE_SECTIONS, size=16)

    assert [c.text for c in chunks] == [
        "Refunds are issued within 14 days.",
        "Eligibility\nAnnual and monthly plans are eligible.",
        "Eligibility > Exceptions\nGift cards are not refunded.",
    ]
    assert [c.sections for c in chunks] == [[], ["Eligibility"], ["Eligibility > Exceptions"]]
    assert [c.section_index for c in chunks] == [0, 1, 2]
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_sections_are_packed_greedily_in_reading_order() -> None:
    parsed = document(*(Section((f"S{n}",), para(text)) for n, text in enumerate(sentences(1, 6))))

    chunks = chunks_of(parsed, size=36)  # each section is 12 tokens with its heading

    assert [c.sections for c in chunks] == [["S0", "S1", "S2"], ["S3", "S4", "S5"]]
    assert [c.token_count for c in chunks] == [36, 36]


def test_a_document_with_no_content_gives_no_chunks() -> None:
    assert chunks_of(document(), size=400) == []
    assert chunks_of(document(Section(("Empty",), ())), size=400) == []


# --------------------------------------------------------------------------- #
# Splitting a section that is too long
# --------------------------------------------------------------------------- #


def test_a_long_section_is_split_between_paragraphs_and_keeps_its_heading() -> None:
    parsed = document(Section(("Steps",), para(*sentences(1, 9))))

    chunks = chunks_of(parsed, size=40)  # heading 1 token, so three 10-token paragraphs fit

    assert [c.text.split("\n\n") for c in chunks] == [
        ["Steps\n" + sentences(1, 1)[0], *sentences(2, 3)],
        ["Steps\n" + sentences(4, 4)[0], *sentences(5, 6)],
        ["Steps\n" + sentences(7, 7)[0], *sentences(8, 9)],
    ]
    assert [(c.part, c.parts) for c in chunks] == [(1, 3), (2, 3), (3, 3)]
    assert all(c.sections == ["Steps"] and c.section_index == 0 for c in chunks)


def test_each_later_part_repeats_the_end_of_the_previous_one_within_the_overlap() -> None:
    parsed = document(Section(("Steps",), para(*sentences(1, 9))))

    chunks = chunks_of(parsed, size=40, overlap=12)  # room to repeat one 10-token paragraph

    bodies = [c.text.removeprefix("Steps\n").split("\n\n") for c in chunks]
    assert bodies == [
        sentences(1, 3),
        sentences(3, 5),
        sentences(5, 7),
        sentences(7, 9),
    ]
    assert all(c.token_count <= 40 for c in chunks)


def test_overlap_smaller_than_a_paragraph_repeats_nothing() -> None:
    parsed = document(Section(("Steps",), para(*sentences(1, 9))))

    chunks = chunks_of(parsed, size=40, overlap=5)

    bodies = [c.text.removeprefix("Steps\n").split("\n\n") for c in chunks]
    assert [s for body in bodies for s in body] == sentences(1, 9)


def test_list_items_and_table_rows_are_not_cut_in_half() -> None:
    items = tuple(f"{n}. Open panel {n} and confirm setting {n}." for n in range(1, 9))
    rows = tuple(f"Plan: Tier {n} | Limit: {n}00 items" for n in range(1, 9))
    parsed = document(Section(("Reference",), (Block("list", items), Block("table", rows))))

    chunks = chunks_of(parsed, size=45)

    assert len(chunks) > 2
    seen = [line for c in chunks for line in c.text.split("\n") if line != "Reference"]
    assert [line for line in seen if line] == [*items, *rows]


def test_a_paragraph_longer_than_a_chunk_is_split_at_sentence_ends() -> None:
    long_paragraph = " ".join(sentences(1, 12))  # 120 tokens in one paragraph
    parsed = document(Section(("Detail",), para(long_paragraph)))

    chunks = chunks_of(parsed, size=45)

    assert len(chunks) == 3
    for chunk in chunks:
        body = chunk.text.removeprefix("Detail\n")
        assert body.endswith("in full detail.")
        assert body.startswith("Step ")
        assert chunk.token_count <= 45
    assert " ".join(c.text.removeprefix("Detail\n") for c in chunks) == long_paragraph


def test_a_sentence_longer_than_a_chunk_is_split_between_words() -> None:
    words = [f"word{n}" for n in range(1, 61)]  # one 120-token sentence without a full stop
    parsed = document(Section((), para(" ".join(words))))

    chunks = chunks_of(parsed, size=25)

    assert all(c.token_count <= 25 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == words


def test_split_section_never_loses_or_reorders_content() -> None:
    section = Section(
        ("Mixed",),
        (
            *para(" ".join(sentences(1, 7)), *sentences(8, 10)),
            Block("list", tuple(f"- item {n} of the list" for n in range(1, 12))),
        ),
    )
    everything = " ".join(line for block in section.blocks for line in block.lines).split()

    for size in (8, 13, 21, 34, 55, 400):
        parts = split_section(section, size, 0)
        assert " ".join(parts).split() == everything, size
        assert all(count_tokens(part) <= size for part in parts), size


@pytest.mark.parametrize("size", [12, 20, 33, 47, 80, 150])
@pytest.mark.parametrize("overlap", [0, 5, 11])
def test_no_chunk_is_larger_than_the_limit(size: int, overlap: int) -> None:
    parsed = document(
        Section((), para(" ".join(sentences(1, 5)))),
        Section(("A",), para(*sentences(6, 20))),
        Section(("A", "B"), (Block("list", tuple(f"- {s}" for s in sentences(21, 30))),)),
        Section(("C",), para("Short.")),
    )

    chunks = chunks_of(parsed, size, overlap)

    assert chunks
    for chunk in chunks:
        assert chunk.token_count == count_tokens(chunk.text)
        assert chunk.token_count <= size
    for n in range(1, 31):  # nothing dropped
        assert any(f"topic number {n} in" in c.text for c in chunks), n


def test_only_a_section_too_long_on_its_own_is_ever_split() -> None:
    parsed = document(
        Section(("Short",), para(*sentences(1, 2))),
        Section(("Long",), para(*sentences(3, 12))),
        Section(("Tail",), para(*sentences(13, 14))),
    )

    pieces = pack_sections(parsed.sections, 50, 0)

    assert [(p.names, p.part, p.parts) for p in pieces] == [
        (("Short",), 1, 1),
        (("Long",), 1, 3),
        (("Long",), 2, 3),
        (("Long",), 3, 3),
        (("Tail",), 1, 1),
    ]


# --------------------------------------------------------------------------- #
# Metadata and IDs
# --------------------------------------------------------------------------- #


def test_every_chunk_carries_the_document_metadata() -> None:
    for chunk in chunks_of(THREE_SECTIONS, size=16):
        record = chunk.to_json()
        assert record["doc_id"] == "kb-1"
        assert record["source"] == "docs/kb-1.md"
        assert record["title"] == "Refund policy"
        assert record["doc_type"] == "policy"
        assert record["product"] == "pay"
        assert record["region"] == "eu"
        assert record["status"] == "current"
        assert record["version"] == "3"
        assert record["effective"] == "2026-01-01"
        assert record["updated"] == "2026-02-01"
        assert set(record) == {
            "chunk_id",
            "doc_id",
            "source",
            "title",
            "doc_type",
            "product",
            "region",
            "status",
            "version",
            "effective",
            "updated",
            "section",
            "sections",
            "section_index",
            "chunk_index",
            "part",
            "parts",
            "token_count",
            "content_hash",
            "text",
        }


def test_the_title_found_in_the_file_is_used_when_no_title_is_supplied() -> None:
    untitled = SourceDocument("kb-2", Path("kb-2.md"), "kb-2.md", "md", title=None)

    [chunk] = chunks_of(THREE_SECTIONS, size=400, source=untitled)

    assert chunk.title == "Refund policy"
    assert (chunk.doc_type, chunk.region, chunk.status) == ("document", "global", "current")


def test_chunk_ids_are_the_document_id_plus_a_content_hash() -> None:
    chunks = chunks_of(THREE_SECTIONS, size=16)

    for chunk in chunks:
        assert re.fullmatch(r"kb-1:[0-9a-f]{12}", chunk.chunk_id)
        assert re.fullmatch(r"[0-9a-f]{64}", chunk.content_hash)
        assert chunk.chunk_id == f"kb-1:{chunk.content_hash[:12]}"
        assert chunk.embedding_text == f"Refund policy\n\n{chunk.text}"
    assert len({c.chunk_id for c in chunks}) == 3


def test_chunking_twice_gives_identical_chunks() -> None:
    assert chunks_of(THREE_SECTIONS, size=16) == chunks_of(THREE_SECTIONS, size=16)


def test_editing_one_section_changes_only_that_chunks_id() -> None:
    edited = document(
        THREE_SECTIONS.sections[0],
        Section(("Eligibility",), para("Only annual plans are eligible.")),
        THREE_SECTIONS.sections[2],
    )

    before = [c.chunk_id for c in chunks_of(THREE_SECTIONS, size=16)]
    after = [c.chunk_id for c in chunks_of(edited, size=16)]

    assert before[0] == after[0]
    assert before[1] != after[1]
    assert before[2] == after[2]


def test_the_same_text_in_two_documents_gets_two_ids() -> None:
    other = SourceDocument("kb-9", Path("kb-9.md"), "docs/kb-9.md", "md", title="Refund policy")

    [first] = chunks_of(THREE_SECTIONS, size=400)
    [second] = chunks_of(THREE_SECTIONS, size=400, source=other)

    assert first.content_hash == second.content_hash
    assert first.chunk_id != second.chunk_id


def test_repeated_text_inside_one_document_still_gets_distinct_ids() -> None:
    parsed = document(
        Section(("Notice",), para("See the status page.")),
        Section(("Other",), para("Something else entirely here.")),
        Section(("Notice",), para("See the status page.")),
    )

    ids = [c.chunk_id for c in chunks_of(parsed, size=8)]

    assert len(ids) == 3
    assert ids[2] == f"{ids[0]}-2"
