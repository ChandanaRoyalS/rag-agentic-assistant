"""Section-aware chunking.

Rules:

* Chunk boundaries fall on section boundaries. Consecutive sections of one
  document are packed into a chunk while they fit in ``chunk_size`` tokens, so
  short articles stay whole and long ones break between sections.
* A section is cut only when it alone exceeds ``chunk_size``. It is then split
  between units (paragraphs, list items, table rows), and each later part
  starts with up to ``chunk_overlap`` tokens repeated from the end of the
  previous part.
* A single unit longer than ``chunk_size`` is split at sentence ends, and a
  sentence longer than that at word boundaries.
* Every chunk carries the headings of the sections it contains, in the text
  and in its metadata, and never mixes two documents.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass

from rag_assistant.ingestion.models import (
    Chunk,
    ParsedDocument,
    Section,
    SourceDocument,
    embedding_text,
)

TOKENIZER = "estimate-v1"
_PIECE = re.compile(r"[^\W\d_]+|\d+|[^\w\s]|_")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def count_tokens(text: str) -> int:
    """Estimate how many model tokens ``text`` uses, without any download.

    Words count one token per six letters (rounded up), digit runs one per three
    digits, and each punctuation mark one. It is an estimate, not any model's
    tokenizer, and it runs low: on the sample corpus Pinecone's
    ``llama-text-embed-v2`` counted 107,694 tokens where this counted 92,903
    (measured 2026-11-11), so a real count is about 1.16 times the estimate.
    """
    total = 0
    for piece in _PIECE.findall(text):
        if piece[0].isdigit():
            total += math.ceil(len(piece) / 3)
        elif piece[0].isalpha():
            total += math.ceil(len(piece) / 6)
        else:
            total += 1
    return total


@dataclass(frozen=True)
class _Unit:
    text: str
    tokens: int
    block: int  # index of the block it came from, to choose the separator when joining


def _split_long(text: str, limit: int) -> list[str]:
    """Break text that exceeds ``limit`` tokens: by sentence first, then by words."""
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        if count_tokens(sentence) <= limit:
            pieces.append(sentence)
            continue
        words: list[str] = []
        for word in sentence.split():
            if words and count_tokens(" ".join([*words, word])) > limit:
                pieces.append(" ".join(words))
                words = []
            words.append(word)
        if words:
            pieces.append(" ".join(words))
    # Re-pack neighbouring sentences so a long paragraph does not become one chunk per sentence.
    packed: list[str] = []
    for piece in pieces:
        if packed and count_tokens(f"{packed[-1]} {piece}") <= limit:
            packed[-1] = f"{packed[-1]} {piece}"
        else:
            packed.append(piece)
    return packed


def _units(section: Section, limit: int) -> list[_Unit]:
    units: list[_Unit] = []
    for index, block in enumerate(section.blocks):
        for line in block.lines:
            tokens = count_tokens(line)
            if tokens <= limit:
                units.append(_Unit(line, tokens, index))
            else:
                units.extend(_Unit(p, count_tokens(p), index) for p in _split_long(line, limit))
    return units


def _join(units: list[_Unit]) -> str:
    parts: list[str] = []
    for i, unit in enumerate(units):
        if i:
            parts.append("\n" if unit.block == units[i - 1].block else "\n\n")
        parts.append(unit.text)
    return "".join(parts)


def split_section(section: Section, chunk_size: int, chunk_overlap: int) -> list[str]:
    """The chunk texts for one section, in order."""
    units = _units(section, chunk_size)
    if not units:
        return []
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    used = 0
    for unit in units:
        if current and used + unit.tokens > chunk_size:
            groups.append(current)
            # Start the next chunk with the tail of this one, within the overlap budget
            # and leaving room for the unit that did not fit.
            tail: list[_Unit] = []
            budget = min(chunk_overlap, chunk_size - unit.tokens)
            for previous in reversed(current):
                if sum(u.tokens for u in tail) + previous.tokens > budget:
                    break
                tail.insert(0, previous)
            current = tail
            used = sum(u.tokens for u in current)
        current.append(unit)
        used += unit.tokens
    groups.append(current)
    return [_join(group) for group in groups]


@dataclass(frozen=True)
class _Piece:
    """Text for one chunk, with the sections it covers."""

    section_indexes: tuple[int, ...]
    names: tuple[str, ...]
    text: str
    tokens: int
    part: int = 1
    parts: int = 1


def _with_heading(name: str, body: str) -> str:
    return f"{name}\n{body}" if name else body


def pack_sections(
    sections: tuple[Section, ...], chunk_size: int, chunk_overlap: int
) -> list[_Piece]:
    """Group whole sections into chunks, splitting only a section that is too long alone."""
    pieces: list[_Piece] = []
    pending: list[tuple[int, str, str, int]] = []  # (index, name, text, tokens)

    def flush() -> None:
        if pending:
            pieces.append(
                _Piece(
                    section_indexes=tuple(i for i, _, _, _ in pending),
                    names=tuple(name for _, name, _, _ in pending),
                    text="\n\n".join(text for _, _, text, _ in pending),
                    tokens=sum(tokens for _, _, _, tokens in pending),
                )
            )
            pending.clear()

    for index, section in enumerate(sections):
        heading_tokens = count_tokens(section.name)
        bodies = split_section(section, max(1, chunk_size - heading_tokens), chunk_overlap)
        if not bodies:
            continue
        if len(bodies) > 1:  # too long for one chunk even on its own
            flush()
            for part, body in enumerate(bodies, 1):
                text = _with_heading(section.name, body)
                pieces.append(
                    _Piece((index,), (section.name,), text, count_tokens(text), part, len(bodies))
                )
            continue
        text = _with_heading(section.name, bodies[0])
        tokens = count_tokens(text)
        if pending and sum(t for _, _, _, t in pending) + tokens > chunk_size:
            flush()
        pending.append((index, section.name, text, tokens))
    flush()
    return pieces


def chunk_document(
    parsed: ParsedDocument,
    source: SourceDocument,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    title = source.title or parsed.title
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for piece in pack_sections(parsed.sections, chunk_size, chunk_overlap):
        embedded = embedding_text(title, piece.text)
        content_hash = hashlib.sha256(embedded.encode("utf-8")).hexdigest()
        # The ID depends on the document and the content only, so a chunk keeps its
        # ID when other parts of the document change.
        base = f"{source.doc_id}:{content_hash[:12]}"
        seen[base] = seen.get(base, 0) + 1
        chunks.append(
            Chunk(
                chunk_id=base if seen[base] == 1 else f"{base}-{seen[base]}",
                doc_id=source.doc_id,
                source=source.source,
                title=title,
                doc_type=source.doc_type,
                product=source.product,
                region=source.region,
                status=source.status,
                version=source.version,
                effective=source.effective,
                updated=source.updated,
                section=next((name for name in piece.names if name), ""),
                sections=[name for name in piece.names if name],
                section_index=piece.section_indexes[0],
                chunk_index=len(chunks),
                part=piece.part,
                parts=piece.parts,
                token_count=piece.tokens,
                content_hash=content_hash,
                text=piece.text,
            )
        )
    return chunks
