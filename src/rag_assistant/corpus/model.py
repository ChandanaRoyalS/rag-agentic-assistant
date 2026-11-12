"""Format-neutral document model, plus hash-based choice helpers.

Builders describe a document as sections of blocks; renderers turn that into
Markdown, HTML or plain text. Choices never use the ``random`` module: they
hash a key, so output cannot drift between Python versions or call orders.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


def _digest(*key: object) -> int:
    joined = "\x1f".join(str(part) for part in key)
    return int.from_bytes(hashlib.sha256(joined.encode("utf-8")).digest()[:8], "big")


def pick(options: Sequence[T], *key: object) -> T:
    """Choose one option, determined only by ``key``."""
    return options[_digest(*key) % len(options)]


def number(low: int, high: int, *key: object) -> int:
    """An integer in ``[low, high]``, determined only by ``key``."""
    return low + _digest(*key) % (high - low + 1)


@dataclass(frozen=True)
class Paragraph:
    text: str


@dataclass(frozen=True)
class Bullets:
    items: tuple[str, ...]


@dataclass(frozen=True)
class Steps:
    items: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class Note:
    text: str


Block = Paragraph | Bullets | Steps | Table | Note


@dataclass(frozen=True)
class Section:
    heading: str
    blocks: tuple[Block, ...]


@dataclass(frozen=True)
class Fact:
    """A checkable statement a document makes: ground truth for later evaluation sets."""

    section: str
    question: str
    answer: str


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    doc_type: str  # policy | how-to | faq | troubleshooting | release-note | reference
    product: str  # desk | flow | vault | pay | insights | account | all
    region: str  # us | eu | uk | apac | global
    version: str
    effective: str  # ISO date the content took effect
    updated: str  # ISO date of the last edit
    summary: str
    sections: tuple[Section, ...]
    facts: tuple[Fact, ...] = ()
    status: str = "current"  # current | superseded
    superseded_by: str | None = None


def section(heading: str, *blocks: Block) -> Section:
    return Section(heading, tuple(blocks))


def iso_date(year: int, *key: object) -> str:
    """A date in ``year``, determined only by ``key``."""
    return f"{year}-{number(1, 10, 'month', *key):02d}-{number(1, 28, 'day', *key):02d}"
