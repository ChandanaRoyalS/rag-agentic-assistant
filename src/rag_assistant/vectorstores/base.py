"""What every vector store provides, and the filter rules both stores share."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

#: Metadata fields a search may filter on. All are single text values, so a filter
#: means the same thing in the local store and in Pinecone.
FILTERABLE_FIELDS: frozenset[str] = frozenset(
    {"doc_id", "doc_type", "product", "region", "status", "version", "source"}
)
METRIC = "cosine"
FINGERPRINT_FIELD = "fingerprint"


class VectorStoreError(RuntimeError):
    """The vector store cannot do what was asked; the message says what to change."""


class FilterError(ValueError):
    """A metadata filter names a field or value that cannot be filtered on."""


@dataclass(frozen=True)
class Record:
    id: str
    vector: Sequence[float]
    metadata: Mapping[str, Any]  # includes the fingerprint


@dataclass(frozen=True)
class Match:
    id: str
    score: float  # cosine similarity; higher is closer
    metadata: dict[str, Any]


@dataclass(frozen=True)
class StoreInfo:
    provider: str
    location: str  # file path, or index and namespace
    dimension: int
    metric: str
    count: int
    exists: bool


def normalize_filters(filters: Mapping[str, str | Sequence[str]] | None) -> dict[str, list[str]]:
    """Validate filters and give every field its list of accepted values.

    A text value means "equals"; a list means "equals any of". Fields combine
    with AND. A record that lacks the field never matches.
    """
    normalized: dict[str, list[str]] = {}
    for field, wanted in (filters or {}).items():
        if field not in FILTERABLE_FIELDS:
            allowed = ", ".join(sorted(FILTERABLE_FIELDS))
            raise FilterError(f"Cannot filter on {field!r}. Filterable fields: {allowed}.")
        values = [wanted] if isinstance(wanted, str) else list(wanted)
        if not values or any(not isinstance(v, str) or not v for v in values):
            raise FilterError(f"Filter {field!r} needs a text value or a list of text values.")
        normalized[field] = values
    return normalized


class VectorStore(Protocol):
    """Holds one namespace of records and searches it by cosine similarity."""

    def info(self) -> StoreInfo:
        """Where the records live and how many there are. Reads only."""

    def fingerprints(self) -> dict[str, str]:
        """Every stored record ID with its fingerprint. Reads only."""

    def upsert(self, records: Sequence[Record]) -> None:
        """Add records, replacing any with the same ID. Creates the index if needed."""

    def delete(self, ids: Sequence[str]) -> None:
        """Remove records by ID. Unknown IDs are ignored."""

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filters: Mapping[str, str | Sequence[str]] | None = None,
    ) -> list[Match]:
        """The ``top_k`` closest records that pass the filters, best first."""

    def clear(self) -> None:
        """Remove every record in this namespace."""
