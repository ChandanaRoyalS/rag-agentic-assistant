"""What every embedder provides, whichever service is behind it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class EmbeddingError(RuntimeError):
    """Embedding failed in a way that retrying will not fix, or retries ran out."""


@dataclass
class EmbeddingUsage:
    """Running totals for one embedder, so a run can report exactly what it cost."""

    requests: int = 0  # calls made to the embedding backend
    texts: int = 0  # texts embedded
    tokens: int = 0  # tokens the provider reported; stays 0 for the offline embedder
    retries: int = 0  # extra attempts after a rate limit, timeout or server error


class Embedder(Protocol):
    """Turns text into vectors of a fixed length."""

    name: str  # identifies the model; part of each stored record's fingerprint
    dimension: int
    usage: EmbeddingUsage

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in order."""

    def embed_query(self, text: str) -> list[float]:
        """The vector to search with for one question."""

    def request_count(self, texts: Sequence[str]) -> int:
        """How many network requests embedding these texts would take (0 when offline)."""
