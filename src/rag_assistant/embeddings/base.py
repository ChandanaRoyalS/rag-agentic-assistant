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


MAX_DELAY_SECONDS = 60.0


def backoff_delay(attempt: int, retry_after: float | None, jitter: float) -> float:
    """Seconds to wait before retry number ``attempt`` (0 for the first).

    The server's Retry-After wins when it sent one. Otherwise the wait doubles each
    time (1, 2, 4, ...) and ``jitter``, a number from 0 to 1, picks a point between
    half and all of that step, so that many clients do not retry in lockstep.
    Never more than a minute.
    """
    if retry_after is not None:
        return min(max(retry_after, 0.0), MAX_DELAY_SECONDS)
    step = min(float(2**attempt), MAX_DELAY_SECONDS)
    return step * (0.5 + jitter / 2)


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
