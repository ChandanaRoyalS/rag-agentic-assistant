"""Find the chunks closest to a question."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rag_assistant.embeddings.base import Embedder
from rag_assistant.vectorstores.base import VectorStore, normalize_filters


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int  # 1 for the closest
    chunk_id: str
    score: float  # cosine similarity
    title: str
    section: str  # first heading in the chunk, or ""
    source: str  # path of the document the chunk came from
    text: str
    metadata: dict[str, Any]


class Retriever:
    """Embeds a question and searches the vector store.

    ``top_k`` and ``filters`` given at construction are the defaults (they come
    from settings); each call can override either one.
    """

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        *,
        top_k: int,
        filters: Mapping[str, str | Sequence[str]] | None = None,
    ) -> None:
        self._embedder = embedder
        self._store = store
        self._top_k = top_k
        self._filters = dict(filters or {})
        normalize_filters(self._filters)  # fail now, not on the first question

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        filters: Mapping[str, str | Sequence[str]] | None = None,
    ) -> list[RetrievedChunk]:
        """The closest chunks, best first.

        ``filters=None`` means the defaults; pass a mapping (``{}`` for none) to
        replace them for this call.
        """
        if not query.strip():
            raise ValueError("The question is empty.")
        wanted = self._filters if filters is None else filters
        matches = self._store.query(
            self._embedder.embed_query(query), top_k if top_k is not None else self._top_k, wanted
        )
        return [
            RetrievedChunk(
                rank=rank,
                chunk_id=match.id,
                score=match.score,
                title=str(match.metadata.get("title", "")),
                section=str(match.metadata.get("section", "")),
                source=str(match.metadata.get("source", "")),
                text=str(match.metadata.get("text", "")),
                metadata=match.metadata,
            )
            for rank, match in enumerate(matches, 1)
        ]
