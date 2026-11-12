"""Bring a vector store in line with the current chunks, doing only the work needed.

The store is the record of what has been ingested: each stored chunk carries a
fingerprint of its text, its metadata and the embedding model. Comparing those
with the current chunks gives four groups:

* new: not in the store. Embedded and added.
* changed: same ID, different fingerprint (its metadata changed, or the embedding
  model did). Embedded again and replaced.
* unchanged: same ID and fingerprint. Not embedded, not written.
* removed: in the store but no longer among the chunks. Deleted.

A chunk's ID is derived from its text, so an edited chunk shows up as one removed
and one new. Nothing is kept on the side, so a run from another machine, or after
the local files were deleted, reaches the same plan.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from rag_assistant.embeddings.base import Embedder
from rag_assistant.ingestion.chunking import count_tokens
from rag_assistant.ingestion.models import Chunk
from rag_assistant.vectorstores.base import FINGERPRINT_FIELD, Record, VectorStore

WRITE_BATCH = 200  # chunks embedded and written per round, so progress survives an interruption


def chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    """What is stored beside a chunk's vector: every field except its ID.

    Empty text and empty lists are left out, because Pinecone does not store
    them; leaving them out everywhere keeps both stores identical.
    """
    record = chunk.to_json()
    del record["chunk_id"]
    return {key: value for key, value in record.items() if value not in ("", [])}


def fingerprint(chunk: Chunk, embedder: Embedder) -> str:
    """Changes when the chunk's text, its metadata or the embedding model changes."""
    payload = json.dumps(
        [embedder.name, embedder.dimension, chunk_metadata(chunk)],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class SyncPlan:
    new: list[Chunk]
    changed: list[Chunk]
    unchanged: int
    removed: list[str]
    fingerprints: dict[str, str] = field(repr=False, default_factory=dict)

    @property
    def to_embed(self) -> list[Chunk]:
        return [*self.new, *self.changed]

    @property
    def tokens_estimated(self) -> int:
        return sum(count_tokens(chunk.embedding_text) for chunk in self.to_embed)

    @property
    def is_noop(self) -> bool:
        return not (self.new or self.changed or self.removed)


@dataclass(frozen=True)
class SyncResult:
    embedded: int
    written: int
    deleted: int


def planned_requests(plan: SyncPlan, embedder: Embedder) -> int:
    """How many embedding requests carrying out ``plan`` will make.

    Counted per write batch, because that is how :func:`apply_sync` sends the texts.
    """
    texts = [chunk.embedding_text for chunk in plan.to_embed]
    return sum(
        embedder.request_count(texts[start : start + WRITE_BATCH])
        for start in range(0, len(texts), WRITE_BATCH)
    )


def plan_sync(chunks: Sequence[Chunk], stored: Mapping[str, str], embedder: Embedder) -> SyncPlan:
    """Compare the chunks with what the store holds. Reads nothing and changes nothing."""
    current: dict[str, str] = {}
    new: list[Chunk] = []
    changed: list[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_id in current:
            raise ValueError(f"Two chunks share the ID {chunk.chunk_id}.")
        current[chunk.chunk_id] = fingerprint(chunk, embedder)
        if chunk.chunk_id not in stored:
            new.append(chunk)
        elif stored[chunk.chunk_id] != current[chunk.chunk_id]:
            changed.append(chunk)
    removed = sorted(record_id for record_id in stored if record_id not in current)
    unchanged = len(chunks) - len(new) - len(changed)
    return SyncPlan(new, changed, unchanged, removed, current)


def apply_sync(
    plan: SyncPlan,
    store: VectorStore,
    embedder: Embedder,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> SyncResult:
    """Carry out a plan: embed and write in batches, then delete what is gone.

    New content is written before stale content is deleted, so the index never
    has less than it should mid-run. If the run is interrupted, running it again
    picks up from the batches already written.
    """
    pending = plan.to_embed
    written = 0
    for start in range(0, len(pending), WRITE_BATCH):
        batch = pending[start : start + WRITE_BATCH]
        vectors = embedder.embed_documents([chunk.embedding_text for chunk in batch])
        store.upsert(
            [
                Record(
                    chunk.chunk_id,
                    vector,
                    {**chunk_metadata(chunk), FINGERPRINT_FIELD: plan.fingerprints[chunk.chunk_id]},
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]
        )
        written += len(batch)
        if progress is not None:
            progress(written, len(pending))
    if plan.removed:
        store.delete(plan.removed)
    return SyncResult(embedded=len(pending), written=written, deleted=len(plan.removed))
