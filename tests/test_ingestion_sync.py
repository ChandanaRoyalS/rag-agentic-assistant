"""Incremental ingestion: only changed chunks are embedded, and the index follows the corpus.

Every scenario runs against both stores: the on-disk store and the Pinecone
store (through the real SDK and a local simulator).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import pinecone
import pytest

from rag_assistant.embeddings import EmbeddingError, HashingEmbedder, PineconeEmbedder
from rag_assistant.ingestion import Chunk, build_chunks
from rag_assistant.ingestion import sync as sync_module
from rag_assistant.ingestion.sync import (
    SyncPlan,
    apply_sync,
    chunk_metadata,
    fingerprint,
    plan_sync,
    planned_requests,
)
from rag_assistant.vectorstores import LocalVectorStore, PineconeVectorStore, VectorStore
from simulators import PineconeSimulator

DIMENSION = 64
DOCUMENTS = {
    "refunds.md": (
        "# Refund policy\n\n## Window\n\nRefunds are issued within 14 days of purchase.\n\n"
        "## Method\n\nMoney goes back to the original payment card.\n\n"
        "## Exceptions\n\nGift cards and custom contracts are not refunded.\n"
    ),
    "shipping.md": "# Shipping\n\n## Speed\n\nOrders ship within two working days.\n",
    "hours.txt": "Support hours\n=============\n\nThe team answers from 9 to 5 on weekdays.\n",
}


class CountingStore:
    """Wraps a store and counts the calls that change it."""

    def __init__(self, inner: VectorStore) -> None:
        self.inner = inner
        self.upserted: list[str] = []
        self.deleted: list[str] = []

    def __getattr__(self, name: str) -> object:
        return getattr(self.inner, name)

    def upsert(self, records: Sequence[object]) -> None:
        self.upserted.extend(r.id for r in records)  # type: ignore[attr-defined]
        self.inner.upsert(records)  # type: ignore[arg-type]

    def delete(self, ids: Sequence[str]) -> None:
        self.deleted.extend(ids)
        self.inner.delete(ids)


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    folder = tmp_path / "docs"
    folder.mkdir()
    for name, text in DOCUMENTS.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


@pytest.fixture(params=["local", "pinecone"])
def store(
    request: pytest.FixtureRequest, tmp_path: Path, pinecone_simulator: PineconeSimulator
) -> CountingStore:
    if request.param == "local":
        return CountingStore(LocalVectorStore(tmp_path / "index.jsonl", dimension=DIMENSION))
    client = pinecone.Pinecone(api_key="test-pinecone-key", host=pinecone_simulator.url)
    return CountingStore(
        PineconeVectorStore(
            client,
            index_name="support-kb",
            namespace="default",
            dimension=DIMENSION,
            cloud="aws",
            region="us-east-1",
            sleep=lambda seconds: None,
        )
    )


def chunks_of(corpus: Path, size: int = 16) -> list[Chunk]:
    """Chunks small enough that each section of the refund policy is its own chunk."""
    return build_chunks(corpus, root=corpus.parent, chunk_size=size, chunk_overlap=0).chunks


def run(corpus: Path, store: CountingStore) -> tuple[SyncPlan, HashingEmbedder]:
    """One ingestion run with a fresh embedder, the way a new process would do it."""
    embedder = HashingEmbedder(DIMENSION)
    store.upserted.clear()
    store.deleted.clear()
    plan = plan_sync(chunks_of(corpus), store.fingerprints(), embedder)
    apply_sync(plan, store, embedder)  # type: ignore[arg-type]
    return plan, embedder


# --------------------------------------------------------------------------- #
# The three guarantees
# --------------------------------------------------------------------------- #


def test_first_run_embeds_and_stores_every_chunk(corpus: Path, store: CountingStore) -> None:
    chunks = chunks_of(corpus)
    assert len(chunks) == 5  # three for the refund policy, one each for the others

    plan, embedder = run(corpus, store)

    assert (len(plan.new), len(plan.changed), plan.unchanged, plan.removed) == (5, 0, 0, [])
    assert embedder.usage.texts == 5
    assert sorted(store.fingerprints()) == sorted(c.chunk_id for c in chunks)
    assert store.info().count == 5


def test_rerunning_with_no_changes_embeds_nothing_and_writes_nothing(
    corpus: Path, store: CountingStore, tmp_path: Path, pinecone_simulator: PineconeSimulator
) -> None:
    run(corpus, store)
    index_file = tmp_path / "index.jsonl"
    before = index_file.stat().st_mtime_ns if index_file.exists() else None
    requests_before = len(pinecone_simulator.requests)

    plan, embedder = run(corpus, store)

    assert plan.is_noop
    assert (len(plan.new), len(plan.changed), plan.unchanged, plan.removed) == (0, 0, 5, [])
    assert plan.tokens_estimated == 0
    assert embedder.usage.texts == 0
    assert store.upserted == [] and store.deleted == []
    if before is not None:
        assert index_file.stat().st_mtime_ns == before
    writes = [
        path
        for _, path, _ in pinecone_simulator.requests[requests_before:]
        if path.endswith(("/upsert", "/delete", "/indexes"))
    ]
    assert writes == []


def test_editing_one_section_reembeds_only_that_chunk(corpus: Path, store: CountingStore) -> None:
    run(corpus, store)
    before = {c.section: c.chunk_id for c in chunks_of(corpus) if c.doc_id == "refunds"}
    text = (corpus / "refunds.md").read_text(encoding="utf-8")
    (corpus / "refunds.md").write_text(text.replace("14 days", "30 days"), encoding="utf-8")

    plan, embedder = run(corpus, store)

    after = {c.section: c.chunk_id for c in chunks_of(corpus) if c.doc_id == "refunds"}
    assert after["Window"] != before["Window"]
    assert after["Method"] == before["Method"]
    assert after["Exceptions"] == before["Exceptions"]
    assert [c.chunk_id for c in plan.new] == [after["Window"]]
    assert plan.changed == []
    assert plan.unchanged == 4
    assert plan.removed == [before["Window"]]
    assert embedder.usage.texts == 1
    assert store.upserted == [after["Window"]]
    assert store.deleted == [before["Window"]]
    stored = store.fingerprints()
    assert before["Window"] not in stored
    assert len(stored) == 5


def test_search_finds_the_edited_text_afterwards(corpus: Path, store: CountingStore) -> None:
    run(corpus, store)
    text = (corpus / "refunds.md").read_text(encoding="utf-8")
    (corpus / "refunds.md").write_text(text.replace("14 days", "30 days"), encoding="utf-8")
    _, embedder = run(corpus, store)

    matches = store.query(embedder.embed_query("refunds issued within days of purchase"), 5)

    texts = [m.metadata["text"] for m in matches]
    assert "30 days" in matches[0].metadata["text"]
    assert not any("14 days" in t for t in texts)


def test_a_removed_document_is_removed_from_the_index(corpus: Path, store: CountingStore) -> None:
    run(corpus, store)
    gone = [c.chunk_id for c in chunks_of(corpus) if c.doc_id == "shipping"]
    (corpus / "shipping.md").rename(corpus.parent / "shipping.md.bak")

    plan, embedder = run(corpus, store)

    assert plan.removed == gone
    assert (len(plan.new), len(plan.changed), plan.unchanged) == (0, 0, 4)
    assert embedder.usage.texts == 0
    assert store.upserted == []
    assert store.deleted == gone
    assert store.info().count == 4
    assert not any(m.metadata["doc_id"] == "shipping" for m in store.query([1.0] * DIMENSION, 10))


def test_an_added_document_embeds_only_its_own_chunks(corpus: Path, store: CountingStore) -> None:
    run(corpus, store)
    (corpus / "returns.md").write_text("# Returns\n\nSend items back within 30 days.\n", "utf-8")

    plan, embedder = run(corpus, store)

    assert [c.doc_id for c in plan.new] == ["returns"]
    assert (plan.unchanged, plan.removed, embedder.usage.texts) == (5, [], 1)
    assert store.info().count == 6


# --------------------------------------------------------------------------- #
# Fingerprints
# --------------------------------------------------------------------------- #


def test_a_metadata_only_change_keeps_the_id_and_replaces_the_record(
    corpus: Path, store: CountingStore
) -> None:
    run(corpus, store)
    embedder = HashingEmbedder(DIMENSION)
    chunks = chunks_of(corpus)
    archived = [
        dataclasses.replace(c, status="superseded") if c.doc_id == "shipping" else c for c in chunks
    ]
    store.upserted.clear()

    plan = plan_sync(archived, store.fingerprints(), embedder)
    apply_sync(plan, store, embedder)  # type: ignore[arg-type]

    assert [c.doc_id for c in plan.changed] == ["shipping"]
    assert (plan.new, plan.removed, plan.unchanged) == ([], [], 4)
    assert store.upserted == [c.chunk_id for c in chunks if c.doc_id == "shipping"]
    assert store.info().count == 5
    [match] = store.query(embedder.embed_query("orders ship"), 1, {"status": "superseded"})
    assert match.metadata["doc_id"] == "shipping"


def test_switching_the_embedding_model_reembeds_everything(
    corpus: Path, store: CountingStore
) -> None:
    run(corpus, store)

    class OtherModel(HashingEmbedder):
        def __init__(self) -> None:
            super().__init__(DIMENSION)
            self.name = "another-model"

    other = OtherModel()
    plan = plan_sync(chunks_of(corpus), store.fingerprints(), other)

    assert (len(plan.new), len(plan.changed), plan.unchanged, plan.removed) == (0, 5, 0, [])


def test_fingerprint_covers_text_metadata_and_model(corpus: Path) -> None:
    embedder = HashingEmbedder(DIMENSION)
    chunk = chunks_of(corpus)[0]

    assert fingerprint(chunk, embedder) == fingerprint(chunk, HashingEmbedder(DIMENSION))
    assert len(fingerprint(chunk, embedder)) == 16
    for changed in (
        dataclasses.replace(chunk, region="eu"),
        dataclasses.replace(chunk, text=chunk.text + " More.", content_hash="0" * 64),
        dataclasses.replace(chunk, title="Another title"),
    ):
        assert fingerprint(changed, embedder) != fingerprint(chunk, embedder)
    assert fingerprint(chunk, HashingEmbedder(128)) != fingerprint(chunk, embedder)


def test_stored_metadata_is_the_chunk_without_its_id_or_empty_values(corpus: Path) -> None:
    chunk = next(c for c in chunks_of(corpus) if c.doc_id == "hours")

    metadata = chunk_metadata(chunk)

    assert "chunk_id" not in metadata
    assert "product" not in metadata and "version" not in metadata  # empty for a plain folder
    assert "sections" not in metadata  # no headings below the title
    assert metadata["doc_id"] == "hours"
    assert metadata["text"] == chunk.text
    assert metadata["source"] == "docs/hours.txt"
    assert metadata["token_count"] == chunk.token_count
    assert metadata["region"] == "global"


def test_stored_records_carry_everything_needed_to_cite_a_chunk(
    corpus: Path, store: CountingStore
) -> None:
    _, embedder = run(corpus, store)
    chunk = next(c for c in chunks_of(corpus) if c.section == "Method")

    [match] = store.query(embedder.embed_query("money back original payment card"), 1)

    assert match.id == chunk.chunk_id
    assert match.metadata == {
        **chunk_metadata(chunk),
        "fingerprint": fingerprint(chunk, embedder),
    }
    assert match.metadata["title"] == "Refund policy"
    assert match.metadata["sections"] == ["Method"]


# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #


def test_two_chunks_with_one_id_are_refused(corpus: Path) -> None:
    chunks = chunks_of(corpus)

    with pytest.raises(ValueError, match="share the ID"):
        plan_sync([*chunks, chunks[0]], {}, HashingEmbedder(DIMENSION))


def test_planning_changes_nothing(corpus: Path, store: CountingStore) -> None:
    embedder = HashingEmbedder(DIMENSION)

    plan = plan_sync(chunks_of(corpus), store.fingerprints(), embedder)

    assert len(plan.to_embed) == 5
    assert plan.tokens_estimated > 0
    assert embedder.usage.texts == 0
    assert store.upserted == []
    assert store.info().count == 0
    assert store.info().exists is False


def test_an_interrupted_run_keeps_its_progress_and_the_next_run_finishes_it(
    corpus: Path, store: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sync_module, "WRITE_BATCH", 2)

    class FailsOnThirdBatch(HashingEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            if self.usage.texts >= 4:
                raise EmbeddingError("service went away")
            return super().embed_documents(texts)

    flaky = FailsOnThirdBatch(DIMENSION)
    plan = plan_sync(chunks_of(corpus), store.fingerprints(), flaky)
    with pytest.raises(EmbeddingError):
        apply_sync(plan, store, flaky)  # type: ignore[arg-type]
    assert store.info().count == 4  # two batches of two were stored before the failure

    plan, embedder = run(corpus, store)

    assert (len(plan.new), plan.unchanged) == (1, 4)
    assert embedder.usage.texts == 1
    assert store.info().count == 5


def test_new_chunks_are_written_before_old_ones_are_deleted(
    corpus: Path, store: CountingStore
) -> None:
    run(corpus, store)
    order: list[str] = []
    inner_upsert, inner_delete = store.inner.upsert, store.inner.delete
    store.inner.upsert = lambda records: (order.append("write"), inner_upsert(records))[1]  # type: ignore[method-assign]
    store.inner.delete = lambda ids: (order.append("delete"), inner_delete(ids))[1]  # type: ignore[method-assign]
    text = (corpus / "refunds.md").read_text(encoding="utf-8")
    (corpus / "refunds.md").write_text(text.replace("14 days", "30 days"), encoding="utf-8")

    run(corpus, store)

    assert order == ["write", "delete"]


def test_progress_is_reported_per_batch(
    corpus: Path, store: CountingStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sync_module, "WRITE_BATCH", 2)
    embedder = HashingEmbedder(DIMENSION)
    seen: list[tuple[int, int]] = []

    plan = plan_sync(chunks_of(corpus), {}, embedder)
    result = apply_sync(
        plan,
        store,  # type: ignore[arg-type]
        embedder,
        progress=lambda done, total: seen.append((done, total)),
    )

    assert seen == [(2, 5), (4, 5), (5, 5)]
    assert (result.embedded, result.written, result.deleted) == (5, 5, 0)


def test_the_planned_request_count_is_what_the_run_then_makes(
    tmp_path: Path, pinecone_simulator: PineconeSimulator
) -> None:
    """A write batch of 200 chunks is three requests of at most 96 texts, so 416 chunks take 7."""
    folder = tmp_path / "many"
    folder.mkdir()
    for n in range(416):
        (folder / f"note-{n:03d}.md").write_text(f"# Note {n}\n\nFact number {n}.\n", "utf-8")
    chunks = build_chunks(folder, root=tmp_path, chunk_size=400, chunk_overlap=0).chunks
    client = pinecone.Pinecone(
        api_key="test-pinecone-key",
        host=pinecone_simulator.url,
        retry_config=pinecone.RetryConfig(max_retries=0),
    )
    embedder = PineconeEmbedder(client, model="llama-text-embed-v2", dimensions=384)
    store = LocalVectorStore(tmp_path / "index.jsonl", dimension=384)

    plan = plan_sync(chunks, {}, embedder)
    planned = planned_requests(plan, embedder)
    apply_sync(plan, store, embedder)

    assert len(chunks) == 416
    assert planned == 7
    assert embedder.usage.requests == planned
    assert planned_requests(plan_sync(chunks, store.fingerprints(), embedder), embedder) == 0
    assert planned_requests(plan, HashingEmbedder(384)) == 0
