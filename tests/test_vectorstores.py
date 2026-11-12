"""The local store and the Pinecone store, held to the same behavior.

Tests that take the ``store`` fixture run twice: once against the on-disk store
and once against the Pinecone store, which talks to a local simulator through
the real Pinecone SDK.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pinecone
import pytest

from rag_assistant.config import load_config
from rag_assistant.vectorstores import (
    FilterError,
    LocalVectorStore,
    PineconeVectorStore,
    Record,
    VectorStore,
    VectorStoreError,
    build_vector_store,
    local_index_path,
    normalize_filters,
)
from rag_assistant.vectorstores.pinecone_store import pinecone_filter
from simulators import PineconeSimulator

DIMENSION = 4


def record(record_id: str, vector: list[float], **metadata: Any) -> Record:
    metadata.setdefault("fingerprint", f"fp-{record_id}")
    return Record(record_id, vector, metadata)


RECORDS = [
    record("refund-eu:1", [1.0, 0.0, 0.0, 0.0], doc_id="refund-eu", doc_type="policy", region="eu"),
    record("refund-us:1", [0.9, 0.1, 0.0, 0.0], doc_id="refund-us", doc_type="policy", region="us"),
    record("faq-eu:1", [0.6, 0.8, 0.0, 0.0], doc_id="faq-eu", doc_type="faq", region="eu"),
    record("howto:1", [0.0, 0.0, 1.0, 0.0], doc_id="howto", doc_type="how-to", region="global"),
    record("note:1", [0.0, 1.0, 0.0, 0.0], doc_id="note", doc_type="faq"),  # no region
]
QUERY = [1.0, 0.0, 0.0, 0.0]


def pinecone_store(simulator: PineconeSimulator, **options: Any) -> PineconeVectorStore:
    client = pinecone.Pinecone(api_key="test-pinecone-key", host=simulator.url)
    settings: dict[str, Any] = {
        "index_name": "support-kb",
        "namespace": "default",
        "dimension": DIMENSION,
        "cloud": "aws",
        "region": "us-east-1",
        "sleep": lambda seconds: None,
    }
    return PineconeVectorStore(client, **{**settings, **options})


@pytest.fixture(params=["local", "pinecone"])
def reopen(
    request: pytest.FixtureRequest, tmp_path: Path, pinecone_simulator: PineconeSimulator
) -> Callable[[], VectorStore]:
    """Returns a function that opens the same store again, as a later run would."""
    if request.param == "local":
        return lambda: LocalVectorStore(tmp_path / "index" / "default.jsonl", dimension=DIMENSION)
    return lambda: pinecone_store(pinecone_simulator)


@pytest.fixture
def store(reopen: Callable[[], VectorStore]) -> VectorStore:
    return reopen()


# --------------------------------------------------------------------------- #
# Behavior both stores share
# --------------------------------------------------------------------------- #


def test_a_store_that_was_never_written_is_empty_and_reading_it_creates_nothing(
    store: VectorStore, tmp_path: Path, pinecone_simulator: PineconeSimulator
) -> None:
    info = store.info()

    assert (info.count, info.exists, info.dimension, info.metric) == (0, False, DIMENSION, "cosine")
    assert store.fingerprints() == {}
    assert store.query(QUERY, 3) == []
    store.delete(["nothing"])
    store.clear()
    assert not (tmp_path / "index").exists()
    assert pinecone_simulator.indexes == {}
    assert not any(method == "POST" for method, _, _ in pinecone_simulator.requests)


def test_written_records_can_be_counted_and_listed_by_a_later_run(
    store: VectorStore, reopen: Callable[[], VectorStore]
) -> None:
    store.upsert(RECORDS)

    later = reopen()
    assert (later.info().count, later.info().exists) == (5, True)
    assert later.fingerprints() == {r.id: f"fp-{r.id}" for r in RECORDS}


def test_search_returns_the_closest_records_first_with_cosine_scores(store: VectorStore) -> None:
    store.upsert(RECORDS)

    matches = store.query(QUERY, 3)

    assert [m.id for m in matches] == ["refund-eu:1", "refund-us:1", "faq-eu:1"]
    assert matches[0].score == pytest.approx(1.0, abs=1e-6)
    assert matches[1].score == pytest.approx(0.9 / math.sqrt(0.82), abs=1e-6)
    assert matches[2].score == pytest.approx(0.6, abs=1e-6)


def test_the_length_of_a_vector_does_not_change_its_score(store: VectorStore) -> None:
    store.upsert([record("long:1", [10.0, 0.0, 0.0, 0.0]), record("short:1", [0.1, 0.0, 0.0, 0.0])])

    matches = store.query([5.0, 0.0, 0.0, 0.0], 2)

    assert [m.score for m in matches] == pytest.approx([1.0, 1.0], abs=1e-6)
    assert [m.id for m in matches] == ["long:1", "short:1"]  # ties are ordered by ID


def test_top_k_limits_the_results(store: VectorStore) -> None:
    store.upsert(RECORDS)

    assert len(store.query(QUERY, 1)) == 1
    assert len(store.query(QUERY, 50)) == 5
    with pytest.raises(VectorStoreError, match="top_k"):
        store.query(QUERY, 0)


@pytest.mark.parametrize(
    "filters, expected",
    [
        ({"region": "eu"}, ["refund-eu:1", "faq-eu:1"]),
        ({"region": ["eu", "us"]}, ["refund-eu:1", "refund-us:1", "faq-eu:1"]),
        ({"region": "eu", "doc_type": "policy"}, ["refund-eu:1"]),
        ({"doc_type": ["faq", "how-to"], "region": ["eu", "global"]}, ["faq-eu:1", "howto:1"]),
        ({"doc_id": "note"}, ["note:1"]),
        ({"region": "mars"}, []),
        ({"doc_type": "faq", "region": "us"}, []),
        ({}, ["refund-eu:1", "refund-us:1", "faq-eu:1", "howto:1", "note:1"]),
        (None, ["refund-eu:1", "refund-us:1", "faq-eu:1", "howto:1", "note:1"]),
    ],
)
def test_metadata_filters(
    store: VectorStore, filters: dict[str, str | list[str]] | None, expected: list[str]
) -> None:
    store.upsert(RECORDS)

    assert [m.id for m in store.query(QUERY, 10, filters)] == expected


def test_a_record_without_the_filtered_field_never_matches(store: VectorStore) -> None:
    store.upsert(RECORDS)

    regions = ["eu", "us", "global"]
    assert "note:1" not in [
        m.id for m in store.query([0.0, 1.0, 0.0, 0.0], 10, {"region": regions})
    ]


@pytest.mark.parametrize(
    "filters, problem",
    [
        ({"colour": "blue"}, "Cannot filter on 'colour'"),
        ({"sections": "Refunds"}, "Cannot filter on 'sections'"),
        ({"region": ""}, "needs a text value"),
        ({"region": []}, "needs a text value"),
        ({"region": ["eu", ""]}, "needs a text value"),
    ],
)
def test_filters_that_cannot_work_are_rejected_before_searching(
    store: VectorStore, filters: dict[str, Any], problem: str
) -> None:
    store.upsert(RECORDS)

    with pytest.raises(FilterError, match=problem):
        store.query(QUERY, 3, filters)


def test_writing_a_record_again_replaces_it(store: VectorStore) -> None:
    store.upsert(RECORDS)

    store.upsert(
        [
            record(
                "refund-eu:1",
                [0.0, 0.0, 0.0, 1.0],
                doc_id="refund-eu",
                region="uk",
                fingerprint="v2",
            )
        ]
    )

    assert store.info().count == 5
    assert store.fingerprints()["refund-eu:1"] == "v2"
    [match] = store.query([0.0, 0.0, 0.0, 1.0], 1)
    assert (match.id, match.metadata["region"]) == ("refund-eu:1", "uk")
    assert "doc_type" not in match.metadata  # replaced, not merged
    assert store.query(QUERY, 1)[0].id == "refund-us:1"


def test_deleting_removes_records_and_ignores_unknown_ids(store: VectorStore) -> None:
    store.upsert(RECORDS)

    store.delete(["refund-eu:1", "faq-eu:1", "never-existed"])

    assert sorted(store.fingerprints()) == ["howto:1", "note:1", "refund-us:1"]
    assert [m.id for m in store.query(QUERY, 10, {"region": "eu"})] == []


def test_clearing_empties_the_namespace_and_it_can_be_filled_again(store: VectorStore) -> None:
    store.upsert(RECORDS)

    store.clear()

    assert store.info().count == 0
    assert store.fingerprints() == {}
    store.upsert(RECORDS[:2])
    assert store.info().count == 2


def test_metadata_comes_back_as_it_was_stored(store: VectorStore) -> None:
    metadata = {
        "doc_id": "kb-1",
        "title": "Refund policy — café",
        "sections": ["Eligibility", "Eligibility > Exceptions"],
        "token_count": 204,
        "chunk_index": 0,
        "text": 'Line one.\nLine "two" with a | pipe.',
        "fingerprint": "abc",
    }
    store.upsert([Record("kb-1:abc", [0.5, 0.5, 0.5, 0.5], metadata)])

    [match] = store.query([1.0, 1.0, 1.0, 1.0], 1)

    assert match.metadata == metadata
    assert match.score == pytest.approx(1.0, abs=1e-6)


def test_vectors_of_the_wrong_length_are_refused(store: VectorStore) -> None:
    with pytest.raises(VectorStoreError, match="has 3 values; this index holds 4"):
        store.upsert([record("short:1", [1.0, 0.0, 0.0])])
    store.upsert(RECORDS)
    with pytest.raises(VectorStoreError, match="query vector has 2 values"):
        store.query([1.0, 0.0], 3)


def test_many_records_are_written_listed_and_deleted_in_pages(store: VectorStore) -> None:
    many = [
        record(f"doc-{n:04d}:x", [1.0, float(n % 7), float(n % 3), 0.0], doc_id=f"doc-{n:04d}")
        for n in range(1050)
    ]

    store.upsert(many)

    assert store.info().count == 1050
    assert len(store.fingerprints()) == 1050
    store.delete([r.id for r in many[:1040]])
    assert sorted(store.fingerprints()) == [r.id for r in many[1040:]]


def test_both_stores_rank_and_score_alike(
    tmp_path: Path, pinecone_simulator: PineconeSimulator
) -> None:
    local = LocalVectorStore(tmp_path / "parity.jsonl", dimension=DIMENSION)
    hosted = pinecone_store(pinecone_simulator)
    for target in (local, hosted):
        target.upsert(RECORDS)

    for query in ([1.0, 0.2, 0.0, 0.0], [0.1, 1.0, 0.3, 0.0], [0.0, 0.0, 1.0, 1.0]):
        for filters in (None, {"region": "eu"}, {"doc_type": ["faq", "policy"]}):
            ours, theirs = local.query(query, 5, filters), hosted.query(query, 5, filters)
            assert [m.id for m in ours] == [m.id for m in theirs]
            assert [m.score for m in ours] == pytest.approx([m.score for m in theirs], abs=1e-6)
            assert [m.metadata for m in ours] == [m.metadata for m in theirs]


# --------------------------------------------------------------------------- #
# Filter rules
# --------------------------------------------------------------------------- #


def test_filters_are_normalized_to_lists_of_accepted_values() -> None:
    assert normalize_filters(None) == {}
    assert normalize_filters({"region": "eu", "doc_type": ("faq", "policy")}) == {
        "region": ["eu"],
        "doc_type": ["faq", "policy"],
    }


def test_filters_translate_to_pinecone_operators() -> None:
    assert pinecone_filter(None) is None
    assert pinecone_filter({}) is None
    assert pinecone_filter({"region": "eu"}) == {"region": {"$eq": "eu"}}
    assert pinecone_filter({"region": ["eu", "uk"]}) == {"region": {"$in": ["eu", "uk"]}}
    assert pinecone_filter({"status": "current", "region": ["eu", "uk"]}) == {
        "$and": [{"region": {"$in": ["eu", "uk"]}}, {"status": {"$eq": "current"}}]
    }


# --------------------------------------------------------------------------- #
# Local store only
# --------------------------------------------------------------------------- #


def test_local_file_is_the_same_whatever_order_records_arrive_in(tmp_path: Path) -> None:
    forward = LocalVectorStore(tmp_path / "a.jsonl", dimension=DIMENSION)
    backward = LocalVectorStore(tmp_path / "b.jsonl", dimension=DIMENSION)

    forward.upsert(RECORDS)
    for item in reversed(RECORDS):
        backward.upsert([item])

    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert not list(tmp_path.glob("*.tmp"))
    header = json.loads((tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert header == {"format": 1, "dimension": DIMENSION, "metric": "cosine"}


def test_local_store_rewrites_its_file_only_when_something_changes(tmp_path: Path) -> None:
    store = LocalVectorStore(tmp_path / "index.jsonl", dimension=DIMENSION)
    store.upsert(RECORDS)
    assert store.writes == 1

    store.upsert([])
    store.delete([])
    store.delete(["never-existed"])
    store.fingerprints()
    store.query(QUERY, 3)

    assert store.writes == 1


def test_local_store_refuses_a_file_made_for_another_vector_length(tmp_path: Path) -> None:
    path = tmp_path / "index.jsonl"
    LocalVectorStore(path, dimension=DIMENSION).upsert(RECORDS)
    other = LocalVectorStore(path, dimension=8)

    with pytest.raises(VectorStoreError, match=r"holds vectors of length 4.*produces 8.*--rebuild"):
        other.fingerprints()

    other.clear()  # what --rebuild does
    other.upsert([record("new:1", [1.0] * 8)])
    assert LocalVectorStore(path, dimension=8).info().count == 1


def test_local_store_refuses_a_file_it_does_not_understand(tmp_path: Path) -> None:
    path = tmp_path / "index.jsonl"
    path.write_text('{"format": 99}\n', encoding="utf-8")

    with pytest.raises(VectorStoreError, match="not a local index this version can read"):
        LocalVectorStore(path, dimension=DIMENSION).info()


def test_local_index_path_comes_from_the_settings(tmp_path: Path) -> None:
    env = {"RAG_VECTOR_STORE__INDEX_NAME": "kb-test", "RAG_VECTOR_STORE__NAMESPACE": "staging"}
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    store = build_vector_store(config, dimension=DIMENSION)

    assert isinstance(store, LocalVectorStore)
    assert local_index_path(config) == tmp_path / "data" / "index" / "kb-test" / "staging.jsonl"
    assert store.info().location == str(local_index_path(config))


# --------------------------------------------------------------------------- #
# Pinecone store only
# --------------------------------------------------------------------------- #


def test_pinecone_index_is_created_on_first_write_with_the_right_shape(
    pinecone_simulator: PineconeSimulator,
) -> None:
    store = pinecone_store(pinecone_simulator, cloud="gcp", region="europe-west4")

    store.upsert(RECORDS)

    assert pinecone_simulator.calls("/indexes") == [
        {
            "name": "support-kb",
            "schema": {
                "fields": {
                    "embedding": {
                        "type": "dense_vector",
                        "dimension": DIMENSION,
                        "metric": "cosine",
                    }
                }
            },
            "deployment": {
                "deployment_type": "managed",
                "cloud": "gcp",
                "region": "europe-west4",
            },
        }
    ]
    assert sorted(pinecone_simulator.documents["default"]) == sorted(r.id for r in RECORDS)


def test_pinecone_a_namespace_that_was_never_written_reads_as_empty_even_if_the_service_says_404(
    pinecone_simulator: PineconeSimulator,
) -> None:
    pinecone_store(pinecone_simulator, namespace="first").upsert(RECORDS)
    pinecone_simulator.unknown_namespace_is_404 = True
    other = pinecone_store(pinecone_simulator, namespace="second")

    assert other.fingerprints() == {}
    assert other.query(QUERY, 3) == []
    other.delete(["anything"])
    other.clear()
    assert other.info().count == 0


def test_pinecone_an_existing_index_is_reused_not_recreated(
    pinecone_simulator: PineconeSimulator,
) -> None:
    pinecone_store(pinecone_simulator).upsert(RECORDS[:2])

    pinecone_store(pinecone_simulator).upsert(RECORDS[2:])

    assert len(pinecone_simulator.calls("/indexes")) == 1
    assert len(pinecone_simulator.documents["default"]) == 5


def test_pinecone_documents_carry_the_vector_and_flat_metadata(
    pinecone_simulator: PineconeSimulator,
) -> None:
    pinecone_store(pinecone_simulator).upsert(RECORDS[:1])

    [request] = pinecone_simulator.calls("/documents/upsert")
    assert request == {
        "documents": [
            {
                "_id": "refund-eu:1",
                "embedding": [1.0, 0.0, 0.0, 0.0],
                "doc_id": "refund-eu",
                "doc_type": "policy",
                "region": "eu",
                "fingerprint": "fp-refund-eu:1",
            }
        ]
    }


def test_pinecone_search_sends_one_dense_clause_and_the_filter(
    pinecone_simulator: PineconeSimulator,
) -> None:
    store = pinecone_store(pinecone_simulator)
    store.upsert(RECORDS)

    store.query(QUERY, 2, {"region": ["eu", "us"], "status": "current"})

    [request] = pinecone_simulator.calls("/documents/search")
    assert request == {
        "score_by": [{"type": "dense_vector", "field": "embedding", "values": QUERY}],
        "top_k": 2,
        "include_fields": ["*"],
        "filter": {"$and": [{"region": {"$in": ["eu", "us"]}}, {"status": {"$eq": "current"}}]},
    }


def test_pinecone_requests_use_the_namespace_the_key_and_the_checked_api_version(
    pinecone_simulator: PineconeSimulator,
) -> None:
    store = pinecone_store(pinecone_simulator, namespace="staging")

    store.upsert(RECORDS[:1])

    assert list(pinecone_simulator.documents) == ["staging"]
    assert all(h.get("api-key") == "test-pinecone-key" for h in pinecone_simulator.headers)
    assert {h.get("x-pinecone-api-version") for h in pinecone_simulator.headers} == {"2026-07"}


def test_pinecone_namespaces_do_not_see_each_other(pinecone_simulator: PineconeSimulator) -> None:
    pinecone_store(pinecone_simulator, namespace="a").upsert(RECORDS[:2])
    other = pinecone_store(pinecone_simulator, namespace="b")

    assert other.fingerprints() == {}
    assert other.info().count == 0
    assert other.query(QUERY, 3) == []


@pytest.mark.parametrize(
    "fields, problem",
    [
        (
            {"embedding": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}},
            "holds 1536-value vectors compared by cosine; the selected embedding model needs 4",
        ),
        (
            {"embedding": {"type": "dense_vector", "dimension": DIMENSION, "metric": "dotproduct"}},
            "compared by dotproduct",
        ),
        (
            {"vectors": {"type": "dense_vector", "dimension": DIMENSION, "metric": "cosine"}},
            "was not created by this project",
        ),
    ],
)
def test_pinecone_an_index_of_another_shape_is_refused_and_left_untouched(
    pinecone_simulator: PineconeSimulator, fields: dict[str, Any], problem: str
) -> None:
    pinecone_simulator.add_index("support-kb", fields)
    store = pinecone_store(pinecone_simulator)

    for action in (store.info, store.fingerprints, lambda: store.upsert(RECORDS)):
        with pytest.raises(VectorStoreError, match=problem):
            action()

    assert pinecone_simulator.calls("/indexes") == []
    assert pinecone_simulator.calls("/documents/upsert") == []


def test_pinecone_a_rejected_key_is_reported_without_showing_it(
    pinecone_simulator: PineconeSimulator,
) -> None:
    pinecone_simulator.reject_api_key = True
    store = pinecone_store(pinecone_simulator)

    with pytest.raises(VectorStoreError) as error:
        store.fingerprints()

    assert "Pinecone rejected the API key" in str(error.value)
    assert "test-pinecone-key" not in str(error.value)


def test_pinecone_a_refused_write_reports_what_was_and_was_not_stored(
    pinecone_simulator: PineconeSimulator,
) -> None:
    store = pinecone_store(pinecone_simulator)
    store.upsert(RECORDS[:1])
    for index in pinecone_simulator.indexes.values():  # the service now expects longer vectors
        index["schema"]["fields"]["embedding"]["dimension"] = 8

    with pytest.raises(VectorStoreError, match=r"accepted 0 of 4 chunks.*Run the command again"):
        store.upsert(RECORDS[1:])


def test_pinecone_metadata_may_not_shadow_reserved_fields(
    pinecone_simulator: PineconeSimulator,
) -> None:
    store = pinecone_store(pinecone_simulator)

    with pytest.raises(VectorStoreError, match="may not use the names"):
        store.upsert([Record("x:1", QUERY, {"embedding": "oops"})])


def test_pinecone_needs_a_namespace(pinecone_simulator: PineconeSimulator) -> None:
    with pytest.raises(VectorStoreError, match="needs a namespace"):
        pinecone_store(pinecone_simulator, namespace="")


def test_pinecone_waits_for_the_count_to_catch_up_after_a_write(
    pinecone_simulator: PineconeSimulator,
) -> None:
    waits: list[float] = []
    store = pinecone_store(pinecone_simulator, sleep=waits.append)
    store.upsert(RECORDS)
    pinecone_simulator.stats_lag = 3  # the next three statistics calls still say zero

    assert store.wait_for_count(5, interval=2.0) == 5
    assert waits == [2.0, 2.0, 2.0]


def test_pinecone_stops_waiting_after_the_timeout(pinecone_simulator: PineconeSimulator) -> None:
    waits: list[float] = []
    store = pinecone_store(pinecone_simulator, sleep=waits.append)
    store.upsert(RECORDS)

    assert store.wait_for_count(99, timeout=6.0, interval=2.0) == 5
    assert waits == [2.0, 2.0, 2.0]


def test_pinecone_store_needs_a_key(tmp_path: Path) -> None:
    env = {"RAG_VECTOR_STORE__PROVIDER": "pinecone"}
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    with pytest.raises(VectorStoreError, match="PINECONE_API_KEY is not set"):
        build_vector_store(config, dimension=DIMENSION)


def test_pinecone_store_is_built_from_settings_without_any_network_call(tmp_path: Path) -> None:
    env = {"RAG_VECTOR_STORE__PROVIDER": "pinecone", "PINECONE_API_KEY": "test-pinecone-key"}
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    store = build_vector_store(config, dimension=1536)

    assert isinstance(store, PineconeVectorStore)


def test_a_local_store_can_be_searched_from_many_threads_at_once(tmp_path: Path) -> None:
    """The evaluation answers questions in parallel, and the file is read on first use."""
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "shared.jsonl"
    many = [
        Record(f"r{number:04d}", [math.cos(number), math.sin(number), 0.1 * (number % 7)], {})
        for number in range(1500)
    ]
    LocalVectorStore(path, dimension=3).upsert(many)
    query = [1.0, 0.2, 0.3]
    expected = [match.id for match in LocalVectorStore(path, dimension=3).query(query, 5)]

    for _ in range(20):  # a fresh object each time: every thread races to load the file
        store = LocalVectorStore(path, dimension=3)
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _, s=store: s.query(query, 5), range(16)))
        assert all([match.id for match in result] == expected for result in results)
