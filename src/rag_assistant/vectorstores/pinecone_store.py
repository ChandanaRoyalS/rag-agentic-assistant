"""Pinecone as the vector store.

Written against ``pinecone`` 10.3 (API version 2026-07), checked 2026-11-11.
In that version a new index is created with a schema of named fields and is
read and written through ``index.documents``. This store declares one
``dense_vector`` field, :data:`VECTOR_FIELD`, and keeps chunk metadata as
ordinary document fields, which Pinecone indexes for filtering automatically.

Everything here goes through a client object passed in, so the logic is tested
offline against a stand-in with the same methods.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from rag_assistant.vectorstores.base import (
    FINGERPRINT_FIELD,
    METRIC,
    Match,
    Record,
    StoreInfo,
    VectorStoreError,
    normalize_filters,
)

VECTOR_FIELD = "embedding"
_UPSERT_BATCH = 100  # documents per request; the service also caps the encoded size
_IDS_PER_REQUEST = 1000  # the SDK's cap for fetch and delete by ID
_LIST_PAGE = 100  # the SDK's cap for one page of IDs
_RESERVED = {"_id", "_score", VECTOR_FIELD}
_RAISE = object()


def pinecone_filter(filters: Mapping[str, str | Sequence[str]] | None) -> dict[str, Any] | None:
    """The same filter rules as the local store, in Pinecone's filter language."""
    clauses: list[dict[str, Any]] = [
        {field: {"$eq": values[0]} if len(values) == 1 else {"$in": values}}
        for field, values in sorted(normalize_filters(filters).items())
    ]
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class PineconeVectorStore:
    def __init__(
        self,
        client: Any,
        *,
        index_name: str,
        namespace: str,
        dimension: int,
        cloud: str,
        region: str,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not namespace:
            raise VectorStoreError("Pinecone needs a namespace; set vector_store.namespace.")
        self._client = client
        self._index_name = index_name
        self._namespace = namespace
        self._dimension = dimension
        self._cloud = cloud
        self._region = region
        self._sleep = sleep
        self._index: Any = None

    # -- index -------------------------------------------------------------- #

    def _call(
        self,
        action: str,
        function: Callable[..., Any],
        /,
        *,
        if_missing: Any = _RAISE,
        **kwargs: Any,
    ) -> Any:
        """Run one SDK call, turning its errors into a message a person can act on.

        ``if_missing`` is returned when Pinecone answers "not found", which is how a
        namespace that has never been written to may answer a read.
        """
        import pinecone  # imported here so the offline path never needs the package

        try:
            return function(**kwargs)
        except pinecone.NotFoundError as exc:
            if if_missing is _RAISE:
                raise VectorStoreError(f"Pinecone could not {action}: {exc}") from exc
            return if_missing
        except pinecone.UnauthorizedError as exc:
            raise VectorStoreError(
                "Pinecone rejected the API key. Check PINECONE_API_KEY in .env."
            ) from exc
        except pinecone.PineconeError as exc:
            raise VectorStoreError(f"Pinecone could not {action}: {exc}") from exc

    def _open(self, *, create: bool) -> bool:
        """Connect to the index, checking its shape. False if it does not exist."""
        if self._index is not None:
            return True
        indexes = self._client.indexes
        if not self._call("look up the index", indexes.exists, name=self._index_name):
            if not create:
                return False
            self._call(
                "create the index",
                indexes.create,
                name=self._index_name,
                schema={
                    "fields": {
                        VECTOR_FIELD: {
                            "type": "dense_vector",
                            "dimension": self._dimension,
                            "metric": METRIC,
                        }
                    }
                },
                deployment={
                    "deployment_type": "managed",
                    "cloud": self._cloud,
                    "region": self._region,
                },
            )
        model = self._call("describe the index", indexes.describe, name=self._index_name)
        fields = getattr(getattr(model, "schema", None), "fields", None) or {}
        field = fields.get(VECTOR_FIELD)
        dimension = getattr(field, "dimension", None)
        metric = str(getattr(field, "metric", "") or "").lower()
        if field is None or dimension is None:
            raise VectorStoreError(
                f"Pinecone index {self._index_name!r} exists but has no dense vector field "
                f"named {VECTOR_FIELD!r}, so it was not created by this project. "
                "Set vector_store.index_name to a name that is not in use."
            )
        if dimension != self._dimension or metric != METRIC:
            raise VectorStoreError(
                f"Pinecone index {self._index_name!r} holds {dimension}-value vectors compared "
                f"by {metric}; the selected embedding model needs {self._dimension} and "
                f"{METRIC}. An index's shape cannot be changed: set vector_store.index_name "
                "to a new name, or delete the index in the Pinecone console."
            )
        self._index = self._call("open the index", self._client.index, name=self._index_name)
        return True

    # -- interface ---------------------------------------------------------- #

    def _count(self) -> int:
        stats = self._call("read index statistics", self._index.describe_index_stats)
        summary = (getattr(stats, "namespaces", None) or {}).get(self._namespace)
        return int(getattr(summary, "vector_count", 0) or 0)

    def info(self) -> StoreInfo:
        exists = self._open(create=False)
        location = f"index {self._index_name}, namespace {self._namespace}"
        count = self._count() if exists else 0
        return StoreInfo("pinecone", location, self._dimension, METRIC, count, exists)

    def fingerprints(self) -> dict[str, str]:
        if not self._open(create=False):
            return {}
        documents = self._index.documents
        listed = documents.list(namespace=self._namespace, limit=_LIST_PAGE)  # lazy: no request yet
        entries = self._call("list the stored chunks", lambda: list(listed), if_missing=[])
        ids = [entry.id for entry in entries]
        found: dict[str, str] = {}
        for start in range(0, len(ids), _IDS_PER_REQUEST):
            response = self._call(
                "read stored fingerprints",
                documents.fetch,
                if_missing=None,
                namespace=self._namespace,
                ids=ids[start : start + _IDS_PER_REQUEST],
                include_fields=[FINGERPRINT_FIELD],
            )
            for record_id, document in (response.documents if response else {}).items():
                found[record_id] = str(document.get(FINGERPRINT_FIELD) or "")
        # An ID that was listed but not fetched is treated as stored with an unknown
        # fingerprint, so it is rewritten rather than left in doubt.
        return {record_id: found.get(record_id, "") for record_id in ids}

    def upsert(self, records: Sequence[Record]) -> None:
        if not records:
            return
        self._open(create=True)
        documents = []
        for record in records:
            clash = _RESERVED.intersection(record.metadata)
            if clash:
                raise VectorStoreError(f"Metadata may not use the names {sorted(clash)}.")
            if len(record.vector) != self._dimension:
                raise VectorStoreError(
                    f"Record {record.id} has {len(record.vector)} values; "
                    f"this index holds {self._dimension}."
                )
            documents.append(
                {"_id": record.id, VECTOR_FIELD: list(record.vector), **record.metadata}
            )
        result = self._call(
            "write chunks",
            self._index.documents.batch_upsert,
            namespace=self._namespace,
            documents=documents,
            batch_size=_UPSERT_BATCH,
            show_progress=False,
        )
        if result.has_errors:
            first = result.errors[0]
            detail = getattr(first, "error_message", None) or str(first)
            raise VectorStoreError(
                f"Pinecone accepted {result.successful_item_count} of "
                f"{result.total_item_count} chunks. First error: {detail}. "
                "Run the command again to send the rest."
            )

    def delete(self, ids: Sequence[str]) -> None:
        if not ids or not self._open(create=False):
            return
        for start in range(0, len(ids), _IDS_PER_REQUEST):
            self._call(
                "delete chunks",
                self._index.documents.delete,
                if_missing=None,
                namespace=self._namespace,
                ids=list(ids[start : start + _IDS_PER_REQUEST]),
            )

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filters: Mapping[str, str | Sequence[str]] | None = None,
    ) -> list[Match]:
        if top_k < 1:
            raise VectorStoreError("top_k must be at least 1.")
        wanted = pinecone_filter(filters)
        if len(vector) != self._dimension:
            raise VectorStoreError(
                f"The query vector has {len(vector)} values; this index holds {self._dimension}."
            )
        if not self._open(create=False):
            return []
        response = self._call(
            "search",
            self._index.documents.search,
            if_missing=None,
            namespace=self._namespace,
            score_by=[{"type": "dense_vector", "field": VECTOR_FIELD, "values": list(vector)}],
            top_k=top_k,
            include_fields=["*"],
            filter=wanted,
        )
        matches: list[Match] = []
        for document in response.matches if response else []:
            fields = {k: v for k, v in document.to_dict().items() if k not in _RESERVED}
            matches.append(Match(document.id, float(document.score or 0.0), fields))
        return matches

    def clear(self) -> None:
        if not self._open(create=False):
            return
        self._call(
            "clear the namespace",
            self._index.documents.delete,
            if_missing=None,
            namespace=self._namespace,
            delete_all=True,
        )

    def wait_for_count(self, expected: int, *, timeout: float = 60.0, interval: float = 2.0) -> int:
        """Pinecone applies writes asynchronously; poll until the count settles or time runs out."""
        if not self._open(create=False):
            return 0
        waited = 0.0
        count = self._count()
        while count != expected and waited < timeout:
            self._sleep(interval)
            waited += interval
            count = self._count()
        return count
