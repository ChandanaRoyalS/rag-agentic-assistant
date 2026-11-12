"""A vector store in one file on disk. No service, no key.

The file is JSON Lines: a header line, then one record per line with its vector
as base64-encoded 32-bit floats. Vectors are scaled to unit length when stored,
so a search is one matrix product. Every change rewrites the file through a
temporary file and an atomic rename, so an interrupted run cannot leave half a
file behind. This is exact (brute-force) search, sized for thousands of chunks.
"""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from rag_assistant.vectorstores.base import (
    FINGERPRINT_FIELD,
    METRIC,
    Match,
    Record,
    StoreInfo,
    VectorStoreError,
    normalize_filters,
)

_FORMAT = 1
_Vector = npt.NDArray[np.float32]


def _unit(vector: Sequence[float], dimension: int, what: str) -> _Vector:
    array = np.asarray(vector, dtype=np.float32)
    if array.shape != (dimension,):
        raise VectorStoreError(f"{what} has {array.size} values; this index holds {dimension}.")
    norm = float(np.linalg.norm(array))
    return array / norm if norm else array


class LocalVectorStore:
    def __init__(self, path: Path, *, dimension: int) -> None:
        self._path = path
        self._dimension = dimension
        self._ids: list[str] | None = None  # None until the file has been read
        self._metadata: dict[str, dict[str, Any]] = {}
        self._vectors: dict[str, _Vector] = {}
        self._matrix: _Vector | None = None
        # The file is read on first use. Several threads may make that first use at once
        # (the evaluation answers questions in parallel), so reads and writes take turns.
        self._lock = threading.RLock()
        self.writes = 0  # times the file was rewritten, for tests and reports

    # -- file --------------------------------------------------------------- #

    def _load(self) -> None:
        if self._ids is not None:
            return
        self._metadata, self._vectors, self._matrix = {}, {}, None
        if not self._path.is_file():
            self._ids = []
            return
        with self._path.open(encoding="utf-8") as handle:
            header = json.loads(handle.readline() or "{}")
            if header.get("format") != _FORMAT:
                raise VectorStoreError(
                    f"{self._path} is not a local index this version can read. "
                    "Run the ingest command with --rebuild to recreate it."
                )
            if header.get("dimension") != self._dimension:
                raise VectorStoreError(
                    f"The local index at {self._path} holds vectors of length "
                    f"{header.get('dimension')}, but the selected embedding model produces "
                    f"{self._dimension}. Run the ingest command with --rebuild to recreate it."
                )
            for line in handle:
                row = json.loads(line)
                self._metadata[row["id"]] = row["metadata"]
                self._vectors[row["id"]] = np.frombuffer(
                    base64.b64decode(row["vector"]), dtype="<f4"
                ).astype(np.float32)
        self._ids = sorted(self._metadata)

    def _save(self) -> None:
        assert self._ids is not None
        self._ids = sorted(self._metadata)
        self._matrix = None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._path.with_name(self._path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            header = {"format": _FORMAT, "dimension": self._dimension, "metric": METRIC}
            handle.write(json.dumps(header) + "\n")
            for record_id in self._ids:
                row = {
                    "id": record_id,
                    "vector": base64.b64encode(
                        self._vectors[record_id].astype("<f4").tobytes()
                    ).decode("ascii"),
                    "metadata": self._metadata[record_id],
                }
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        temporary.replace(self._path)  # atomic on the same file system
        self.writes += 1

    # -- interface ---------------------------------------------------------- #

    def info(self) -> StoreInfo:
        with self._lock:
            exists = self._path.is_file()
            self._load()
            assert self._ids is not None
            return StoreInfo(
                "local", str(self._path), self._dimension, METRIC, len(self._ids), exists
            )

    def fingerprints(self) -> dict[str, str]:
        with self._lock:
            self._load()
            return {
                record_id: str(metadata.get(FINGERPRINT_FIELD, ""))
                for record_id, metadata in self._metadata.items()
            }

    def upsert(self, records: Sequence[Record]) -> None:
        if not records:
            return
        with self._lock:
            self._load()
            for record in records:
                self._vectors[record.id] = _unit(
                    record.vector, self._dimension, f"Record {record.id}"
                )
                self._metadata[record.id] = dict(record.metadata)
            self._save()

    def delete(self, ids: Sequence[str]) -> None:
        with self._lock:
            self._load()
            found = [record_id for record_id in ids if record_id in self._metadata]
            if not found:
                return
            for record_id in found:
                del self._metadata[record_id]
                del self._vectors[record_id]
            self._save()

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        filters: Mapping[str, str | Sequence[str]] | None = None,
    ) -> list[Match]:
        if top_k < 1:
            raise VectorStoreError("top_k must be at least 1.")
        wanted = normalize_filters(filters)
        with self._lock:
            self._load()
            assert self._ids is not None
            if not self._ids:
                return []
            if self._matrix is None:
                self._matrix = np.stack([self._vectors[record_id] for record_id in self._ids])
            scores = self._matrix @ _unit(vector, self._dimension, "The query vector")
            candidates = [
                (float(scores[row]), record_id)
                for row, record_id in enumerate(self._ids)
                if all(
                    self._metadata[record_id].get(field) in values
                    for field, values in wanted.items()
                )
            ]
            candidates.sort(key=lambda item: (-item[0], item[1]))  # ties broken by ID
            return [
                Match(record_id, score, dict(self._metadata[record_id]))
                for score, record_id in candidates[:top_k]
            ]

    def clear(self) -> None:
        with self._lock:
            if self._path.is_file():
                self._path.unlink()
                self.writes += 1
            self._ids, self._metadata, self._vectors, self._matrix = [], {}, {}, None
