"""Vector stores: one interface, a local on-disk implementation and a Pinecone one."""

from rag_assistant.vectorstores.base import (
    FILTERABLE_FIELDS,
    FilterError,
    Match,
    Record,
    StoreInfo,
    VectorStore,
    VectorStoreError,
    normalize_filters,
)
from rag_assistant.vectorstores.factory import build_vector_store, local_index_path
from rag_assistant.vectorstores.local import LocalVectorStore
from rag_assistant.vectorstores.pinecone_store import PineconeVectorStore

__all__ = [
    "FILTERABLE_FIELDS",
    "FilterError",
    "LocalVectorStore",
    "Match",
    "PineconeVectorStore",
    "Record",
    "StoreInfo",
    "VectorStore",
    "VectorStoreError",
    "build_vector_store",
    "local_index_path",
    "normalize_filters",
]
