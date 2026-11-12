"""Build the vector store the settings select."""

from __future__ import annotations

from pathlib import Path

from rag_assistant.config import AppConfig
from rag_assistant.vectorstores.base import VectorStore, VectorStoreError
from rag_assistant.vectorstores.local import LocalVectorStore
from rag_assistant.vectorstores.pinecone_store import PineconeVectorStore


def local_index_path(config: AppConfig) -> Path:
    settings = config.settings.vector_store
    index_dir = config.resolve(config.settings.paths.index)
    return index_dir / settings.index_name / f"{settings.namespace}.jsonl"


def build_vector_store(config: AppConfig, *, dimension: int) -> VectorStore:
    """The configured store, for vectors of length ``dimension``."""
    settings = config.settings.vector_store
    if settings.provider == "local":
        return LocalVectorStore(local_index_path(config), dimension=dimension)

    key = config.secrets.pinecone_api_key
    if key is None:
        raise VectorStoreError("PINECONE_API_KEY is not set. Add it to .env (see .env.example).")
    import pinecone  # imported here so the offline path never needs the package

    client = pinecone.Pinecone(api_key=key.get_secret_value(), source_tag="rag-agentic-assistant")
    return PineconeVectorStore(
        client,
        index_name=settings.index_name,
        namespace=settings.namespace,
        dimension=dimension,
        cloud=settings.cloud,
        region=settings.region,
    )
