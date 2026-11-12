"""Embedders: one interface, an offline implementation and an OpenAI one."""

from rag_assistant.embeddings.base import Embedder, EmbeddingError, EmbeddingUsage
from rag_assistant.embeddings.factory import build_embedder
from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.embeddings.openai_embedder import OpenAIEmbedder

__all__ = [
    "Embedder",
    "EmbeddingError",
    "EmbeddingUsage",
    "HashingEmbedder",
    "OpenAIEmbedder",
    "build_embedder",
]
