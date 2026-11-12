"""Embedders: one interface; offline, Pinecone-hosted and OpenAI implementations."""

from rag_assistant.embeddings.base import Embedder, EmbeddingError, EmbeddingUsage
from rag_assistant.embeddings.factory import build_embedder
from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.embeddings.openai_embedder import OpenAIEmbedder
from rag_assistant.embeddings.pinecone_embedder import PineconeEmbedder

__all__ = [
    "Embedder",
    "EmbeddingError",
    "EmbeddingUsage",
    "HashingEmbedder",
    "OpenAIEmbedder",
    "PineconeEmbedder",
    "build_embedder",
]
