"""Build the embedder the settings select."""

from __future__ import annotations

from rag_assistant.config import AppConfig
from rag_assistant.embeddings.base import Embedder, EmbeddingError
from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.embeddings.openai_embedder import OpenAIEmbedder

_REQUEST_TIMEOUT_SECONDS = 60.0


def build_embedder(config: AppConfig) -> Embedder:
    settings = config.settings.embedding
    if settings.provider == "mock":
        return HashingEmbedder(settings.dimensions or 512)

    key = config.secrets.openai_api_key
    if key is None:
        raise EmbeddingError("OPENAI_API_KEY is not set. Add it to .env (see .env.example).")
    import openai  # imported here so the offline path never needs the package

    client = openai.OpenAI(
        api_key=key.get_secret_value(),
        max_retries=0,  # OpenAIEmbedder retries itself, and counts the attempts
        timeout=_REQUEST_TIMEOUT_SECONDS,
    )
    return OpenAIEmbedder(
        client,
        model=settings.model,
        dimensions=settings.dimensions,
        batch_size=settings.batch_size,
        max_retries=settings.max_retries,
    )
