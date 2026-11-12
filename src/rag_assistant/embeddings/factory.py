"""Build the embedder the settings select."""

from __future__ import annotations

from rag_assistant.config import AppConfig
from rag_assistant.embeddings.base import Embedder, EmbeddingError
from rag_assistant.embeddings.hashing import HashingEmbedder
from rag_assistant.embeddings.openai_embedder import OpenAIEmbedder
from rag_assistant.embeddings.pinecone_embedder import PineconeEmbedder

#: The model used when ``embedding.model`` is left empty.
DEFAULT_MODELS: dict[str, str] = {
    "pinecone": "llama-text-embed-v2",
    "openai": "text-embedding-3-small",
}
_REQUEST_TIMEOUT_SECONDS = 60.0


def embedding_model(config: AppConfig) -> str:
    """The embedding model in effect: the configured one, or the provider's default."""
    settings = config.settings.embedding
    return settings.model or DEFAULT_MODELS.get(settings.provider, "hashing-v1")


def build_embedder(config: AppConfig) -> Embedder:
    settings = config.settings.embedding
    if settings.provider == "mock":
        return HashingEmbedder(settings.dimensions or 512)

    if settings.provider == "pinecone":
        pinecone_key = config.secrets.pinecone_api_key
        if pinecone_key is None:
            raise EmbeddingError("PINECONE_API_KEY is not set. Add it to .env (see .env.example).")
        import pinecone  # imported here so the offline path never needs the package

        return PineconeEmbedder(
            pinecone.Pinecone(
                api_key=pinecone_key.get_secret_value(),
                source_tag="rag-agentic-assistant",
                timeout=_REQUEST_TIMEOUT_SECONDS,
                # PineconeEmbedder retries itself, and counts the attempts.
                retry_config=pinecone.RetryConfig(max_retries=0),
            ),
            model=embedding_model(config),
            dimensions=settings.dimensions,
            batch_size=settings.batch_size,
            max_retries=settings.max_retries,
        )

    openai_key = config.secrets.openai_api_key
    if openai_key is None:
        raise EmbeddingError("OPENAI_API_KEY is not set. Add it to .env (see .env.example).")
    import openai  # imported here so the offline path never needs the package

    return OpenAIEmbedder(
        openai.OpenAI(
            api_key=openai_key.get_secret_value(),
            max_retries=0,  # OpenAIEmbedder retries itself, and counts the attempts
            timeout=_REQUEST_TIMEOUT_SECONDS,
        ),
        model=embedding_model(config),
        dimensions=settings.dimensions,
        batch_size=settings.batch_size,
        max_retries=settings.max_retries,
    )
