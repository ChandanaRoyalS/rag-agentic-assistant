"""Embeddings from a model hosted by Pinecone (Pinecone Inference).

Uses the same Pinecone API key as the vector store, so no second account is
needed. Facts about ``llama-text-embed-v2`` from Pinecone's model page and rate
limit reference, checked 2026-11-11: vectors of 1,024 values by default (384,
512, 768 and 2,048 can be requested), at most 2,048 tokens per input and 96
inputs per request, and ``input_type`` must say whether a text is a stored
passage or a search query. The free Starter plan allows 5,000,000 embedding
tokens a month per model, and 250,000 passage tokens or 50,000 query tokens a
minute.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from typing import Any

from rag_assistant.embeddings.base import EmbeddingError, EmbeddingUsage, backoff_delay
from rag_assistant.ingestion.chunking import count_tokens

#: Default vector length of the hosted models, so an index can be created before the first call.
MODEL_DIMENSIONS: dict[str, int] = {
    "llama-text-embed-v2": 1024,
    "multilingual-e5-large": 1024,
}
MAX_INPUTS_PER_REQUEST = 96
#: Budget per request in estimated tokens, well under the per-minute limit of the free plan.
MAX_ESTIMATED_TOKENS_PER_REQUEST = 100_000


class PineconeEmbedder:
    """Embeds with a Pinecone-hosted model through a client you pass in.

    ``client`` is a ``pinecone.Pinecone`` (built with its own retries switched off,
    because retries are handled here where they are counted and tested) or
    anything with the same ``inference.embed`` method.
    """

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        dimensions: int | None = None,
        batch_size: int = MAX_INPUTS_PER_REQUEST,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        native = MODEL_DIMENSIONS.get(model)
        if dimensions is None and native is None:
            raise EmbeddingError(
                f"The vector length of embedding model {model!r} is not known. "
                "Set embedding.dimensions to the length it returns."
            )
        self.name = model if dimensions is None else f"{model}@{dimensions}"
        self.dimension = dimensions if dimensions is not None else native or 0
        self.usage = EmbeddingUsage()
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._batch_size = min(batch_size, MAX_INPUTS_PER_REQUEST)
        self._max_retries = max_retries
        self._sleep = sleep
        self._jitter = jitter

    # -- batching ----------------------------------------------------------- #

    def _batches(self, texts: Sequence[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        current: list[str] = []
        budget = 0
        for text in texts:
            tokens = count_tokens(text)
            if current and (
                len(current) >= self._batch_size
                or budget + tokens > MAX_ESTIMATED_TOKENS_PER_REQUEST
            ):
                batches.append(current)
                current, budget = [], 0
            current.append(text)
            budget += tokens
        if current:
            batches.append(current)
        return batches

    def request_count(self, texts: Sequence[str]) -> int:
        return len(self._batches(texts))

    # -- calls -------------------------------------------------------------- #

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        if any(not text.strip() for text in texts):
            raise EmbeddingError("Cannot embed an empty text.")
        vectors: list[list[float]] = []
        for batch in self._batches(texts):
            vectors.extend(self._embed_batch(batch, input_type))
        return vectors

    def _embed_batch(self, batch: list[str], input_type: str) -> list[list[float]]:
        import pinecone  # imported here so the offline path never needs the package

        # truncate=NONE: a text over the model's limit is an error, never silently cut.
        parameters: dict[str, Any] = {"input_type": input_type, "truncate": "NONE"}
        if self._dimensions is not None:
            parameters["dimension"] = self._dimensions

        attempt = 0
        while True:
            self.usage.requests += 1
            try:
                response = self._client.inference.embed(
                    model=self._model, inputs=batch, parameters=parameters
                )
                break
            except pinecone.UnauthorizedError as exc:
                raise EmbeddingError(
                    "Pinecone rejected the API key. Check PINECONE_API_KEY in .env."
                ) from exc
            except pinecone.NotFoundError as exc:
                raise EmbeddingError(
                    f"Pinecone has no embedding model {self._model!r} available to this "
                    "project. Check embedding.model."
                ) from exc
            except (
                pinecone.RateLimitError,
                pinecone.ServiceError,
                pinecone.PineconeConnectionError,
                pinecone.PineconeTimeoutError,
            ) as exc:
                if attempt >= self._max_retries:
                    hint = (
                        " The free plan limits embedding tokens per minute and per month; "
                        "wait, or check usage in the Pinecone console."
                        if isinstance(exc, pinecone.RateLimitError)
                        else ""
                    )
                    raise EmbeddingError(
                        f"Pinecone embeddings still failing after {attempt + 1} attempts: "
                        f"{type(exc).__name__}.{hint}"
                    ) from exc
                self.usage.retries += 1
                retry_after = getattr(exc, "retry_after", None)
                self._sleep(backoff_delay(attempt, retry_after, self._jitter()))
                attempt += 1
            except pinecone.ApiError as exc:  # bad request, forbidden, payload too large, ...
                raise EmbeddingError(
                    f"Pinecone refused the embedding request ({exc.status_code}): {exc.message}"
                ) from exc
            except pinecone.PineconeError as exc:
                raise EmbeddingError(f"Pinecone could not embed: {exc}") from exc

        vectors = [list(item.values) for item in response.data]
        if len(vectors) != len(batch):
            raise EmbeddingError(
                f"Pinecone returned {len(vectors)} embeddings for {len(batch)} texts."
            )
        if any(len(vector) != self.dimension for vector in vectors):
            raise EmbeddingError(
                f"Pinecone returned vectors of length {len(vectors[0])}; expected "
                f"{self.dimension}. Set embedding.dimensions to match the model."
            )
        self.usage.texts += len(batch)
        usage = getattr(response, "usage", None)
        self.usage.tokens += int(getattr(usage, "total_tokens", 0) or 0)
        return vectors
