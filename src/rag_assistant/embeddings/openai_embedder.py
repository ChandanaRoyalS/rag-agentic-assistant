"""OpenAI embeddings: batched, with retry and backoff.

Limits of the embeddings endpoint, from the OpenAI SDK reference (checked
2026-11-11 against ``openai`` 3.49.0): at most 2,048 inputs per request, 8,192
tokens per input, and 300,000 tokens across all inputs of one request.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from typing import Any

from rag_assistant.embeddings.base import EmbeddingError, EmbeddingUsage
from rag_assistant.ingestion.chunking import count_tokens

#: Native vector length of known models, so an index can be created before the first call.
MODEL_DIMENSIONS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
MAX_INPUTS_PER_REQUEST = 2048
#: Budget per request in *estimated* tokens. The service allows 300,000 real tokens;
#: the margin covers the difference between the estimate and the real tokenizer.
MAX_ESTIMATED_TOKENS_PER_REQUEST = 100_000
_MAX_DELAY_SECONDS = 60.0


class OpenAIEmbedder:
    """Embeds with an OpenAI embedding model through a client you pass in.

    ``client`` is an ``openai.OpenAI`` (built with ``max_retries=0``, because retries
    are handled here where they are counted and tested) or anything with the same
    ``embeddings.create`` method.
    """

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        dimensions: int | None = None,
        batch_size: int = 128,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        if not 1 <= batch_size <= MAX_INPUTS_PER_REQUEST:
            raise ValueError(f"batch_size must be between 1 and {MAX_INPUTS_PER_REQUEST}")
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
        self._batch_size = batch_size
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
        if any(not text.strip() for text in texts):
            raise EmbeddingError("Cannot embed an empty text.")
        vectors: list[list[float]] = []
        for batch in self._batches(texts):
            vectors.extend(self._embed_batch(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        import openai  # imported here so the offline path never needs the package

        request: dict[str, Any] = {"model": self._model, "input": batch, "encoding_format": "float"}
        if self._dimensions is not None:
            request["dimensions"] = self._dimensions

        attempt = 0
        while True:
            self.usage.requests += 1
            try:
                response = self._client.embeddings.create(**request)
                break
            except openai.AuthenticationError as exc:
                raise EmbeddingError(
                    "OpenAI rejected the API key. Check OPENAI_API_KEY in .env."
                ) from exc
            except (
                openai.RateLimitError,
                openai.APIConnectionError,  # includes timeouts
                openai.InternalServerError,
            ) as exc:
                if getattr(exc, "code", None) == "insufficient_quota":
                    raise EmbeddingError(
                        "OpenAI reports that this account has no remaining quota. "
                        "Add credit or a payment method, then run the command again."
                    ) from exc
                if attempt >= self._max_retries:
                    raise EmbeddingError(
                        f"OpenAI embeddings still failing after {attempt + 1} attempts: "
                        f"{type(exc).__name__}"
                    ) from exc
                self.usage.retries += 1
                self._sleep(self._delay(attempt, exc))
                attempt += 1
            except openai.APIStatusError as exc:  # bad request, not found, permission, ...
                raise EmbeddingError(
                    f"OpenAI refused the embedding request ({exc.status_code}): {exc.message}"
                ) from exc

        ordered = sorted(response.data, key=lambda item: item.index)
        vectors = [list(item.embedding) for item in ordered]
        if len(vectors) != len(batch):
            raise EmbeddingError(
                f"OpenAI returned {len(vectors)} embeddings for {len(batch)} texts."
            )
        if any(len(vector) != self.dimension for vector in vectors):
            raise EmbeddingError(
                f"OpenAI returned vectors of length {len(vectors[0])}; expected "
                f"{self.dimension}. Set embedding.dimensions to match the model."
            )
        self.usage.texts += len(batch)
        usage = getattr(response, "usage", None)
        self.usage.tokens += int(getattr(usage, "total_tokens", 0) or 0)
        return vectors

    def _delay(self, attempt: int, exc: Exception) -> float:
        """Seconds to wait: the server's Retry-After if sent, else 1, 2, 4, ... with jitter."""
        headers = getattr(getattr(exc, "response", None), "headers", None)
        retry_after = headers.get("retry-after") if headers is not None else None
        if retry_after is not None:
            try:
                return min(max(float(retry_after), 0.0), _MAX_DELAY_SECONDS)
            except ValueError:
                pass
        backoff = min(float(2**attempt), _MAX_DELAY_SECONDS)
        return backoff * (0.5 + self._jitter() / 2)  # between half and all of the backoff
