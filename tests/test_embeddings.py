"""The offline hashing embedder and the OpenAI embedder (driven by a scripted client)."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from rag_assistant.config import load_config
from rag_assistant.embeddings import (
    EmbeddingError,
    HashingEmbedder,
    OpenAIEmbedder,
    PineconeEmbedder,
    build_embedder,
)
from rag_assistant.embeddings.base import backoff_delay
from rag_assistant.embeddings.openai_embedder import MAX_ESTIMATED_TOKENS_PER_REQUEST
from rag_assistant.ingestion.chunking import count_tokens


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))  # both are unit length


# --------------------------------------------------------------------------- #
# Hashing embedder
# --------------------------------------------------------------------------- #


def test_hashing_vectors_have_the_requested_length_and_unit_norm() -> None:
    embedder = HashingEmbedder(64)

    [vector] = embedder.embed_documents(["Refunds are issued within 14 days of purchase."])

    assert embedder.dimension == len(vector) == 64
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_hashing_is_deterministic_across_instances() -> None:
    text = "Reset your password from the sign-in page."

    assert HashingEmbedder().embed_query(text) == HashingEmbedder().embed_query(text)


def test_hashing_vector_is_the_same_on_every_platform() -> None:
    """Pins the exact output, so a Mac, a Linux runner and CI agree on stored vectors."""
    vector = HashingEmbedder(32).embed_query("Refunds are issued within 14 days.")

    digest = hashlib.sha256(json.dumps([round(v, 6) for v in vector]).encode()).hexdigest()
    assert digest[:16] == "77e89b13fe6fe492"


def test_texts_that_share_words_are_closer_than_texts_that_do_not() -> None:
    embedder = HashingEmbedder()
    question = embedder.embed_query("How long do I have to ask for a refund?")
    refund, sso = embedder.embed_documents(
        [
            "You can ask for a refund within 30 days of the first payment.",
            "Single sign-on is configured from the security settings page.",
        ]
    )

    assert cosine(question, refund) > cosine(question, sso) + 0.1


def test_hashing_ignores_case_plurals_and_common_words() -> None:
    embedder = HashingEmbedder()

    assert embedder.embed_query("The refunds") == embedder.embed_query("refund")


def test_hashing_an_empty_text_gives_a_zero_vector() -> None:
    assert HashingEmbedder(16).embed_query("") == [0.0] * 16


def test_hashing_counts_texts_and_makes_no_requests() -> None:
    embedder = HashingEmbedder()

    embedder.embed_documents(["one", "two", "three"])
    embedder.embed_documents([])

    assert (embedder.usage.texts, embedder.usage.requests, embedder.usage.tokens) == (3, 0, 0)
    assert embedder.request_count(["one", "two"]) == 0


def test_hashing_rejects_a_uselessly_small_dimension() -> None:
    with pytest.raises(ValueError, match="at least 8"):
        HashingEmbedder(4)


# --------------------------------------------------------------------------- #
# OpenAI embedder
# --------------------------------------------------------------------------- #

REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/embeddings")


def status_error(kind: type[openai.APIStatusError], status: int, **headers: str) -> Exception:
    response = httpx2.Response(status, request=REQUEST, headers=headers)
    return kind("simulated", response=response, body=None)


class ScriptedClient:
    """Stands in for ``openai.OpenAI``: raises the scripted errors, then answers."""

    def __init__(self, *failures: Exception, dimension: int = 1536, shuffle: bool = False) -> None:
        self.embeddings = self
        self.calls: list[dict[str, Any]] = []
        self._failures = list(failures)
        self._dimension = dimension
        self._shuffle = shuffle

    def create(self, **request: Any) -> Any:
        self.calls.append(request)
        if self._failures:
            raise self._failures.pop(0)
        size = request.get("dimensions", self._dimension)
        data = [
            SimpleNamespace(index=i, embedding=[float(len(text))] + [0.0] * (size - 1))
            for i, text in enumerate(request["input"])
        ]
        if self._shuffle:
            data.reverse()
        tokens = sum(count_tokens(text) for text in request["input"])
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=tokens))


def embedder_for(client: ScriptedClient, **options: Any) -> tuple[OpenAIEmbedder, list[float]]:
    sleeps: list[float] = []
    options.setdefault("model", "text-embedding-3-small")
    embedder = OpenAIEmbedder(client, sleep=sleeps.append, jitter=lambda: 1.0, **options)
    return embedder, sleeps


def test_openai_texts_are_sent_in_batches_and_come_back_in_order() -> None:
    client = ScriptedClient(shuffle=True)
    embedder, _ = embedder_for(client, batch_size=2)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]

    vectors = embedder.embed_documents(texts)

    assert [call["input"] for call in client.calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert [vector[0] for vector in vectors] == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert all(call["model"] == "text-embedding-3-small" for call in client.calls)
    assert all(call["encoding_format"] == "float" for call in client.calls)
    assert all("dimensions" not in call for call in client.calls)
    assert (embedder.usage.requests, embedder.usage.texts, embedder.usage.retries) == (3, 5, 0)
    assert embedder.usage.tokens == sum(count_tokens(text) for text in texts)
    assert embedder.request_count(texts) == 3


def test_openai_known_models_report_their_vector_length() -> None:
    small, _ = embedder_for(ScriptedClient())
    large, _ = embedder_for(ScriptedClient(), model="text-embedding-3-large")

    assert (small.name, small.dimension) == ("text-embedding-3-small", 1536)
    assert (large.name, large.dimension) == ("text-embedding-3-large", 3072)


def test_openai_shortened_vectors_are_requested_and_named() -> None:
    client = ScriptedClient()
    embedder, _ = embedder_for(client, dimensions=256)

    [vector] = embedder.embed_documents(["hello"])

    assert client.calls[0]["dimensions"] == 256
    assert len(vector) == embedder.dimension == 256
    assert embedder.name == "text-embedding-3-small@256"  # a different name: other fingerprints


def test_openai_unknown_model_needs_an_explicit_length() -> None:
    with pytest.raises(EmbeddingError, match=r"Set embedding\.dimensions"):
        embedder_for(ScriptedClient(), model="some-future-model")

    embedder, _ = embedder_for(ScriptedClient(), model="some-future-model", dimensions=64)
    assert embedder.dimension == 64


def test_openai_one_request_stays_under_the_token_budget() -> None:
    long_text = "word " * 30_000  # about 30,000 estimated tokens each
    assert count_tokens(long_text) * 4 > MAX_ESTIMATED_TOKENS_PER_REQUEST
    client = ScriptedClient()
    embedder, _ = embedder_for(client, batch_size=100)

    embedder.embed_documents([long_text] * 7)

    assert [len(call["input"]) for call in client.calls] == [3, 3, 1]


def test_openai_retries_with_growing_waits_then_succeeds() -> None:
    client = ScriptedClient(
        status_error(openai.RateLimitError, 429),
        openai.APITimeoutError(request=REQUEST),
        status_error(openai.InternalServerError, 503),
    )
    embedder, sleeps = embedder_for(client)

    vectors = embedder.embed_documents(["hello"])

    assert len(vectors) == 1
    assert len(client.calls) == 4
    assert sleeps == [1.0, 2.0, 4.0]  # doubling; the test fixes jitter at its maximum
    assert (embedder.usage.requests, embedder.usage.retries, embedder.usage.texts) == (4, 3, 1)


def test_openai_backoff_is_jittered_between_half_and_all_of_the_step() -> None:
    sleeps: list[float] = []
    client = ScriptedClient(status_error(openai.RateLimitError, 429))
    embedder = OpenAIEmbedder(
        client, model="text-embedding-3-small", sleep=sleeps.append, jitter=lambda: 0.0
    )

    embedder.embed_documents(["hello"])

    assert sleeps == [0.5]


def test_openai_waits_as_long_as_the_server_asks_within_a_cap() -> None:
    client = ScriptedClient(
        status_error(openai.RateLimitError, 429, **{"retry-after": "7"}),
        status_error(openai.RateLimitError, 429, **{"retry-after": "3600"}),
    )
    embedder, sleeps = embedder_for(client)

    embedder.embed_documents(["hello"])

    assert sleeps == [7.0, 60.0]


def test_openai_gives_up_after_the_configured_retries() -> None:
    client = ScriptedClient(*[status_error(openai.RateLimitError, 429) for _ in range(10)])
    embedder, sleeps = embedder_for(client, max_retries=2)

    with pytest.raises(EmbeddingError, match="still failing after 3 attempts: RateLimitError"):
        embedder.embed_documents(["hello"])

    assert len(client.calls) == 3
    assert len(sleeps) == 2


@pytest.mark.parametrize(
    "failure, message",
    [
        (status_error(openai.AuthenticationError, 401), "rejected the API key"),
        (status_error(openai.BadRequestError, 400), r"refused the embedding request \(400\)"),
        (status_error(openai.NotFoundError, 404), r"refused the embedding request \(404\)"),
    ],
)
def test_openai_errors_that_retrying_cannot_fix_fail_at_once(
    failure: Exception, message: str
) -> None:
    client = ScriptedClient(failure)
    embedder, sleeps = embedder_for(client)

    with pytest.raises(EmbeddingError, match=message):
        embedder.embed_documents(["hello"])

    assert len(client.calls) == 1
    assert sleeps == []


def test_openai_an_account_without_quota_is_not_retried() -> None:
    failure = status_error(openai.RateLimitError, 429)
    failure.code = "insufficient_quota"  # type: ignore[attr-defined]
    client = ScriptedClient(failure)
    embedder, sleeps = embedder_for(client)

    with pytest.raises(EmbeddingError, match="no remaining quota"):
        embedder.embed_documents(["hello"])

    assert len(client.calls) == 1
    assert sleeps == []


def test_openai_error_messages_never_contain_the_key() -> None:
    client = ScriptedClient(status_error(openai.AuthenticationError, 401))
    embedder, _ = embedder_for(client)

    with pytest.raises(EmbeddingError) as error:
        embedder.embed_documents(["hello"])

    assert "sk-" not in str(error.value)


def test_openai_a_response_of_the_wrong_shape_is_an_error() -> None:
    wrong_length, _ = embedder_for(ScriptedClient(dimension=8))
    with pytest.raises(EmbeddingError, match="vectors of length 8; expected 1536"):
        wrong_length.embed_documents(["hello"])

    class Short(ScriptedClient):
        def create(self, **request: Any) -> Any:
            response = super().create(**request)
            response.data = response.data[:1]
            return response

    too_few, _ = embedder_for(Short())
    with pytest.raises(EmbeddingError, match="returned 1 embeddings for 2 texts"):
        too_few.embed_documents(["a", "b"])


def test_openai_refuses_an_empty_text_before_calling_the_service() -> None:
    client = ScriptedClient()
    embedder, _ = embedder_for(client)

    with pytest.raises(EmbeddingError, match="empty text"):
        embedder.embed_documents(["fine", "   "])

    assert client.calls == []


def test_the_installed_openai_sdk_still_has_the_call_this_project_uses() -> None:
    """Fails if an SDK upgrade renames what the embedder relies on."""
    client = openai.OpenAI(api_key="not-a-real-key", max_retries=0)
    parameters = inspect.signature(client.embeddings.create).parameters

    assert {"model", "input", "dimensions", "encoding_format"} <= set(parameters)
    assert client.max_retries == 0
    assert issubclass(openai.APITimeoutError, openai.APIConnectionError)
    for name in ("RateLimitError", "InternalServerError", "AuthenticationError"):
        assert issubclass(getattr(openai, name), openai.APIStatusError)


# --------------------------------------------------------------------------- #
# Choosing the embedder from settings
# --------------------------------------------------------------------------- #


def test_the_default_embedder_is_offline(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={}, read_dotenv=False)

    embedder = build_embedder(config)

    assert isinstance(embedder, HashingEmbedder)
    assert embedder.dimension == 512


def test_the_offline_embedder_honors_a_configured_length(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={"RAG_EMBEDDING__DIMENSIONS": "64"}, read_dotenv=False)

    assert build_embedder(config).dimension == 64


def test_openai_embedder_needs_a_key(tmp_path: Path) -> None:
    config = load_config(
        root=tmp_path, env={"RAG_EMBEDDING__PROVIDER": "openai"}, read_dotenv=False
    )

    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY is not set"):
        build_embedder(config)


def test_openai_embedder_is_built_from_settings_without_any_network_call(tmp_path: Path) -> None:
    env = {
        "RAG_EMBEDDING__PROVIDER": "openai",
        "RAG_EMBEDDING__BATCH_SIZE": "16",
        "RAG_EMBEDDING__MAX_RETRIES": "1",
        "OPENAI_API_KEY": "test-openai-key",
    }
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    embedder = build_embedder(config)

    assert isinstance(embedder, OpenAIEmbedder)
    assert (embedder.name, embedder.dimension) == ("text-embedding-3-small", 1536)
    assert embedder.request_count(["x"] * 40) == 3
    assert embedder.usage.requests == 0


@pytest.mark.parametrize(
    "name, value",
    [
        ("RAG_EMBEDDING__BATCH_SIZE", "0"),
        ("RAG_EMBEDDING__BATCH_SIZE", "5000"),
        ("RAG_EMBEDDING__DIMENSIONS", "2"),
        ("RAG_EMBEDDING__MAX_RETRIES", "-1"),
        ("RAG_VECTOR_STORE__INDEX_NAME", "Has Capitals"),
        ("RAG_VECTOR_STORE__NAMESPACE", "has/slash"),
        ("RAG_VECTOR_STORE__CLOUD", "moon"),
    ],
)
def test_invalid_embedding_and_index_settings_are_rejected(
    tmp_path: Path, name: str, value: str
) -> None:
    from rag_assistant.config import ConfigError

    with pytest.raises(ConfigError):
        load_config(root=tmp_path, env={name: value}, read_dotenv=False)


# --------------------------------------------------------------------------- #
# The real OpenAI SDK against a local stand-in for the service
# --------------------------------------------------------------------------- #


def real_client_embedder(simulator: Any, **options: Any) -> tuple[OpenAIEmbedder, list[float]]:
    client = openai.OpenAI(
        api_key="test-openai-key", base_url=simulator.base_url, max_retries=0, timeout=10
    )
    return embedder_for(client, **options)  # type: ignore[arg-type]


def test_real_sdk_sends_the_expected_request_and_parses_the_reply(openai_simulator: Any) -> None:
    embedder, _ = real_client_embedder(openai_simulator, batch_size=2)

    vectors = embedder.embed_documents(["a refund", "the shipping policy", "opening hours"])

    assert [len(v) for v in vectors] == [1536, 1536, 1536]
    assert vectors[0] == HashingEmbedder(1536).embed_query("a refund")  # order preserved
    assert openai_simulator.requests[0][:2] == ("POST", "/v1/embeddings")
    assert openai_simulator.calls("/embeddings") == [
        {
            "model": "text-embedding-3-small",
            "input": ["a refund", "the shipping policy"],
            "encoding_format": "float",
        },
        {"model": "text-embedding-3-small", "input": ["opening hours"], "encoding_format": "float"},
    ]
    assert openai_simulator.headers[0]["authorization"] == "Bearer test-openai-key"
    assert embedder.usage.tokens == sum(
        count_tokens(t) for t in ("a refund", "the shipping policy", "opening hours")
    )


def test_real_sdk_asks_for_shortened_vectors(openai_simulator: Any) -> None:
    embedder, _ = real_client_embedder(openai_simulator, dimensions=256)

    [vector] = embedder.embed_documents(["hello there"])

    assert len(vector) == 256
    assert openai_simulator.calls("/embeddings")[0]["dimensions"] == 256


def test_real_sdk_errors_are_retried_or_reported_as_designed(openai_simulator: Any) -> None:
    embedder, sleeps = real_client_embedder(openai_simulator)
    openai_simulator.failures = [
        (429, {"retry-after": "3"}, "rate_limit_exceeded"),
        (503, {}, "server_error"),
    ]

    assert len(embedder.embed_documents(["hello"])) == 1
    assert sleeps == [3.0, 2.0]  # the server's wait, then the second backoff step
    assert (embedder.usage.requests, embedder.usage.retries) == (3, 2)

    for failure, message in (
        ((401, {}, "invalid_api_key"), "rejected the API key"),
        ((429, {}, "insufficient_quota"), "no remaining quota"),
        ((400, {}, "invalid_request"), r"refused the embedding request \(400\)"),
    ):
        openai_simulator.failures = [failure]
        before = len(openai_simulator.requests)
        with pytest.raises(EmbeddingError, match=message):
            embedder.embed_documents(["hello"])
        assert len(openai_simulator.requests) == before + 1  # not retried


def test_real_sdk_an_unreachable_service_is_retried_then_reported(loopback_only: None) -> None:
    client = openai.OpenAI(
        api_key="test-openai-key", base_url="http://127.0.0.1:9/v1", max_retries=0, timeout=2
    )
    embedder, sleeps = embedder_for(client, max_retries=1)  # type: ignore[arg-type]

    with pytest.raises(EmbeddingError, match="still failing after 2 attempts: APIConnectionError"):
        embedder.embed_documents(["hello"])

    assert sleeps == [1.0]


# --------------------------------------------------------------------------- #
# Pinecone-hosted embeddings: the real Pinecone SDK against a local stand-in
# --------------------------------------------------------------------------- #


def hosted_embedder(simulator: Any, **options: Any) -> tuple[PineconeEmbedder, list[float]]:
    import pinecone

    client = pinecone.Pinecone(
        api_key="test-pinecone-key",
        host=simulator.url,
        retry_config=pinecone.RetryConfig(max_retries=0),
    )
    sleeps: list[float] = []
    options.setdefault("model", "llama-text-embed-v2")
    embedder = PineconeEmbedder(client, sleep=sleeps.append, jitter=lambda: 1.0, **options)
    return embedder, sleeps


def test_hosted_passages_and_queries_are_sent_with_their_input_type(
    pinecone_simulator: Any,
) -> None:
    embedder, _ = hosted_embedder(pinecone_simulator, batch_size=2)

    vectors = embedder.embed_documents(["a refund", "the shipping policy", "opening hours"])
    query = embedder.embed_query("a refund")

    assert (embedder.name, embedder.dimension) == ("llama-text-embed-v2", 1024)
    assert [len(v) for v in vectors] == [1024, 1024, 1024]
    assert query == vectors[0] == HashingEmbedder(1024).embed_query("a refund")
    passage = {"input_type": "passage", "truncate": "NONE"}
    assert pinecone_simulator.calls("/embed") == [
        {
            "model": "llama-text-embed-v2",
            "inputs": [{"text": "a refund"}, {"text": "the shipping policy"}],
            "parameters": passage,
        },
        {
            "model": "llama-text-embed-v2",
            "inputs": [{"text": "opening hours"}],
            "parameters": passage,
        },
        {
            "model": "llama-text-embed-v2",
            "inputs": [{"text": "a refund"}],
            "parameters": {"input_type": "query", "truncate": "NONE"},
        },
    ]
    assert pinecone_simulator.headers[0]["api-key"] == "test-pinecone-key"
    assert (embedder.usage.requests, embedder.usage.texts, embedder.usage.retries) == (3, 4, 0)
    assert embedder.usage.tokens == sum(
        count_tokens(t) for t in ("a refund", "the shipping policy", "opening hours", "a refund")
    )


def test_hosted_requests_never_exceed_the_service_limit_of_96_inputs(
    pinecone_simulator: Any,
) -> None:
    embedder, _ = hosted_embedder(pinecone_simulator, batch_size=500)
    texts = [f"text number {n}" for n in range(200)]

    vectors = embedder.embed_documents(texts)

    assert len(vectors) == 200
    assert [len(call["inputs"]) for call in pinecone_simulator.calls("/embed")] == [96, 96, 8]
    assert embedder.request_count(texts) == 3


def test_hosted_shortened_vectors_are_requested_and_named(pinecone_simulator: Any) -> None:
    embedder, _ = hosted_embedder(pinecone_simulator, dimensions=384)

    [vector] = embedder.embed_documents(["hello there"])

    assert len(vector) == embedder.dimension == 384
    assert embedder.name == "llama-text-embed-v2@384"
    assert pinecone_simulator.calls("/embed")[0]["parameters"]["dimension"] == 384


def test_hosted_rate_limits_and_server_errors_are_retried_with_backoff(
    pinecone_simulator: Any,
) -> None:
    embedder, sleeps = hosted_embedder(pinecone_simulator)
    pinecone_simulator.embed_failures = [(429, {"retry-after": "3"}), (503, {}), (500, {})]

    assert len(embedder.embed_documents(["hello"])) == 1
    assert sleeps == [3.0, 2.0, 4.0]  # the server's wait, then the doubling steps
    assert (embedder.usage.requests, embedder.usage.retries) == (4, 3)
    assert len(pinecone_simulator.calls("/embed")) == 4  # the SDK added no retries of its own


def test_hosted_gives_up_after_the_configured_retries_and_explains_the_free_limits(
    pinecone_simulator: Any,
) -> None:
    embedder, sleeps = hosted_embedder(pinecone_simulator, max_retries=2)
    pinecone_simulator.embed_failures = [(429, {})] * 10

    with pytest.raises(EmbeddingError) as error:
        embedder.embed_documents(["hello"])

    assert "still failing after 3 attempts: RateLimitError" in str(error.value)
    assert "free plan limits embedding tokens per minute and per month" in str(error.value)
    assert len(pinecone_simulator.calls("/embed")) == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize(
    "status, message",
    [
        (401, "Pinecone rejected the API key"),
        (400, r"refused the embedding request \(400\)"),
        (403, r"refused the embedding request \(403\)"),
    ],
)
def test_hosted_errors_that_retrying_cannot_fix_fail_at_once(
    pinecone_simulator: Any, status: int, message: str
) -> None:
    embedder, sleeps = hosted_embedder(pinecone_simulator)
    pinecone_simulator.embed_failures = [(status, {})]

    with pytest.raises(EmbeddingError, match=message) as error:
        embedder.embed_documents(["hello"])

    assert len(pinecone_simulator.calls("/embed")) == 1
    assert sleeps == []
    assert "test-pinecone-key" not in str(error.value)


def test_hosted_a_text_over_the_model_limit_is_an_error_not_a_silent_cut(
    pinecone_simulator: Any,
) -> None:
    embedder, _ = hosted_embedder(pinecone_simulator)

    with pytest.raises(EmbeddingError, match="exceeds 2048 tokens"):
        embedder.embed_documents(["word " * 2500])


def test_hosted_unknown_models_are_reported(pinecone_simulator: Any) -> None:
    with pytest.raises(EmbeddingError, match=r"Set embedding\.dimensions"):
        hosted_embedder(pinecone_simulator, model="some-future-model")
    embedder, _ = hosted_embedder(pinecone_simulator, model="some-future-model", dimensions=64)

    with pytest.raises(EmbeddingError, match="has no embedding model 'some-future-model'"):
        embedder.embed_documents(["hello"])


def test_hosted_refuses_an_empty_text_before_calling_the_service(pinecone_simulator: Any) -> None:
    embedder, _ = hosted_embedder(pinecone_simulator)

    with pytest.raises(EmbeddingError, match="empty text"):
        embedder.embed_query("  ")

    assert pinecone_simulator.calls("/embed") == []


def test_hosted_embedder_is_built_from_settings_with_the_default_model(tmp_path: Path) -> None:
    env = {"RAG_EMBEDDING__PROVIDER": "pinecone", "PINECONE_API_KEY": "test-pinecone-key"}
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    embedder = build_embedder(config)

    assert isinstance(embedder, PineconeEmbedder)
    assert (embedder.name, embedder.dimension) == ("llama-text-embed-v2", 1024)
    assert embedder.request_count(["x"] * 200) == 3
    assert embedder.usage.requests == 0


def test_hosted_embedder_needs_the_pinecone_key(tmp_path: Path) -> None:
    config = load_config(
        root=tmp_path, env={"RAG_EMBEDDING__PROVIDER": "pinecone"}, read_dotenv=False
    )

    with pytest.raises(EmbeddingError, match="PINECONE_API_KEY is not set"):
        build_embedder(config)


def test_a_configured_model_overrides_the_provider_default(tmp_path: Path) -> None:
    env = {
        "RAG_EMBEDDING__PROVIDER": "openai",
        "RAG_EMBEDDING__MODEL": "text-embedding-3-large",
        "OPENAI_API_KEY": "test-openai-key",
    }
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    assert build_embedder(config).name == "text-embedding-3-large"


# --------------------------------------------------------------------------- #
# Backoff
# --------------------------------------------------------------------------- #


def test_backoff_doubles_is_jittered_and_never_exceeds_a_minute() -> None:
    assert [backoff_delay(n, None, 1.0) for n in range(8)] == [1, 2, 4, 8, 16, 32, 60, 60]
    assert backoff_delay(2, None, 0.0) == 2.0  # half of the 4-second step
    assert backoff_delay(0, 7.0, 1.0) == 7.0  # the server's wait wins
    assert backoff_delay(0, 3600.0, 1.0) == 60.0
    assert backoff_delay(0, -5.0, 1.0) == 0.0
