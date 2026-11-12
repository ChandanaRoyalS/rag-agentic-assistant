"""Answer models: the offline one, and Claude through a scripted client and the real SDK."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2
import pytest

from rag_assistant.config import load_config
from rag_assistant.llm import (
    ClaudeModel,
    ExtractiveModel,
    LLMError,
    Message,
    answer_model,
    build_chat_model,
)
from rag_assistant.rag import INSUFFICIENT

REQUEST = """<sources>
<source id="1" title="Shipping times" section="Standard" status="current">
Standard
Standard orders ship within two working days. Express orders ship the same day.
</source>
<source id="2" title="Parcel returns" section="Window" status="current">
Window
Items can be returned within 30 days of delivery.
How do I start a return?
Use the prepaid label in the box.
- Opened software cannot be returned.
</source>
</sources>
<question>
{question}
</question>"""


def ask(model: Any, question: str) -> str:
    completion = model.complete("You answer.", [Message("user", REQUEST.format(question=question))])
    return str(completion.text)


# --------------------------------------------------------------------------- #
# Offline model
# --------------------------------------------------------------------------- #


def test_offline_model_quotes_the_best_matching_statement_with_its_source_number() -> None:
    assert ask(ExtractiveModel(), "Within how many days can items be returned?") == (
        "Items can be returned within 30 days of delivery [2]."
    )


def test_offline_model_uses_the_heading_a_statement_sits_under() -> None:
    """The question's words are in the heading; the answer is the statement below it."""
    assert ask(ExtractiveModel(), "How do I start a return?") == (
        "Use the prepaid label in the box [2]."
    )


def test_offline_model_never_answers_with_a_question_or_a_bare_heading() -> None:
    reply = ask(ExtractiveModel(), "How do I start a return?")

    assert "?" not in reply
    assert not reply.startswith("Window")


def test_offline_model_drops_list_bullets_from_what_it_quotes() -> None:
    assert ask(ExtractiveModel(), "Can opened software be returned?") == (
        "Opened software cannot be returned [2]."
    )


def test_offline_model_says_insufficient_when_nothing_shares_enough_words() -> None:
    assert ask(ExtractiveModel(), "Do you offer gift wrapping?") == INSUFFICIENT
    assert ask(ExtractiveModel(), "") == INSUFFICIENT


def test_offline_model_cites_two_sources_only_when_they_match_equally() -> None:
    request = (
        '<sources>\n<source id="1">\nRefunds in the United States take 30 days.\n</source>\n'
        '<source id="2">\nRefunds in the European Union take 14 days.\n</source>\n'
        '<source id="3">\nShipping takes two days.\n</source>\n</sources>\n'
        "<question>\nHow many days do refunds take?\n</question>"
    )

    reply = ExtractiveModel().complete("", [Message("user", request)]).text

    assert reply == (
        "Refunds in the United States take 30 days [1]. "
        "Refunds in the European Union take 14 days [2]."
    )


def test_offline_model_is_deterministic_and_counts_its_usage() -> None:
    model = ExtractiveModel()

    first = ask(model, "Within how many days can items be returned?")
    second = ask(model, "Within how many days can items be returned?")

    assert first == second
    assert model.name == "extractive-v1"
    assert model.usage.requests == 2
    assert model.usage.input_tokens > model.usage.output_tokens > 0


def test_offline_model_reads_only_the_last_message() -> None:
    earlier = Message(
        "user", REQUEST.format(question="Within how many days can items be returned?")
    )
    example = Message("assistant", "Items can be returned within 30 days of delivery [2].")
    last = Message("user", REQUEST.format(question="Do you offer gift wrapping?"))

    assert ExtractiveModel().complete("", [earlier, example, last]).text == INSUFFICIENT


# --------------------------------------------------------------------------- #
# Claude, with a scripted client
# --------------------------------------------------------------------------- #

API_REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(kind: type[anthropic.APIStatusError], status: int, **headers: str) -> Exception:
    response = httpx2.Response(status, request=API_REQUEST, headers=headers)
    return kind("simulated", response=response, body=None)


def reply(text: str, *, stop_reason: str = "end_turn", thinking: bool = True) -> Any:
    blocks = [SimpleNamespace(type="thinking", thinking="private")] if thinking else []
    blocks.append(SimpleNamespace(type="text", text=text))
    return SimpleNamespace(
        content=blocks,
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=120, output_tokens=30),
    )


class ScriptedClient:
    """Stands in for ``anthropic.Anthropic``: plays back errors and replies in order."""

    def __init__(self, *script: Any) -> None:
        self.messages = self
        self.calls: list[dict[str, Any]] = []
        self._script = list(script) or [reply("Fine [1].")]

    def create(self, **request: Any) -> Any:
        self.calls.append(request)
        item = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        if isinstance(item, Exception):
            raise item
        return item


def claude(client: ScriptedClient, **options: Any) -> tuple[ClaudeModel, list[float]]:
    sleeps: list[float] = []
    options.setdefault("model", "claude-haiku-5-5")
    return ClaudeModel(client, sleep=sleeps.append, jitter=lambda: 1.0, **options), sleeps


TURNS = [Message("user", "example"), Message("assistant", "reply [1]."), Message("user", "real")]


def test_claude_request_carries_system_turns_and_limits_but_no_sampling_parameters() -> None:
    client = ScriptedClient()
    model, _ = claude(client, max_output_tokens=900)

    model.complete("You answer from sources.", TURNS)

    assert client.calls == [
        {
            "model": "claude-haiku-5-5",
            "max_tokens": 900,
            "system": "You answer from sources.",
            "messages": [
                {"role": "user", "content": "example"},
                {"role": "assistant", "content": "reply [1]."},
                {"role": "user", "content": "real"},
            ],
        }
    ]
    for rejected in ("temperature", "top_p", "top_k"):  # Claude Haiku 5.5 refuses these
        assert rejected not in client.calls[0]


def test_claude_effort_is_sent_only_when_configured() -> None:
    client = ScriptedClient()
    model, _ = claude(client, effort="low")

    model.complete("s", TURNS)

    assert client.calls[0]["output_config"] == {"effort": "low"}


def test_claude_reply_is_its_text_blocks_without_the_thinking() -> None:
    blocks = SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking="private reasoning"),
            SimpleNamespace(type="text", text="  Refunds take 14 days [1]."),
            SimpleNamespace(type="text", text=" They go to the card [2].\n"),
        ],
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=200, output_tokens=40),
    )
    model, _ = claude(ScriptedClient(blocks))

    completion = model.complete("s", TURNS)

    assert completion.text == "Refunds take 14 days [1]. They go to the card [2]."
    assert "private" not in completion.text
    assert (completion.stop_reason, completion.input_tokens, completion.output_tokens) == (
        "end_turn",
        200,
        40,
    )


def test_claude_usage_adds_up_across_calls() -> None:
    model, _ = claude(ScriptedClient())

    model.complete("s", TURNS)
    model.complete("s", TURNS)

    usage = model.usage
    assert (usage.requests, usage.input_tokens, usage.output_tokens, usage.retries) == (
        2,
        240,
        60,
        0,
    )


@pytest.mark.parametrize("stop_reason", ["max_tokens", "refusal"])
def test_claude_passes_the_stop_reason_through(stop_reason: str) -> None:
    model, _ = claude(ScriptedClient(reply("", stop_reason=stop_reason)))

    assert model.complete("s", TURNS).stop_reason == stop_reason


def test_claude_retries_rate_limits_timeouts_and_overload_with_backoff() -> None:
    client = ScriptedClient(
        status_error(anthropic.RateLimitError, 429),
        anthropic.APITimeoutError(request=API_REQUEST),
        status_error(anthropic.OverloadedError, 529),
        status_error(anthropic.InternalServerError, 500),
        reply("Done [1]."),
    )
    model, sleeps = claude(client)

    assert model.complete("s", TURNS).text == "Done [1]."
    assert len(client.calls) == 5
    assert sleeps == [1.0, 2.0, 4.0, 8.0]
    assert (model.usage.requests, model.usage.retries) == (5, 4)


def test_claude_waits_as_long_as_the_server_asks() -> None:
    client = ScriptedClient(
        status_error(anthropic.RateLimitError, 429, **{"retry-after": "7"}), reply("Done [1].")
    )
    model, sleeps = claude(client)

    model.complete("s", TURNS)

    assert sleeps == [7.0]


def test_claude_gives_up_after_the_configured_retries() -> None:
    client = ScriptedClient(status_error(anthropic.OverloadedError, 529))
    model, sleeps = claude(client, max_retries=2)

    with pytest.raises(LLMError, match="still failing after 3 attempts: OverloadedError"):
        model.complete("s", TURNS)

    assert len(client.calls) == 3
    assert sleeps == [1.0, 2.0]


@pytest.mark.parametrize(
    "failure, message",
    [
        (status_error(anthropic.AuthenticationError, 401), "rejected the key"),
        (status_error(anthropic.EnforcedSpendLimitReachedError, 429), "reached its spend limit"),
        (status_error(anthropic.BadRequestError, 400), r"refused the request \(400\)"),
        (status_error(anthropic.PermissionDeniedError, 403), r"refused the request \(403\)"),
        (status_error(anthropic.NotFoundError, 404), r"refused the request \(404\)"),
    ],
)
def test_claude_errors_that_retrying_cannot_fix_fail_at_once(
    failure: Exception, message: str
) -> None:
    client = ScriptedClient(failure)
    model, sleeps = claude(client)

    with pytest.raises(LLMError, match=message):
        model.complete("s", TURNS)

    assert len(client.calls) == 1
    assert sleeps == []


def test_the_installed_claude_sdk_still_has_the_call_this_project_uses() -> None:
    """Fails if an SDK upgrade renames what the model wrapper relies on."""
    client = anthropic.Anthropic(api_key="not-a-real-key", max_retries=0)
    parameters = inspect.signature(client.messages.create).parameters

    assert {"model", "max_tokens", "system", "messages", "output_config"} <= set(parameters)
    assert client.max_retries == 0
    assert issubclass(anthropic.APITimeoutError, anthropic.APIConnectionError)
    assert issubclass(anthropic.OverloadedError, anthropic.InternalServerError)
    assert issubclass(anthropic.EnforcedSpendLimitReachedError, anthropic.RateLimitError)


# --------------------------------------------------------------------------- #
# Claude, with the real SDK against a local stand-in for the service
# --------------------------------------------------------------------------- #


def real_claude(simulator: Any, **options: Any) -> tuple[ClaudeModel, list[float]]:
    client = anthropic.Anthropic(
        api_key="test-claude-key", base_url=simulator.url, max_retries=0, timeout=10
    )
    return claude(client, **options)  # type: ignore[arg-type]


def test_real_sdk_sends_the_expected_request_and_parses_the_reply(claude_simulator: Any) -> None:
    model, _ = real_claude(claude_simulator, effort="low", max_output_tokens=800)
    question = "Within how many days can items be returned?"

    completion = model.complete("You answer.", [Message("user", REQUEST.format(question=question))])

    assert completion.text == "Items can be returned within 30 days of delivery [2]."
    assert completion.stop_reason == "end_turn"
    assert completion.input_tokens > completion.output_tokens > 0
    [(method, path, body)] = claude_simulator.requests
    assert (method, path) == ("POST", "/v1/messages")
    assert body == {
        "model": "claude-haiku-5-5",
        "max_tokens": 800,
        "system": "You answer.",
        "messages": [{"role": "user", "content": REQUEST.format(question=question)}],
        "output_config": {"effort": "low"},
    }
    assert "test-claude-key" in claude_simulator.headers[0]["authorization"]
    assert claude_simulator.headers[0]["anthropic-version"]


def test_real_sdk_errors_are_retried_or_reported_as_designed(claude_simulator: Any) -> None:
    model, sleeps = real_claude(claude_simulator)
    claude_simulator.failures = [
        (429, {"retry-after": "3"}, "rate_limit_error"),
        (529, {}, "overloaded_error"),
    ]
    claude_simulator.replies = [("Fine [1].", "end_turn")]

    assert model.complete("s", TURNS).text == "Fine [1]."
    assert sleeps == [3.0, 2.0]
    assert (model.usage.requests, model.usage.retries) == (3, 2)
    assert len(claude_simulator.requests) == 3  # the SDK added no retries of its own

    for failure, message in (
        ((401, {}, "authentication_error"), "rejected the key"),
        ((400, {}, "invalid_request_error"), r"refused the request \(400\): simulated 400"),
        ((403, {}, "permission_error"), r"refused the request \(403\)"),
    ):
        claude_simulator.failures = [failure]
        before = len(claude_simulator.requests)
        with pytest.raises(LLMError, match=message) as error:
            model.complete("s", TURNS)
        assert len(claude_simulator.requests) == before + 1  # not retried
        assert "test-claude-key" not in str(error.value)


def test_real_sdk_an_unreachable_service_is_retried_then_reported(loopback_only: None) -> None:
    client = anthropic.Anthropic(
        api_key="test-claude-key", base_url="http://127.0.0.1:9", max_retries=0, timeout=2
    )
    model, sleeps = claude(client, max_retries=1)  # type: ignore[arg-type]

    with pytest.raises(LLMError, match="still failing after 2 attempts: APIConnectionError"):
        model.complete("s", TURNS)

    assert sleeps == [1.0]


# --------------------------------------------------------------------------- #
# Choosing the model from settings
# --------------------------------------------------------------------------- #


def test_the_default_answer_model_is_offline(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={}, read_dotenv=False)

    assert isinstance(build_chat_model(config), ExtractiveModel)
    assert answer_model(config) == "extractive-v1"


def test_claude_needs_a_key(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={"RAG_LLM__PROVIDER": "anthropic"}, read_dotenv=False)

    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY is not set"):
        build_chat_model(config)


def test_claude_is_built_from_settings_without_any_network_call(tmp_path: Path) -> None:
    env = {"RAG_LLM__PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test-claude-key"}
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    model = build_chat_model(config)

    assert isinstance(model, ClaudeModel)
    assert model.name == answer_model(config) == "claude-haiku-5-5"
    assert model.usage.requests == 0
    # The SDK's own retries are off: the wrapper retries, so every attempt is counted.
    assert model._client.max_retries == 0


def test_a_configured_answer_model_overrides_the_default(tmp_path: Path) -> None:
    env = {
        "RAG_LLM__PROVIDER": "anthropic",
        "RAG_LLM__MODEL": "claude-sonnet-5-5",
        "ANTHROPIC_API_KEY": "test-claude-key",
    }
    config = load_config(root=tmp_path, env=env, read_dotenv=False)

    assert build_chat_model(config).name == "claude-sonnet-5-5"


@pytest.mark.parametrize(
    "name, value",
    [
        ("RAG_LLM__PROVIDER", "openai"),
        ("RAG_LLM__MAX_OUTPUT_TOKENS", "10"),
        ("RAG_LLM__EFFORT", "extreme"),
        ("RAG_LLM__PROMPT_VERSION", "latest"),
        ("RAG_LLM__MAX_RETRIES", "99"),
    ],
)
def test_invalid_answer_model_settings_are_rejected(tmp_path: Path, name: str, value: str) -> None:
    from rag_assistant.config import ConfigError

    with pytest.raises(ConfigError):
        load_config(root=tmp_path, env={name: value}, read_dotenv=False)
