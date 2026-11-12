"""Claude through the Claude API's Messages endpoint.

Checked 2026-11-11 against ``anthropic`` 2.8.0 and the Claude Haiku 5.5 model
page. For ``claude-haiku-5-5``: adaptive thinking is on by default and thinking
tokens count toward ``max_tokens``, so the limit has to leave room for both;
``temperature``, ``top_p`` and ``top_k`` must be omitted (a non-default value is
rejected); thinking depth is steered with ``output_config.effort``.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from typing import Any

from rag_assistant.embeddings.base import backoff_delay
from rag_assistant.llm.base import Completion, LLMError, LLMUsage, Message


class ClaudeModel:
    """Calls a Claude model through a client you pass in.

    ``client`` is an ``anthropic.Anthropic`` (built with ``max_retries=0``, because
    retries are handled here where they are counted and tested) or anything with
    the same ``messages.create`` method.
    """

    def __init__(
        self,
        client: Any,
        *,
        model: str,
        max_output_tokens: int = 2000,
        effort: str | None = None,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.name = model
        self.usage = LLMUsage()
        self._client = client
        self._max_output_tokens = max_output_tokens
        self._effort = effort
        self._max_retries = max_retries
        self._sleep = sleep
        self._jitter = jitter

    def complete(self, system: str, messages: Sequence[Message]) -> Completion:
        import anthropic  # imported here so the offline path never needs the package

        request: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self._max_output_tokens,
            "system": system,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if self._effort is not None:
            request["output_config"] = {"effort": self._effort}

        attempt = 0
        while True:
            self.usage.requests += 1
            try:
                response = self._client.messages.create(**request)
                break
            except anthropic.AuthenticationError as exc:
                raise LLMError(
                    "The Claude API rejected the key. Check ANTHROPIC_API_KEY in .env."
                ) from exc
            except anthropic.EnforcedSpendLimitReachedError as exc:
                raise LLMError(
                    "The Claude API reports that this account has reached its spend limit. "
                    "Raise the limit or add credit in the Claude Console, then run again."
                ) from exc
            except (
                anthropic.RateLimitError,
                anthropic.APIConnectionError,  # includes timeouts
                anthropic.InternalServerError,  # includes overloaded and unavailable
                anthropic.RequestTimeoutError,
            ) as exc:
                if attempt >= self._max_retries:
                    raise LLMError(
                        f"The Claude API is still failing after {attempt + 1} attempts: "
                        f"{type(exc).__name__}"
                    ) from exc
                self.usage.retries += 1
                self._sleep(backoff_delay(attempt, _retry_after(exc), self._jitter()))
                attempt += 1
            except anthropic.APIStatusError as exc:  # bad request, not found, no credit, ...
                raise LLMError(
                    f"The Claude API refused the request ({exc.status_code}): {_reason(exc)}"
                ) from exc

        # A reply is a list of blocks; thinking blocks come first and are not the answer.
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        )
        usage = getattr(response, "usage", None)
        completion = Completion(
            text=text.strip(),
            stop_reason=str(getattr(response, "stop_reason", "") or ""),
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
        )
        self.usage.input_tokens += completion.input_tokens
        self.usage.output_tokens += completion.output_tokens
        return completion


def _retry_after(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    raw = headers.get("retry-after") if headers is not None else None
    try:
        return float(raw) if raw is not None else None
    except ValueError:
        return None


def _reason(exc: Any) -> str:
    """The service's own one-line explanation, when the error body carries one."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return str(getattr(exc, "message", exc))
