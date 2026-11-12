"""What every answer model provides, whichever service is behind it."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol


class LLMError(RuntimeError):
    """The model call failed in a way that retrying will not fix, or retries ran out."""


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    stop_reason: str  # "end_turn" for a normal reply; "max_tokens" and "refusal" matter to callers
    input_tokens: int
    output_tokens: int


@dataclass
class LLMUsage:
    """Running totals for one model object, so a run can report exactly what it cost."""

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0


class ChatModel(Protocol):
    """Turns a system prompt and a conversation into the next assistant message."""

    name: str
    usage: LLMUsage

    def complete(self, system: str, messages: Sequence[Message]) -> Completion:
        """The model's reply to the last message."""
