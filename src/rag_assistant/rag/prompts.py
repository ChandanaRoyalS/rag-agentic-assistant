"""Versioned answer prompts, stored as files so every result can name its prompt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag_assistant.llm.base import Message

QUESTION_SLOT = "{{question}}"
SOURCES_SLOT = "{{sources}}"


class PromptError(ValueError):
    """A prompt file is missing or not in the expected shape."""


@dataclass(frozen=True)
class AnswerPrompt:
    version: str
    system: str
    examples: tuple[Message, ...]  # worked examples: user and assistant turns, alternating
    request: str  # the final user turn, with its two slots

    def render(self, *, sources: str, question: str) -> tuple[str, list[Message]]:
        """The system prompt and the conversation to send for one question."""
        # Fill sources first: the question is filled last and is never scanned for slots.
        request = self.request.replace(SOURCES_SLOT, sources).replace(QUESTION_SLOT, question)
        return self.system, [*self.examples, Message("user", request)]


def prompt_path(prompts_dir: Path, version: str) -> Path:
    return prompts_dir / f"answer.{version}.yaml"


def load_prompt(prompts_dir: Path, version: str) -> AnswerPrompt:
    path = prompt_path(prompts_dir, version)
    if not path.is_file():
        raise PromptError(f"No answer prompt {version!r}: {path} does not exist.")
    try:
        turns = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PromptError(f"{path}: not valid YAML") from exc

    def problem(message: str) -> PromptError:
        return PromptError(f"{path}: {message}")

    if not isinstance(turns, list) or len(turns) < 2:
        raise problem("expected a list with a system message and a final user message")
    for turn in turns:
        if (
            not isinstance(turn, dict)
            or set(turn) != {"role", "content"}
            or not isinstance(turn["content"], str)
            or not turn["content"].strip()
        ):
            raise problem("every message needs exactly a role and a non-empty content")
    roles = [turn["role"] for turn in turns]
    if roles[0] != "system" or "system" in roles[1:]:
        raise problem("the first message, and only the first, must have the role system")
    expected = ["user" if i % 2 == 0 else "assistant" for i in range(len(roles) - 1)]
    if roles[1:] != expected or roles[-1] != "user":
        raise problem("after the system message, turns must alternate user, assistant, ..., user")
    request = turns[-1]["content"].strip()
    if SOURCES_SLOT not in request or QUESTION_SLOT not in request:
        raise problem(f"the final user message must contain {SOURCES_SLOT} and {QUESTION_SLOT}")
    for turn in turns[:-1]:
        if SOURCES_SLOT in turn["content"] or QUESTION_SLOT in turn["content"]:
            raise problem("only the final user message may contain the slots")
    return AnswerPrompt(
        version=version,
        system=turns[0]["content"].strip(),
        examples=tuple(Message(turn["role"], turn["content"].strip()) for turn in turns[1:-1]),
        request=request,
    )
