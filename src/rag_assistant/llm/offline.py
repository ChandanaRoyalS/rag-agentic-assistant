"""An answer model that needs no network or key.

It does not understand language. It reads the question and the numbered sources
out of the request and scores each statement by how many of the question's
words it shares, counting the words of the heading the statement sits under.
The best statement is returned with its source number as the citation; a second
source is added only when it scores just as well. When nothing shares enough
words it replies ``INSUFFICIENT_CONTEXT``, as the prompt asks a real model to.
That is enough to demo and test the whole answer path offline; it is not a
measure of answer quality.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag_assistant.embeddings.hashing import terms
from rag_assistant.ingestion.chunking import count_tokens
from rag_assistant.llm.base import Completion, LLMUsage, Message
from rag_assistant.rag.context import INSUFFICIENT, parse_request

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_LIST_ITEM = re.compile(r"^(?:-|\d+\.)\s+")
_MIN_SHARED_WORDS = 2
_MIN_WORDS = 4
_MAX_SOURCES = 2
_MAX_HEADING_WORDS = 14


class ExtractiveModel:
    """Offline stand-in for an answer model. Same request, same reply, on any machine."""

    def __init__(self) -> None:
        self.name = "extractive-v1"
        self.usage = LLMUsage()

    def complete(self, system: str, messages: Sequence[Message]) -> Completion:
        request = parse_request(messages[-1].content if messages else "")
        wanted = set(terms(request.question))
        # (shared words, source number, position in source, statement)
        candidates: list[tuple[int, int, int, str]] = []
        for number, text in request.sources.items():
            heading: set[str] = set()
            position = 0
            for line in text.splitlines():
                line = line.strip()
                if _is_heading(line):
                    heading = set(terms(line))  # the statements below it are about this
                    continue
                for sentence in _SENTENCE_END.split(line):
                    if sentence.endswith("?") or len(sentence.split()) < _MIN_WORDS:
                        continue
                    shared = len(wanted & (heading | set(terms(sentence))))
                    if shared >= _MIN_SHARED_WORDS:
                        candidates.append((shared, number, position, sentence))
                    position += 1
        # Most shared words first; earlier sources and earlier statements break ties.
        candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

        chosen: list[tuple[int, str]] = []
        for shared, number, _, sentence in candidates:
            if shared < candidates[0][0] or len(chosen) == _MAX_SOURCES:
                break
            if number not in [n for n, _ in chosen]:  # one statement per source
                chosen.append((number, sentence))
        text = (
            " ".join(f"{_clean(sentence)} [{number}]." for number, sentence in chosen)
            if chosen
            else INSUFFICIENT
        )

        prompt = system + "".join(message.content for message in messages)
        completion = Completion(text, "end_turn", count_tokens(prompt), count_tokens(text))
        self.usage.requests += 1
        self.usage.input_tokens += completion.input_tokens
        self.usage.output_tokens += completion.output_tokens
        return completion


def _is_heading(line: str) -> bool:
    """A short line that is a question or has no closing punctuation, and is not a list item."""
    if not line or _LIST_ITEM.match(line) or len(line.split()) > _MAX_HEADING_WORDS:
        return False
    return line.endswith("?") or line[-1] not in ".!:;,"


def _clean(sentence: str) -> str:
    return _LIST_ITEM.sub("", sentence).rstrip(".!?")
