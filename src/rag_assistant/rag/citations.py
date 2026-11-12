"""Find citation markers in an answer and check them against what was retrieved."""

from __future__ import annotations

import re
from dataclasses import dataclass

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(frozen=True)
class CitationCheck:
    cited: tuple[int, ...]  # distinct source numbers used, in order of first use
    invalid: tuple[int, ...]  # numbers that do not match any source given to the model
    uncited_sentences: int  # sentences with no marker (reported, not a failure)

    @property
    def valid(self) -> bool:
        """At least one citation, and every one of them points at a real source."""
        return bool(self.cited) and not self.invalid

    @property
    def problem(self) -> str:
        if self.invalid:
            numbers = ", ".join(f"[{n}]" for n in self.invalid)
            return f"it cites {numbers}, which were not among the sources"
        if not self.cited:
            return "it cites no source"
        return ""


def markers(text: str) -> list[int]:
    """Every source number cited in ``text``, in order, repeats included."""
    return [int(n) for group in _MARKER.findall(text) for n in group.split(",")]


def split_sentences(text: str) -> list[str]:
    """The sentences of an answer, as the citation check counts them."""
    return [s for s in _SENTENCE_END.split(text.strip()) if s.strip()]


def check_citations(text: str, source_count: int) -> CitationCheck:
    """Check an answer written from sources numbered 1 to ``source_count``."""
    cited: list[int] = []
    invalid: list[int] = []
    for number in markers(text):
        target = cited if 1 <= number <= source_count else invalid
        if number not in target:
            target.append(number)
    uncited = sum(1 for sentence in split_sentences(text) if not _MARKER.search(sentence))
    return CitationCheck(tuple(cited), tuple(invalid), uncited)
