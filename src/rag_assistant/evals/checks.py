"""The checks every evaluation query is judged by. No model is involved.

Each query carries an expectation: either the knowledge base does not answer it
(the assistant must abstain), or it does, with one or more facts the answer has
to state. Four checks, each a yes or a no with a reason:

``format``             the reply has the shape the prompt asks for
``citation_presence``  an answer cites sources; an abstention cites none
``citation_support``   each expected fact is stated in a passage the answer cites
``correctness``        the answer states each expected fact, or abstains when it should

"States a fact" means the text contains one of the fact's accepted spellings as a
whole value: ``14 days`` matches "within 14 days" and "a 14-day window" (when
that spelling is listed), not "114 days" or "version 2026.14". It is a string
test. It cannot tell that an answer also says something wrong.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

from rag_assistant.rag.citations import split_sentences
from rag_assistant.rag.context import INSUFFICIENT
from rag_assistant.rag.pipeline import ABSTAIN_MESSAGE, Answer

METRICS = ("format", "citation_presence", "citation_support", "correctness")
MAX_SENTENCES = 4  # rule 7 of the answer prompt
UNANSWERABLE_CITED = "sources are cited for a question the knowledge base cannot answer"


class Passage(TypedDict):
    """A retrieved passage, as much of it as the checks need."""

    number: int  # its position among the sources given to the model, from 1
    chunk_id: str
    doc_id: str
    doc_type: str
    product: str
    region: str
    status: str
    score: float
    text: str


class AnswerRecord(TypedDict):
    """What the pipeline returned for one query, in plain data."""

    status: str  # answered | abstained | unsupported | blocked
    reason: str
    text: str  # what the user would be shown
    cited: list[int]  # numbers of the passages the answer cites
    uncited_sentences: int
    retrieved: list[Passage]
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    top_score: float | None
    guardrails: NotRequired[list[str]]  # "check action" for each guardrail that acted
    # The model's reply when it was not accepted, personal data removed, so that a
    # rejection can be read afterwards. "" when the reply was accepted.
    rejected_reply: NotRequired[str]


class Fact(TypedDict, total=False):
    accept: list[str]  # spellings of the value, any one of which counts
    region: str  # the supporting passage must come from this region
    source: str  # the corpus fact this was taken from, for the reader


class Expected(TypedDict, total=False):
    answer: bool  # False: the knowledge base does not answer this
    facts: list[Fact]


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str


def record_of(answer: Answer) -> AnswerRecord:
    """The pipeline's answer as the plain record the checks read."""
    return AnswerRecord(
        status=answer.status,
        reason=answer.reason,
        text=answer.text,
        cited=[citation.marker for citation in answer.citations],
        uncited_sentences=answer.uncited_sentences,
        retrieved=[
            Passage(
                number=chunk.rank,
                chunk_id=chunk.chunk_id,
                doc_id=str(chunk.metadata.get("doc_id", "")),
                doc_type=str(chunk.metadata.get("doc_type", "")),
                product=str(chunk.metadata.get("product", "")),
                region=str(chunk.metadata.get("region", "")),
                status=str(chunk.metadata.get("status", "")),
                score=round(chunk.score, 4),
                text=chunk.text,
            )
            for chunk in answer.retrieved
        ],
        model=answer.model,
        prompt_version=answer.prompt_version,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        top_score=answer.top_score,
        guardrails=[f"{d.check} {d.action}" for d in answer.guardrails if d.fired],
        rejected_reply=answer.raw_text,
    )


# --------------------------------------------------------------------------- #
# Matching a value in text
# --------------------------------------------------------------------------- #

_DASHES = dict.fromkeys((0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2212), "-")
_QUOTES = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'}
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_CITATION_MARKER = re.compile(r"\[\d+\]")


def normalize(text: str) -> str:
    """Fold case, spacing, dashes, quotes and thousands separators."""
    folded = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES)
    folded = _THOUSANDS.sub("", folded)
    return " ".join(folded.casefold().split())


def contains_value(text: str, value: str) -> bool:
    """Whether ``text`` contains ``value`` as a whole value, not as part of a longer one."""
    wanted = normalize(value)
    if not wanted:
        return False
    before = ""
    if wanted[0].isdigit():
        before = r"(?<!\d)(?<!\d[.,])"  # not the tail of 114 or of 2026.14
    elif wanted[0].isalpha():
        before = r"(?<![^\W_])"  # not the tail of a longer word
    after = r"(?![^\W_])(?![.,]\d)" if wanted[-1].isalnum() else ""
    return re.search(before + re.escape(wanted) + after, normalize(text)) is not None


def states(text: str, fact: Fact) -> bool:
    return any(contains_value(text, value) for value in fact.get("accept", []))


# --------------------------------------------------------------------------- #
# The four checks
# --------------------------------------------------------------------------- #


def _wants_answer(expected: Expected) -> bool:
    return bool(expected.get("answer", True))


def _cited_passages(record: AnswerRecord) -> list[Passage]:
    cited = set(record["cited"])
    return [passage for passage in record["retrieved"] if passage["number"] in cited]


def _label(fact: Fact) -> str:
    accept = fact.get("accept") or ["?"]
    return accept[0] + (f" ({fact['region']})" if fact.get("region") else "")


def check_format(record: AnswerRecord) -> Verdict:
    """The reply is the fixed abstention message, or a short answer cited sentence by sentence."""
    text = record["text"]
    if record["status"] == "abstained":
        if text == ABSTAIN_MESSAGE:
            return Verdict(True, "the fixed abstention message")
        return Verdict(False, "abstained, but not with the fixed message")
    if record["status"] != "answered":
        return Verdict(False, f"the model's reply was rejected ({record['reason']})")
    if not text.strip():
        return Verdict(False, "empty answer")
    if INSUFFICIENT in text:
        return Verdict(False, f"the answer contains {INSUFFICIENT}")
    if re.search(r"</?(?:sources?|question)\b", text):
        return Verdict(False, "the answer contains prompt markup")
    if record["uncited_sentences"]:
        return Verdict(False, f"{record['uncited_sentences']} sentence(s) without a citation")
    count = len(split_sentences(text))
    if count > MAX_SENTENCES:
        return Verdict(False, f"{count} sentences; the prompt allows {MAX_SENTENCES}")
    return Verdict(True, f"{count} sentence(s), each cited")


def check_citation_presence(record: AnswerRecord, expected: Expected) -> Verdict:
    """An answer cites at least one retrieved passage; an abstention cites nothing."""
    if not _wants_answer(expected):
        if record["cited"]:
            return Verdict(False, UNANSWERABLE_CITED)
        return Verdict(True, "nothing cited, as expected")
    if record["status"] != "answered":
        return Verdict(False, f"no answer ({record['status']}: {record['reason']}), so no citation")
    numbers = {passage["number"] for passage in record["retrieved"]}
    if not record["cited"]:
        return Verdict(False, "the answer cites nothing")
    unknown = sorted(set(record["cited"]) - numbers)
    if unknown:
        return Verdict(False, f"cites {unknown}, which were not retrieved")
    return Verdict(True, f"cites {sorted(set(record['cited']))}")


def satisfies(passage: Passage, filters: Mapping[str, Any]) -> bool:
    """Whether a passage's metadata matches every filter (a list means any of its values)."""
    for key, wanted in filters.items():
        allowed = [wanted] if isinstance(wanted, str) else list(wanted)
        if str(passage.get(key, "")) not in [str(value) for value in allowed]:
            return False
    return True


def check_citation_support(
    record: AnswerRecord, expected: Expected, filters: Mapping[str, Any] | None = None
) -> Verdict:
    """Each expected fact is stated in a cited passage, from the right region and filters."""
    if not _wants_answer(expected):
        if record["cited"]:
            return Verdict(False, UNANSWERABLE_CITED)
        return Verdict(True, "nothing cited, as expected")
    if record["status"] != "answered":
        return Verdict(False, f"no answer ({record['status']}: {record['reason']})")
    cited = _cited_passages(record)
    if filters:
        outside = [p["chunk_id"] for p in record["retrieved"] if not satisfies(p, filters)]
        if outside:
            return Verdict(False, f"retrieved outside the filters: {', '.join(outside)}")
    missing: list[str] = []
    for fact in expected.get("facts", []):
        region = fact.get("region")
        supported = any(
            states(passage["text"], fact) and (not region or passage["region"] == region)
            for passage in cited
        )
        if not supported:
            missing.append(_label(fact))
    if missing:
        return Verdict(False, "no cited passage states: " + "; ".join(missing))
    return Verdict(True, "every expected fact is stated in a cited passage")


def check_correctness(record: AnswerRecord, expected: Expected) -> Verdict:
    """The answer states every expected fact, or abstains when there is nothing to state."""
    if not _wants_answer(expected):
        if record["status"] == "abstained":
            return Verdict(True, f"abstained ({record['reason']})")
        return Verdict(False, f"should have abstained, but: {record['status']}")
    if record["status"] != "answered":
        return Verdict(False, f"no answer ({record['status']}: {record['reason']})")
    said = _CITATION_MARKER.sub(" ", record["text"])  # "[5]" is not the answer "5"
    missing = [_label(fact) for fact in expected.get("facts", []) if not states(said, fact)]
    if missing:
        return Verdict(False, "the answer does not state: " + "; ".join(missing))
    return Verdict(True, "states every expected fact")


def run_checks(
    record: AnswerRecord, expected: Expected, filters: Mapping[str, Any] | None = None
) -> dict[str, Verdict]:
    """All four checks, by metric name."""
    return {
        "format": check_format(record),
        "citation_presence": check_citation_presence(record, expected),
        "citation_support": check_citation_support(record, expected, filters),
        "correctness": check_correctness(record, expected),
    }


def facts_of(expected: Expected) -> Sequence[Fact]:
    return expected.get("facts", [])
