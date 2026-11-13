"""Question in, grounded answer out: retrieve, decide whether to answer, generate, verify.

An answer is returned as sourced only when every citation in it points at a
chunk that was actually retrieved for this question. Everything else is one of
the other outcomes below, each with a fixed message.

With guardrails (Step 12) the question is checked before retrieval, retrieved
passages that instruct the assistant are withheld, and the reply is checked
before it is returned. What each check decided is in ``Answer.guardrails``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from rag_assistant.guardrails import GuardDecision, Guardrails, Passage
from rag_assistant.llm.base import ChatModel
from rag_assistant.rag.citations import check_citations
from rag_assistant.rag.context import INSUFFICIENT, escape_question, format_sources
from rag_assistant.rag.prompts import AnswerPrompt
from rag_assistant.rag.retriever import RetrievedChunk, Retriever

ABSTAIN_MESSAGE = "I don't have enough information in the knowledge base to answer that."
UNSUPPORTED_MESSAGE = (
    "I couldn't produce an answer that I can back with the documents I found, "
    "so I'm not giving one."
)

Status = Literal["answered", "abstained", "unsupported", "blocked"]
Reason = Literal[
    "",  # answered
    "blocked_input",  # a guardrail refused the question
    "blocked_output",  # a guardrail replaced the reply
    "self_correction",  # the reply corrected itself in view of the user
    "ungrounded",  # no sentence of the reply was supported by the passages it cites
    "no_results",  # nothing passed the filters
    "low_score",  # best retrieval score below the threshold; the model was not called
    "model_declined",  # the model said the sources do not contain the answer
    "model_refused",  # the model declined to respond
    "invalid_citations",  # the answer cited nothing, or something that was not retrieved
    "truncated",  # the model ran out of output tokens
]


@dataclass(frozen=True)
class Citation:
    marker: int  # the number used in the answer text, as in [2]
    chunk_id: str
    source: str
    title: str
    section: str
    score: float


@dataclass(frozen=True)
class Answer:
    question: str
    status: Status
    reason: Reason
    text: str  # what to show the user: the answer, or a fixed message
    citations: list[Citation]  # one per source cited, in order of first use; empty unless answered
    retrieved: list[RetrievedChunk] = field(repr=False)
    top_score: float | None
    threshold: float
    model: str
    prompt_version: str
    model_called: bool
    input_tokens: int = 0
    output_tokens: int = 0
    uncited_sentences: int = 0
    detail: str = ""  # one sentence explaining the outcome, for logs and the command line
    raw_text: str = field(default="", repr=False)  # the model's reply when it was not accepted
    guardrails: list[GuardDecision] = field(default_factory=list)  # every check that ran
    withheld: int = 0  # retrieved passages the context check kept from the model

    def to_json(self) -> dict[str, Any]:
        record = asdict(self)
        record["guardrails"] = [decision.to_json() for decision in self.guardrails]
        record["retrieved"] = [
            {
                "rank": chunk.rank,
                "chunk_id": chunk.chunk_id,
                "score": chunk.score,
                "title": chunk.title,
                "section": chunk.section,
                "source": chunk.source,
                "status": chunk.metadata.get("status", ""),
                "region": chunk.metadata.get("region", ""),
            }
            for chunk in self.retrieved
        ]
        return record


class RagPipeline:
    def __init__(
        self,
        retriever: Retriever,
        model: ChatModel,
        prompt: AnswerPrompt,
        *,
        abstain_threshold: float,
        guardrails: Guardrails | None = None,
    ) -> None:
        self._retriever = retriever
        self._model = model
        self._prompt = prompt
        self._threshold = abstain_threshold
        self._guardrails = guardrails

    def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        filters: Mapping[str, str | Sequence[str]] | None = None,
        abstain_threshold: float | None = None,
    ) -> Answer:
        """Answer one question. ``top_k``, ``filters`` and the threshold default to settings."""
        threshold = self._threshold if abstain_threshold is None else abstain_threshold
        guards = self._guardrails
        decisions: list[GuardDecision] = []
        chunks: list[RetrievedChunk] = []
        top_score: float | None = None
        withheld = 0

        def outcome(status: Status, reason: Reason, text: str, detail: str, **more: Any) -> Answer:
            return Answer(
                question=question,
                status=status,
                reason=reason,
                text=text,
                citations=more.pop("citations", []),
                retrieved=chunks,
                top_score=top_score,
                threshold=threshold,
                model=self._model.name,
                prompt_version=self._prompt.version,
                detail=detail,
                guardrails=list(decisions),
                withheld=withheld,
                **more,
            )

        if guards is not None and guards.active:
            verdict = guards.check_input(question)
            decisions.extend(verdict.decisions)
            question = verdict.text  # sensitive numbers removed; this is what is stored
            if verdict.blocked:
                return outcome(
                    "blocked",
                    "blocked_input",
                    verdict.message,
                    "A guardrail refused the question. Nothing was retrieved and no model call "
                    "was made.",
                    model_called=False,
                )

        chunks = self._retriever.retrieve(question, top_k=top_k, filters=filters)
        top_score = chunks[0].score if chunks else None
        if guards is not None and guards.active and chunks:
            screened = guards.screen_passages([chunk.text for chunk in chunks])
            decisions.extend(screened.decisions)
            withheld = len(chunks) - len(screened.kept)
            chunks = [chunks[index] for index in screened.kept]

        if not chunks:
            if withheld:
                return outcome(
                    "abstained",
                    "no_results",
                    ABSTAIN_MESSAGE,
                    f"Every retrieved chunk ({withheld}) was withheld by the context guardrail. "
                    "No model call was made.",
                    model_called=False,
                )
            return outcome(
                "abstained",
                "no_results",
                ABSTAIN_MESSAGE,
                "No chunks matched the filters. No model call was made.",
                model_called=False,
            )
        if chunks[0].score < threshold:
            return outcome(
                "abstained",
                "low_score",
                ABSTAIN_MESSAGE,
                f"The best retrieval score, {chunks[0].score:.3f}, is below the threshold of "
                f"{threshold:.2f}. No model call was made.",
                model_called=False,
            )

        system, messages = self._prompt.render(
            sources=format_sources(chunks), question=escape_question(question)
        )
        completion = self._model.complete(system, messages)
        tokens = {
            "model_called": True,
            "input_tokens": completion.input_tokens,
            "output_tokens": completion.output_tokens,
        }
        if completion.stop_reason == "refusal":
            return outcome(
                "abstained",
                "model_refused",
                ABSTAIN_MESSAGE,
                "The model declined to respond.",
                raw_text=completion.text,
                **tokens,
            )
        if completion.stop_reason == "max_tokens":
            return outcome(
                "unsupported",
                "truncated",
                UNSUPPORTED_MESSAGE,
                "The model ran out of output tokens before finishing. Raise llm.max_output_tokens.",
                raw_text=completion.text,
                **tokens,
            )
        if INSUFFICIENT in completion.text:
            return outcome(
                "abstained",
                "model_declined",
                ABSTAIN_MESSAGE,
                "The model found that the retrieved documents do not contain the answer.",
                raw_text=completion.text,
                **tokens,
            )

        check = check_citations(completion.text, len(chunks))
        if not check.valid:
            # Guardrails do not see a reply that fails the citation check: it is not shown.
            return outcome(
                "unsupported",
                "invalid_citations",
                UNSUPPORTED_MESSAGE,
                f"The model's answer was not accepted because {check.problem}.",
                raw_text=completion.text,
                uncited_sentences=check.uncited_sentences,
                **tokens,
            )
        text = completion.text
        if guards is not None and guards.active:
            reply = guards.check_output(
                text,
                question=question,
                context=[chunk.text for chunk in chunks],
                passages={
                    number: Passage(
                        chunk.text,
                        chunk.title,
                        chunk.section,
                        str(chunk.metadata.get("region", "")),
                        str(chunk.metadata.get("status", "")),
                    )
                    for number, chunk in enumerate(chunks, 1)
                },
            )
            decisions.extend(reply.decisions)
            if reply.blocked:
                return outcome(
                    "blocked",
                    "blocked_output",
                    reply.message,
                    "A guardrail replaced the model's reply.",
                    **tokens,
                )
            if reply.rejected:
                ungrounded = any(d.check == "output_grounding" for d in reply.decisions)
                return outcome(
                    "unsupported",
                    "ungrounded" if ungrounded else "self_correction",
                    UNSUPPORTED_MESSAGE,
                    f"The model's answer was not accepted because {reply.problem.split('.')[0]}.",
                    raw_text=reply.text,  # with personal data removed
                    **tokens,
                )
            if reply.text != text:
                text = reply.text
                check = check_citations(text, len(chunks))
        citations = [
            Citation(
                marker=number,
                chunk_id=chunks[number - 1].chunk_id,
                source=chunks[number - 1].source,
                title=chunks[number - 1].title,
                section=chunks[number - 1].section,
                score=chunks[number - 1].score,
            )
            for number in check.cited
        ]
        return outcome(
            "answered",
            "",
            text,
            "",
            citations=citations,
            uncited_sentences=check.uncited_sentences,
            **tokens,
        )
