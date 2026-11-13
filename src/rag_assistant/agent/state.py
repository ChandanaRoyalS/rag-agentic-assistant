"""The state one agent run carries from node to node.

Every node receives the whole state and returns only the keys it changes.
Keys marked "appends" have a reducer: what a node returns is added to what is
already there instead of replacing it.

==================  ==========================================================
Key                 Meaning
==================  ==========================================================
``messages``        The conversation, oldest first: the user's question, each
                    model turn (with any tool calls it made), each tool result,
                    and any note the answer check sent back. Appends.
``sources``         Knowledge-base passages retrieved so far in this run. Each
                    has a ``number``, and that number is the citation marker
                    the model uses for it. A passage keeps its number for the
                    whole run, however often it is retrieved. Appends, without
                    duplicates.
``tool_log``        One record per tool call for the current question: which
                    tool, on which server, whether it reads or writes, whether
                    it worked, and for a write what the person decided.
                    Appends; emptied when a new question starts.
``decisions``       What a person decided about each tool call that changes
                    data, by tool-call ID: approve, reject, or edit (approve
                    with changed arguments). A write runs only if its ID is
                    here with approve or edit. Merges.
``path``            Names of the nodes visited for the current question, in
                    order. Appends; emptied when a new question starts.
``steps``           Model turns taken for the current question. The run stops
                    at ``agent.max_steps``.
``retries``         Failures for the current question: a tool call that
                    returned an error, a model call that failed, or a final
                    reply that failed its checks. More than
                    ``agent.max_retries`` sends the run to the fallback.
``outcome``         ``answered`` or ``fallback`` once the question is dealt
                    with; empty while the run is still going or paused.
``answer``          The text shown to the user. Set once per question, by
                    ``finish`` or by ``fallback``.
``citations``       Numbers of the sources the answer cites, in order of use.
``fallback_reason`` Why the run went to the fallback (see ``FallbackReason``);
                    empty otherwise.
``error``           The last failure in words, for logs and traces.
``guardrails``      What each guardrail decided about retrieved text and the
                    reply, as plain dictionaries (see ``GuardDecision``).
                    Appends; emptied when a new question starts. The check
                    of the question itself happens before the graph runs.
==================  ==========================================================

In a conversation the state lives on between questions, saved by the graph's
checkpointer under the conversation's thread ID. ``messages``, ``sources``
and ``decisions`` keep growing; everything else describes the current question
and is reset by :func:`next_question`.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Outcome = Literal["", "answered", "fallback"]

#: Why a run ended in the fallback.
#: not_covered: the model found nothing to answer from and said so.
#: retries_exhausted: more failures than ``agent.max_retries``.
#: step_limit: ``agent.max_steps`` model turns without a final reply.
#: model_unavailable: the model call failed in a way a retry cannot fix.
#: blocked_input: a guardrail refused the question; the graph did not run.
#: blocked_output: a guardrail replaced the reply.
FallbackReason = Literal[
    "",
    "not_covered",
    "retries_exhausted",
    "step_limit",
    "model_unavailable",
    "blocked_input",
    "blocked_output",
]


class Source(TypedDict):
    """One knowledge-base passage the model may cite."""

    number: int  # the citation marker: [1], [2], ...
    chunk_id: str
    doc_id: str
    title: str
    section: str
    source: str  # path of the document
    score: float  # similarity to the query that found it; 0.0 for a fetched document
    status: str
    region: str
    text: str


class ToolRecord(TypedDict):
    """One tool call, as it happened."""

    step: int  # the model turn that asked for it
    server: str
    name: str
    access: Literal["read", "write"]
    arguments: dict[str, Any]  # as run: after a person's edit, if there was one
    result: Literal["ok", "error", "rejected"]
    approval: Literal["", "approved", "edited", "rejected"]  # empty for tools that only read
    ms: float  # how long the call took, in milliseconds; near zero when it was not run
    detail: str  # first line of an error or a rejection; empty when ok


class Decision(TypedDict):
    """What a person decided about one tool call that changes data."""

    action: Literal["approve", "reject", "edit"]
    arguments: dict[str, Any]  # the arguments to run with; differs from the model's on edit
    reason: str  # why it was rejected, if the person said; empty otherwise


def add_or_reset(existing: list[Any], new: list[Any] | None) -> list[Any]:
    """Append ``new``; ``None`` empties the list, which is how a new question starts."""
    return [] if new is None else [*existing, *new]


def add_decisions(existing: dict[str, Decision], new: dict[str, Decision]) -> dict[str, Decision]:
    return {**existing, **new}


def add_sources(existing: list[Source], new: list[Source]) -> list[Source]:
    """Append sources whose chunk is not already present."""
    known = {source["chunk_id"] for source in existing}
    merged = list(existing)
    for source in new:
        if source["chunk_id"] not in known:
            known.add(source["chunk_id"])
            merged.append(source)
    return merged


class AgentState(TypedDict):
    """See the module docstring for what each key means."""

    messages: Annotated[list[AnyMessage], add_messages]
    sources: Annotated[list[Source], add_sources]
    tool_log: Annotated[list[ToolRecord], add_or_reset]
    decisions: Annotated[dict[str, Decision], add_decisions]
    path: Annotated[list[str], add_or_reset]
    steps: int
    retries: int
    outcome: Outcome
    answer: str
    citations: list[int]
    fallback_reason: FallbackReason
    error: str
    guardrails: Annotated[list[dict[str, Any]], add_or_reset]


def next_question(question: str) -> dict[str, Any]:
    """The update that starts a question: the user's message and fresh per-question keys.

    The growing keys get nothing new, so in a running conversation they keep what
    they hold, and in a new one they start empty.
    """
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=question.strip())],
        "sources": [],
        "tool_log": None,  # emptied: see add_or_reset
        "decisions": {},
        "path": None,
        "steps": 0,
        "retries": 0,
        "outcome": "",
        "answer": "",
        "citations": [],
        "fallback_reason": "",
        "error": "",
        "guardrails": None,  # emptied: see add_or_reset
    }
