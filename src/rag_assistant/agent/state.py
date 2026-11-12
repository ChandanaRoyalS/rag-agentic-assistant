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
``tool_log``        One record per tool call: which tool, on which server,
                    whether it reads or writes, and whether it worked. Appends.
``path``            Names of the nodes visited, in order. Appends.
``steps``           Model turns taken so far. The run stops at
                    ``agent.max_steps``.
``retries``         Failures so far: a tool call that returned an error, a model
                    call that failed, or a final reply that failed its checks.
                    More than ``agent.max_retries`` sends the run to the
                    fallback.
``outcome``         ``answered`` or ``fallback`` once the run is over; empty
                    while it is still going.
``answer``          The text shown to the user. Set once, by ``finish`` or by
                    ``fallback``.
``citations``       Numbers of the sources the answer cites, in order of use.
``fallback_reason`` Why the run went to the fallback (see ``FallbackReason``);
                    empty otherwise.
``error``           The last failure in words, for logs and traces.
==================  ==========================================================
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Outcome = Literal["", "answered", "fallback"]

#: Why a run ended in the fallback.
#: not_covered: the model found nothing to answer from and said so.
#: retries_exhausted: more failures than ``agent.max_retries``.
#: step_limit: ``agent.max_steps`` model turns without a final reply.
#: model_unavailable: the model call failed in a way a retry cannot fix.
FallbackReason = Literal["", "not_covered", "retries_exhausted", "step_limit", "model_unavailable"]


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
    arguments: dict[str, Any]
    result: Literal["ok", "error", "refused"]
    detail: str  # first line of an error or a refusal; empty when ok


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
    tool_log: Annotated[list[ToolRecord], operator.add]
    path: Annotated[list[str], operator.add]
    steps: int
    retries: int
    outcome: Outcome
    answer: str
    citations: list[int]
    fallback_reason: FallbackReason
    error: str


def initial_state(question: str) -> AgentState:
    """The state a run starts from: one user message and nothing else."""
    from langchain_core.messages import HumanMessage

    return AgentState(
        messages=[HumanMessage(content=question.strip())],
        sources=[],
        tool_log=[],
        path=[],
        steps=0,
        retries=0,
        outcome="",
        answer="",
        citations=[],
        fallback_reason="",
        error="",
    )
