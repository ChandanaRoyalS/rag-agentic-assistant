"""Build the agent from settings and run questions through it, pausing for approval.

Every question is also traced: to the local trace file when a recorder is
given, and to LangSmith when a connection is given.

With guardrails, each question is checked before anything else happens. A
refused question never reaches the graph, the model or the conversation's
history; sensitive numbers are removed before the question is stored anywhere.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from rag_assistant.agent.graph import AgentLimits, build_agent_graph, recursion_limit
from rag_assistant.agent.models import CHECK_NOTE, AgentModel, build_agent_model
from rag_assistant.agent.prompts import load_agent_prompt
from rag_assistant.agent.state import AgentState, Source, ToolRecord, next_question
from rag_assistant.agent.tools import KNOWLEDGE_BASE, ToolBox, build_toolbox
from rag_assistant.config import AppConfig
from rag_assistant.guardrails import Guardrails, InputVerdict, build_guardrails
from rag_assistant.tracing.fingerprint import settings_fingerprint
from rag_assistant.tracing.langsmith import (
    SKIPPED,
    LangSmithTracing,
    build_langsmith,
    tracing_off,
)
from rag_assistant.tracing.recorder import FORMAT_VERSION as TRACE_VERSION
from rag_assistant.tracing.recorder import GuardEvent, NodeEvent, ToolEvent, Trace, TraceRecorder

Route = Literal["direct", "retrieval", "tool", "retrieval+tool", "fallback"]


class ApprovalRequest(TypedDict):
    """One tool call that changes data, waiting for a person's decision."""

    id: str  # the tool call's ID; decisions are given by this
    name: str
    server: str
    overwrites: bool  # true when it can change existing data, false when it only adds
    arguments: dict[str, Any]


#: A person's decisions: tool-call ID -> ``{"action": "approve"}``,
#: ``{"action": "reject", "reason": "..."}`` or ``{"action": "edit", "arguments": {...}}``.
Decisions = Mapping[str, Mapping[str, Any]]
Approver = Callable[[Sequence[ApprovalRequest]], Decisions]


@dataclass(frozen=True)
class Paused:
    """A run stopped before a write, with its state saved. Resume it with decisions."""

    thread_id: str
    requests: tuple[ApprovalRequest, ...]


@dataclass(frozen=True)
class AgentResult:
    outcome: Literal["answered", "fallback"]
    text: str
    route: Route
    fallback_reason: str  # empty unless the outcome is fallback
    citations: tuple[Source, ...]  # the sources the answer cites, in order of use
    sources: tuple[Source, ...]  # every passage retrieved in the conversation so far
    tool_calls: tuple[ToolRecord, ...]
    path: tuple[str, ...]  # nodes visited, in order
    steps: int  # model turns
    retries: int  # failures along the way
    error: str  # the last failure, if any
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int
    thread_id: str
    trace_id: str = ""  # this question's ID in the local trace file
    settings_fingerprint: str = ""
    langsmith: str = ""  # "" when LangSmith is off, "sent", or "failed: <why>"
    guardrails: tuple[dict[str, Any], ...] = ()  # every check that ran on this question


def route_of(outcome: str, tool_calls: Sequence[ToolRecord]) -> Route:
    """One word for how a question went, from the tools that were asked for."""
    if outcome == "fallback":
        return "fallback"
    servers = {record["server"] for record in tool_calls if record["server"]}
    retrieved = KNOWLEDGE_BASE in servers
    other = bool(servers - {KNOWLEDGE_BASE})
    if retrieved and other:
        return "retrieval+tool"
    if retrieved:
        return "retrieval"
    return "tool" if other else "direct"


def _question_usage(messages: Sequence[Any]) -> tuple[int, int]:
    """Input and output tokens of the model turns since the user's latest question."""
    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage) and message.name != CHECK_NOTE:
            start = index
    usage = [
        message.usage_metadata
        for message in messages[start:]
        if isinstance(message, AIMessage) and message.usage_metadata
    ]
    return (
        sum(int(item.get("input_tokens", 0)) for item in usage),
        sum(int(item.get("output_tokens", 0)) for item in usage),
    )


@dataclass
class _Timeline:
    """What is being measured about the question a conversation is working on."""

    trace_id: str
    started_at: str
    question: str
    work_ms: float = 0.0
    waiting_ms: float = 0.0
    paused_at: float | None = None
    nodes: list[NodeEvent] = field(default_factory=list)
    langsmith: list[str] = field(default_factory=list)  # one status per stretch sent
    guardrails: list[dict[str, Any]] = field(default_factory=list)  # the question's own checks


class Agent:
    """A compiled graph, its checkpointer, and the labels its results are reported under.

    One :class:`Agent` can hold many conversations, each under its own thread ID.
    ``start`` runs a question until it is answered or pauses for approval;
    ``resume`` continues a paused one; ``ask`` does both, asking ``approver``
    whenever the run pauses.

    ``recorder`` receives one local trace per question. ``langsmith`` sends the
    same runs to LangSmith; without it LangSmith tracing is off for these runs.
    ``guardrails`` check each question, what tools return and each reply.
    """

    def __init__(
        self,
        model: AgentModel,
        toolbox: ToolBox,
        *,
        system_prompt: str,
        prompt_version: str = "v1",
        limits: AgentLimits | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        recorder: TraceRecorder | None = None,
        langsmith: LangSmithTracing | None = None,
        fingerprint: str = "",
        guardrails: Guardrails | None = None,
    ) -> None:
        self.limits = limits or AgentLimits()
        self.guardrails = guardrails
        self.model_name = model.name
        self.prompt_version = prompt_version
        self.fingerprint = fingerprint
        self.recorder = recorder
        self.langsmith = langsmith
        self._timelines: dict[str, _Timeline] = {}
        self.graph: CompiledStateGraph[AgentState, None, AgentState, AgentState] = (
            build_agent_graph(
                model,
                toolbox,
                system_prompt=system_prompt,
                limits=self.limits,
                checkpointer=checkpointer or InMemorySaver(),
                observer=self._on_node,
                guardrails=guardrails,
            )
        )

    def _on_node(self, thread_id: str, event: NodeEvent) -> None:
        timeline = self._timelines.get(thread_id)
        if timeline is not None:
            timeline.nodes.append(event)

    def _config(self, thread_id: str) -> RunnableConfig:
        return RunnableConfig(
            recursion_limit=recursion_limit(self.limits),
            configurable={"thread_id": thread_id},
        )

    def is_paused(self, thread_id: str) -> bool:
        """True while the conversation is stopped at an approval."""
        return bool(self.graph.get_state(self._config(thread_id)).next)

    def start(self, question: str, *, thread_id: str | None = None) -> AgentResult | Paused:
        """Run a question. Pass a ``thread_id`` to continue that conversation."""
        if not question.strip():
            raise ValueError("The question is empty.")
        thread_id = thread_id or uuid.uuid4().hex
        config = self._config(thread_id)
        if self.graph.get_state(config).next:
            raise RuntimeError(
                "This conversation is waiting for an approval. Resume it before asking again."
            )
        verdict: InputVerdict | None = None
        if self.guardrails is not None and self.guardrails.active:
            verdict = self.guardrails.check_input(question.strip())
            question = verdict.text  # from here on, only the cleaned question is used or stored
        timeline = _Timeline(
            trace_id=uuid.uuid4().hex,
            started_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            question=question.strip(),
            guardrails=[d.to_json() for d in verdict.decisions] if verdict else [],
        )
        self._timelines[thread_id] = timeline
        if verdict is not None and verdict.blocked:
            return self._refuse(verdict, thread_id, timeline)
        return self._advance(next_question(question), thread_id, {"question": question.strip()})

    def _refuse(self, verdict: InputVerdict, thread_id: str, timeline: _Timeline) -> AgentResult:
        """Answer a refused question with its fixed reply. The graph and the model never see it."""
        started = time.perf_counter()
        state = self.graph.get_state(self._config(thread_id)).values
        result = AgentResult(
            outcome="fallback",
            text=verdict.message,
            route="fallback",
            fallback_reason="blocked_input",
            citations=(),
            sources=tuple(state.get("sources") or ()),
            tool_calls=(),
            path=("guardrail",),
            steps=0,
            retries=0,
            error="",
            model=self.model_name,
            prompt_version=self.prompt_version,
            input_tokens=0,
            output_tokens=0,
            thread_id=thread_id,
            trace_id=timeline.trace_id,
            settings_fingerprint=self.fingerprint,
            guardrails=tuple(timeline.guardrails),
        )
        tracing = self.langsmith if self.langsmith and self.langsmith.available else None
        if tracing is not None:
            fired = [
                f"{d['check']}:{d['action']}" for d in timeline.guardrails if d["action"] != "pass"
            ]
            with tracing.segment(
                inputs={"question": timeline.question},
                tags=[
                    f"prompt:agent-{self.prompt_version}",
                    f"settings:{self.fingerprint or 'unknown'}",
                    f"model:{self.model_name}",
                    "route:fallback",
                    "outcome:fallback",
                    "guardrail:blocked_input",
                ],
                metadata={
                    "thread_id": thread_id,
                    "question_id": timeline.trace_id,
                    "fallback_reason": "blocked_input",
                    "guardrails": fired,
                },
            ) as segment:
                segment.finish(
                    outputs={"answer": result.text, "outcome": "fallback", "route": "fallback"},
                    tags=[],
                    metadata={},
                )
            problem = tracing.flush()
            timeline.langsmith.append(f"failed: {problem}" if problem else "sent")
        elif self.langsmith is not None:
            timeline.langsmith.append(f"failed: {SKIPPED}")
        timeline.work_ms += (time.perf_counter() - started) * 1000
        return self._close(result, thread_id, timeline)

    def resume(self, paused: Paused, decisions: Decisions) -> AgentResult | Paused:
        """Continue a paused run. A request with no usable decision here is rejected."""
        given = decisions.items() if isinstance(decisions, Mapping) else ()
        answer = {
            "decisions": {
                str(call_id): dict(entry) for call_id, entry in given if isinstance(entry, Mapping)
            }
        }
        timeline = self._timelines.get(paused.thread_id)
        if timeline is not None and timeline.paused_at is not None:
            timeline.waiting_ms += (time.perf_counter() - timeline.paused_at) * 1000
            timeline.paused_at = None
        decided = {
            call_id: str(entry.get("action", "")) for call_id, entry in answer["decisions"].items()
        }
        return self._advance(Command(resume=answer), paused.thread_id, {"decisions": decided})

    def ask(
        self,
        question: str,
        *,
        approver: Approver | None = None,
        thread_id: str | None = None,
    ) -> AgentResult:
        """Run a question to its end. Without an ``approver`` every write is rejected."""
        outcome = self.start(question, thread_id=thread_id)
        while isinstance(outcome, Paused):
            decisions: Decisions = approver(outcome.requests) if approver else {}
            outcome = self.resume(outcome, decisions)
        return outcome

    def _advance(
        self, graph_input: Any, thread_id: str, shown_input: Mapping[str, Any]
    ) -> AgentResult | Paused:
        """Run the graph until it stops, inside one traced stretch of work."""
        timeline = self._timelines.setdefault(
            thread_id,  # resumed by an agent object that did not start the question
            _Timeline(uuid.uuid4().hex, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), ""),
        )
        tags = [
            f"prompt:agent-{self.prompt_version}",
            f"settings:{self.fingerprint or 'unknown'}",
            f"model:{self.model_name}",
        ]
        metadata = {
            "thread_id": thread_id,
            "question_id": timeline.trace_id,
            "prompt_version": self.prompt_version,
            "settings_fingerprint": self.fingerprint,
            "model": self.model_name,
        }
        tracing = self.langsmith if self.langsmith and self.langsmith.available else None
        scope = (
            tracing.segment(inputs=shown_input, tags=tags, metadata=metadata)
            if tracing is not None
            else tracing_off()
        )
        outcome: AgentResult | Paused
        with scope as segment:
            started = time.perf_counter()
            final: dict[str, Any] = self.graph.invoke(graph_input, self._config(thread_id))
            timeline.work_ms += (time.perf_counter() - started) * 1000
            interrupts = final.get("__interrupt__") or ()
            if interrupts:
                outcome = self._paused(thread_id, interrupts[0].value["actions"])
                timeline.paused_at = time.perf_counter()
                segment.finish(
                    outputs={"waiting_for_approval": [r["name"] for r in outcome.requests]},
                    tags=["paused:approval"],
                    metadata={"paused": True},
                )
            else:
                outcome = self._result(final, thread_id, timeline)
                segment.finish(
                    outputs={
                        "answer": outcome.text,
                        "outcome": outcome.outcome,
                        "route": outcome.route,
                    },
                    tags=[f"route:{outcome.route}", f"outcome:{outcome.outcome}"],
                    metadata={
                        "route": outcome.route,
                        "outcome": outcome.outcome,
                        "fallback_reason": outcome.fallback_reason,
                        "path": " > ".join(outcome.path),
                        "steps": outcome.steps,
                        "retries": outcome.retries,
                        "guardrails": [
                            f"{d['check']}:{d['action']}"
                            for d in outcome.guardrails
                            if d["action"] != "pass"
                        ],
                    },
                )
        if tracing is not None:
            problem = tracing.flush()
            timeline.langsmith.append(f"failed: {problem}" if problem else "sent")
        elif self.langsmith is not None:
            timeline.langsmith.append(f"failed: {SKIPPED}")
        if isinstance(outcome, Paused):
            return outcome
        return self._close(outcome, thread_id, timeline)

    @staticmethod
    def _paused(thread_id: str, actions: Sequence[Mapping[str, Any]]) -> Paused:
        return Paused(
            thread_id=thread_id,
            requests=tuple(
                ApprovalRequest(
                    id=str(action["id"]),
                    name=str(action["name"]),
                    server=str(action["server"]),
                    overwrites=bool(action["overwrites"]),
                    arguments=dict(action["arguments"]),
                )
                for action in actions
            ),
        )

    def _result(self, final: Mapping[str, Any], thread_id: str, timeline: _Timeline) -> AgentResult:
        tool_calls = tuple(final["tool_log"])
        by_number = {source["number"]: source for source in final["sources"]}
        input_tokens, output_tokens = _question_usage(final["messages"])
        outcome: Literal["answered", "fallback"] = (
            "answered" if final["outcome"] == "answered" else "fallback"
        )
        return AgentResult(
            outcome=outcome,
            text=final["answer"],
            route=route_of(outcome, tool_calls),
            fallback_reason=final["fallback_reason"],
            citations=tuple(by_number[n] for n in final["citations"] if n in by_number),
            sources=tuple(final["sources"]),
            tool_calls=tool_calls,
            path=tuple(final["path"]),
            steps=final["steps"],
            retries=final["retries"],
            error=final["error"],
            model=self.model_name,
            prompt_version=self.prompt_version,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thread_id=thread_id,
            trace_id=timeline.trace_id,
            settings_fingerprint=self.fingerprint,
            guardrails=(*timeline.guardrails, *final.get("guardrails", [])),
        )

    def _close(self, result: AgentResult, thread_id: str, timeline: _Timeline) -> AgentResult:
        """Write the question's local trace and report how LangSmith tracing went."""
        failed = next((status for status in timeline.langsmith if status != "sent"), "")
        langsmith = failed or ("sent" if timeline.langsmith else "")
        self._timelines.pop(thread_id, None)
        if self.recorder is not None:
            self.recorder.write(
                Trace(
                    version=TRACE_VERSION,
                    trace_id=timeline.trace_id,
                    thread_id=thread_id,
                    started_at=timeline.started_at,
                    duration_ms=round(timeline.work_ms, 1),
                    waiting_ms=round(timeline.waiting_ms, 1),
                    question=timeline.question,
                    answer=result.text,
                    outcome=result.outcome,
                    route=result.route,
                    fallback_reason=result.fallback_reason,
                    steps=result.steps,
                    retries=result.retries,
                    model=result.model,
                    prompt_version=result.prompt_version,
                    settings_fingerprint=self.fingerprint,
                    tokens_estimated=result.model == "rules-v1",
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    nodes=list(timeline.nodes),
                    routing=["start", *result.path, "end"],
                    tools=[
                        ToolEvent(
                            name=call["name"],
                            server=call["server"],
                            access=call["access"],
                            result=call["result"],
                            approval=call["approval"],
                            ms=call["ms"],
                            detail=call["detail"],
                        )
                        for call in result.tool_calls
                    ],
                    langsmith=langsmith,
                    guardrails=[
                        GuardEvent(
                            check=str(d["check"]),
                            stage=str(d["stage"]),
                            action=str(d["action"]),
                            kinds=[str(kind) for kind in d["kinds"]],
                            count=int(d["count"]),
                            detail=str(d["detail"]),
                        )
                        for d in result.guardrails
                    ],
                )
            )
        return replace(result, langsmith=langsmith)


def limits_from(config: AppConfig) -> AgentLimits:
    settings = config.settings.agent
    return AgentLimits(
        max_retries=settings.max_retries,
        max_steps=settings.max_steps,
        escalation_contact=settings.escalation_contact,
    )


def build_agent(
    config: AppConfig, *, model: AgentModel | None = None, toolbox: ToolBox | None = None
) -> Agent:
    """The agent the settings describe. ``model`` and ``toolbox`` can be supplied for tests.

    Raises :class:`PromptError`, :class:`LLMError`, :class:`EmbeddingError`,
    :class:`VectorStoreError`, :class:`ToolBoxError` or :class:`TracingError` when a part
    cannot be built.
    """
    settings = config.settings
    prompt = load_agent_prompt(
        config.resolve(settings.paths.prompts), settings.agent.prompt_version
    )
    return Agent(
        model or build_agent_model(config),
        toolbox or build_toolbox(config),
        system_prompt=prompt.system,
        prompt_version=prompt.version,
        limits=limits_from(config),
        recorder=TraceRecorder(config.resolve(settings.paths.traces)),
        langsmith=build_langsmith(config),
        fingerprint=settings_fingerprint(config),
        guardrails=build_guardrails(config, system_prompts=[prompt.system]),
    )
