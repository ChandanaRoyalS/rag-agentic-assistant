"""Build the agent from settings and run questions through it, pausing for approval."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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


class Agent:
    """A compiled graph, its checkpointer, and the labels its results are reported under.

    One :class:`Agent` can hold many conversations, each under its own thread ID.
    ``start`` runs a question until it is answered or pauses for approval;
    ``resume`` continues a paused one; ``ask`` does both, asking ``approver``
    whenever the run pauses.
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
    ) -> None:
        self.limits = limits or AgentLimits()
        self.model_name = model.name
        self.prompt_version = prompt_version
        self.graph: CompiledStateGraph[AgentState, None, AgentState, AgentState] = (
            build_agent_graph(
                model,
                toolbox,
                system_prompt=system_prompt,
                limits=self.limits,
                checkpointer=checkpointer or InMemorySaver(),
            )
        )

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
        return self._advance(next_question(question), thread_id)

    def resume(self, paused: Paused, decisions: Decisions) -> AgentResult | Paused:
        """Continue a paused run. A request with no usable decision here is rejected."""
        given = decisions.items() if isinstance(decisions, Mapping) else ()
        answer = {
            "decisions": {
                str(call_id): dict(entry) for call_id, entry in given if isinstance(entry, Mapping)
            }
        }
        return self._advance(Command(resume=answer), paused.thread_id)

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

    def _advance(self, graph_input: Any, thread_id: str) -> AgentResult | Paused:
        final: dict[str, Any] = self.graph.invoke(graph_input, self._config(thread_id))
        interrupts = final.get("__interrupt__") or ()
        if interrupts:
            actions = interrupts[0].value["actions"]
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
        )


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
    :class:`VectorStoreError` or :class:`ToolBoxError` when a part cannot be built.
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
    )
