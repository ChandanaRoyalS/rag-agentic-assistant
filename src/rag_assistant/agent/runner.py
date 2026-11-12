"""Build the agent from settings and run one question through it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage
from langgraph.graph.state import CompiledStateGraph

from rag_assistant.agent.graph import AgentLimits, build_agent_graph, recursion_limit
from rag_assistant.agent.models import AgentModel, build_agent_model
from rag_assistant.agent.prompts import load_agent_prompt
from rag_assistant.agent.state import AgentState, Source, ToolRecord, initial_state
from rag_assistant.agent.tools import KNOWLEDGE_BASE, ToolBox, build_toolbox
from rag_assistant.config import AppConfig

Route = Literal["direct", "retrieval", "tool", "retrieval+tool", "fallback"]


@dataclass(frozen=True)
class AgentResult:
    outcome: Literal["answered", "fallback"]
    text: str
    route: Route
    fallback_reason: str  # empty unless the outcome is fallback
    citations: tuple[Source, ...]  # the sources the answer cites, in order of use
    sources: tuple[Source, ...]  # every passage retrieved during the run
    tool_calls: tuple[ToolRecord, ...]
    path: tuple[str, ...]  # nodes visited, in order
    steps: int  # model turns
    retries: int  # failures along the way
    error: str  # the last failure, if any
    model: str
    prompt_version: str
    input_tokens: int
    output_tokens: int


def route_of(state: AgentState) -> Route:
    """One word for how the run went, from the tools that actually ran."""
    if state["outcome"] == "fallback":
        return "fallback"
    servers = {record["server"] for record in state["tool_log"] if record["server"]}
    retrieved = KNOWLEDGE_BASE in servers
    other = bool(servers - {KNOWLEDGE_BASE})
    if retrieved and other:
        return "retrieval+tool"
    if retrieved:
        return "retrieval"
    return "tool" if other else "direct"


class Agent:
    """A compiled graph with the limits and labels its results are reported under."""

    def __init__(
        self,
        model: AgentModel,
        toolbox: ToolBox,
        *,
        system_prompt: str,
        prompt_version: str = "v1",
        limits: AgentLimits | None = None,
    ) -> None:
        self.limits = limits or AgentLimits()
        self.model_name = model.name
        self.prompt_version = prompt_version
        self.graph: CompiledStateGraph[AgentState, None, AgentState, AgentState] = (
            build_agent_graph(model, toolbox, system_prompt=system_prompt, limits=self.limits)
        )

    def ask(self, question: str) -> AgentResult:
        if not question.strip():
            raise ValueError("The question is empty.")
        final: dict[str, Any] = self.graph.invoke(
            initial_state(question), {"recursion_limit": recursion_limit(self.limits)}
        )
        state = AgentState(**final)  # type: ignore[typeddict-item]
        by_number = {source["number"]: source for source in state["sources"]}
        usage = [
            message.usage_metadata
            for message in state["messages"]
            if isinstance(message, AIMessage) and message.usage_metadata
        ]
        return AgentResult(
            outcome="answered" if state["outcome"] == "answered" else "fallback",
            text=state["answer"],
            route=route_of(state),
            fallback_reason=state["fallback_reason"],
            citations=tuple(by_number[n] for n in state["citations"] if n in by_number),
            sources=tuple(state["sources"]),
            tool_calls=tuple(state["tool_log"]),
            path=tuple(state["path"]),
            steps=state["steps"],
            retries=state["retries"],
            error=state["error"],
            model=self.model_name,
            prompt_version=self.prompt_version,
            input_tokens=sum(int(item.get("input_tokens", 0)) for item in usage),
            output_tokens=sum(int(item.get("output_tokens", 0)) for item in usage),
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
