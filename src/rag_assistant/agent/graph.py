"""The agent as a LangGraph state graph: reason, act, observe, and stop safely.

::

    START -> reason -+-> retrieve -+-> reason        (knowledge-base tools)
                     |             +-> tools
                     +-> tools ------> reason        (every other MCP tool)
                     +-> finish -+---> END           (the reply passed its checks)
                     |           +---> reason        (it did not: try again)
                     +-> reason                      (the model call failed: try again)
                     +-> fallback ---> END           (limits reached, or nothing to answer from)

``reason`` asks the model for the next move. A conditional edge reads that move
and picks the route: knowledge-base calls go to ``retrieve``, other tool calls
to ``tools``, and a reply with no tool call to ``finish``. Tool results go back
to ``reason``, which is the observe step. Every failure adds to ``retries``;
past ``agent.max_retries``, or after ``agent.max_steps`` model turns, the run
goes to ``fallback``, which writes a fixed, safe message with no model call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from rag_assistant.agent.models import CHECK_NOTE, AgentModel, message_text
from rag_assistant.agent.observations import (
    WRITE_REFUSED,
    format_document,
    format_result,
    format_search,
    source_from_document,
    sources_from_search,
)
from rag_assistant.agent.state import AgentState, FallbackReason, Source, ToolRecord
from rag_assistant.agent.tools import KNOWLEDGE_BASE, AgentTool, ToolBox, ToolBoxError
from rag_assistant.llm.base import LLMError
from rag_assistant.rag.citations import check_citations
from rag_assistant.rag.context import INSUFFICIENT

NODES = ("reason", "retrieve", "tools", "finish", "fallback")

FALLBACK_OPENINGS: dict[str, str] = {
    "not_covered": "I could not find an answer to that in the knowledge base, so I will not guess.",
    "retries_exhausted": (
        "I ran into repeated problems while working on that, so I am stopping here "
        "instead of giving you an answer I cannot stand behind."
    ),
    "step_limit": (
        "I could not get to a reliable answer in the number of steps I am allowed, "
        "so I am stopping here."
    ),
    "model_unavailable": "The assistant is not available right now.",
}


def fallback_message(reason: str, contact: str) -> str:
    """The fixed reply for a run that could not be completed, with a way to reach a person."""
    opening = FALLBACK_OPENINGS.get(reason, FALLBACK_OPENINGS["retries_exhausted"])
    return (
        f"{opening} For help from a person, write to {contact} and include your question; "
        "the support team can also open a ticket for you."
    )


@dataclass(frozen=True)
class AgentLimits:
    max_retries: int = 2
    max_steps: int = 6
    escalation_contact: str = "support@calderwick.example"


def _last_ai(state: AgentState) -> AIMessage | None:
    """The model turn the run is currently acting on, if the last model call succeeded."""
    for message in reversed(state["messages"]):
        if isinstance(message, AIMessage):
            return message
        if isinstance(message, HumanMessage):
            return None
    return None


def pending_calls(state: AgentState) -> list[dict[str, Any]]:
    """Tool calls of the current model turn that have no result yet."""
    turn = _last_ai(state)
    if turn is None:
        return []
    answered = {
        message.tool_call_id for message in state["messages"] if isinstance(message, ToolMessage)
    }
    return [dict(call) for call in turn.tool_calls if call["id"] not in answered]


def build_agent_graph(
    model: AgentModel,
    toolbox: ToolBox,
    *,
    system_prompt: str,
    limits: AgentLimits | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Compile the agent. ``model`` decides, ``toolbox`` acts, ``limits`` say when to stop."""
    limits = limits or AgentLimits()
    tools: Sequence[AgentTool] = list(toolbox.tools())
    by_name = {tool.name: tool for tool in tools}

    def is_retrieval(call: dict[str, Any]) -> bool:
        tool = by_name.get(call["name"])
        return tool is not None and tool.server == KNOWLEDGE_BASE

    # ------------------------------------------------------------------ #
    # Nodes
    # ------------------------------------------------------------------ #

    def reason(state: AgentState) -> dict[str, Any]:
        """Ask the model for the next move: tool calls, or the final reply."""
        if state["steps"] >= limits.max_steps:
            return {"path": ["reason"], "fallback_reason": "step_limit"}
        try:
            reply = model.respond(system_prompt, state["messages"], tools)
        except LLMError as exc:
            update: dict[str, Any] = {
                "path": ["reason"],
                "retries": state["retries"] + 1,
                "error": str(exc),
            }
            if not exc.retryable:
                update["fallback_reason"] = "model_unavailable"
            return update
        return {"path": ["reason"], "messages": [reply], "steps": state["steps"] + 1, "error": ""}

    def act(state: AgentState, calls: Sequence[dict[str, Any]], node: str) -> dict[str, Any]:
        """Run tool calls and turn each result into a message the model reads next."""
        messages: list[ToolMessage] = []
        records: list[ToolRecord] = []
        new_sources: list[Source] = []
        failures = 0
        error = ""

        for call in calls:
            name, arguments = str(call["name"]), dict(call.get("args") or {})
            tool = by_name.get(name)
            result: Literal["ok", "error", "refused"] = "ok"
            if tool is None:
                content = (
                    f"There is no tool named {name}. The tools are: {', '.join(sorted(by_name))}."
                )
                result = "error"
            elif tool.access == "write":
                content = WRITE_REFUSED.format(name=name)
                result = "refused"
            else:
                try:
                    outcome = toolbox.call(name, arguments)
                except ToolBoxError as exc:
                    content, result = str(exc), "error"
                else:
                    if outcome.is_error:
                        content = outcome.text or f"{name} reported an error."
                        result = "error"
                    elif name == "search_knowledge_base" and outcome.data is not None:
                        known = [*state["sources"], *new_sources]
                        fresh, shown = sources_from_search(outcome.data, known)
                        new_sources.extend(fresh)
                        content = format_search(outcome.data, shown)
                    elif name == "get_document" and outcome.data is not None:
                        known = [*state["sources"], *new_sources]
                        source = source_from_document(outcome.data, known)
                        if source["number"] > len(known):
                            new_sources.append(source)
                        content = format_document(
                            source, truncated=bool(outcome.data.get("truncated"))
                        )
                    else:
                        content = format_result(outcome.text, outcome.data)
            if result == "error":
                failures += 1
                error = content.splitlines()[0] if content else f"{name} failed"
            messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=call["id"],
                    name=name,
                    status="error" if result == "error" else "success",
                )
            )
            records.append(
                ToolRecord(
                    step=state["steps"],
                    server=tool.server if tool else "",
                    name=name,
                    access=tool.access if tool else "read",
                    arguments=arguments,
                    result=result,
                    detail="" if result == "ok" else content.splitlines()[0][:200],
                )
            )

        update: dict[str, Any] = {
            "path": [node],
            "messages": messages,
            "tool_log": records,
            "sources": new_sources,
        }
        if failures:
            update["retries"] = state["retries"] + failures
            update["error"] = error
        return update

    def retrieve(state: AgentState) -> dict[str, Any]:
        """Run the knowledge-base calls of this turn; passages become numbered sources."""
        return act(state, [c for c in pending_calls(state) if is_retrieval(c)], "retrieve")

    def run_tools(state: AgentState) -> dict[str, Any]:
        """Run every other tool call of this turn. Tools that change data are refused."""
        return act(state, pending_calls(state), "tools")

    def finish(state: AgentState) -> dict[str, Any]:
        """Check the model's final reply before anyone sees it."""
        turn = _last_ai(state)
        text = message_text(turn) if turn is not None else ""
        stop = str(turn.response_metadata.get("stop_reason", "")) if turn is not None else ""

        if INSUFFICIENT in text or stop == "refusal":
            return {"path": ["finish"], "fallback_reason": "not_covered"}

        problem = ""
        if stop == "max_tokens":
            problem = "it was cut off before it finished. Write a shorter reply"
        elif not text:
            problem = "it was empty. Write the reply"
        else:
            check = check_citations(text, len(state["sources"]))
            used_other_tool = any(
                record["result"] == "ok" and record["server"] != KNOWLEDGE_BASE
                for record in state["tool_log"]
            )
            if check.invalid:
                numbers = ", ".join(f"[{n}]" for n in check.invalid)
                problem = (
                    f"it cites {numbers}, and no passage with that number was retrieved. "
                    "Cite only passages you were given"
                )
            elif state["sources"] and not check.cited and not used_other_tool:
                problem = (
                    "it cites no passage, although passages were retrieved. End each sentence "
                    "that uses a passage with its number in square brackets"
                )
            else:
                return {
                    "path": ["finish"],
                    "outcome": "answered",
                    "answer": text,
                    "citations": list(check.cited),
                }

        note = HumanMessage(
            name=CHECK_NOTE,
            content=(
                f"[Automatic check] Your reply was not shown to the user: {problem}, "
                f"or reply with exactly {INSUFFICIENT}."
            ),
        )
        return {
            "path": ["finish"],
            "messages": [note],
            "retries": state["retries"] + 1,
            "error": f"reply rejected: {problem.split('.')[0]}",
        }

    def fallback(state: AgentState) -> dict[str, Any]:
        """Stop safely: a fixed message that offers a way to reach a person. No model call."""
        reason_for: FallbackReason = state["fallback_reason"] or "retries_exhausted"
        return {
            "path": ["fallback"],
            "outcome": "fallback",
            "fallback_reason": reason_for,
            "answer": fallback_message(reason_for, limits.escalation_contact),
            "citations": [],
        }

    # ------------------------------------------------------------------ #
    # Routing
    # ------------------------------------------------------------------ #

    def exhausted(state: AgentState) -> bool:
        return state["retries"] > limits.max_retries

    def after_reason(
        state: AgentState,
    ) -> Literal["retrieve", "tools", "finish", "reason", "fallback"]:
        if state["fallback_reason"]:
            return "fallback"
        if _last_ai(state) is None or state["error"]:  # the model call failed
            return "fallback" if exhausted(state) else "reason"
        calls = pending_calls(state)
        if any(is_retrieval(call) for call in calls):
            return "retrieve"
        return "tools" if calls else "finish"

    def after_retrieve(state: AgentState) -> Literal["tools", "reason", "fallback"]:
        if pending_calls(state):
            return "tools"  # the same turn also asked for other tools
        return "fallback" if exhausted(state) else "reason"

    def after_tools(state: AgentState) -> Literal["reason", "fallback"]:
        return "fallback" if exhausted(state) else "reason"

    def after_finish(state: AgentState) -> Literal["end", "reason", "fallback"]:
        if state["outcome"] == "answered":
            return "end"
        if state["fallback_reason"] or exhausted(state):
            return "fallback"
        return "reason"

    # ------------------------------------------------------------------ #
    # Wiring
    # ------------------------------------------------------------------ #

    builder = StateGraph(AgentState)
    builder.add_node("reason", reason)
    builder.add_node("retrieve", retrieve)
    builder.add_node("tools", run_tools)
    builder.add_node("finish", finish)
    builder.add_node("fallback", fallback)

    builder.add_edge(START, "reason")
    builder.add_conditional_edges(
        "reason",
        after_reason,
        {
            "retrieve": "retrieve",
            "tools": "tools",
            "finish": "finish",
            "reason": "reason",
            "fallback": "fallback",
        },
    )
    builder.add_conditional_edges(
        "retrieve", after_retrieve, {"tools": "tools", "reason": "reason", "fallback": "fallback"}
    )
    builder.add_conditional_edges(
        "tools", after_tools, {"reason": "reason", "fallback": "fallback"}
    )
    builder.add_conditional_edges(
        "finish", after_finish, {"end": END, "reason": "reason", "fallback": "fallback"}
    )
    builder.add_edge("fallback", END)
    return builder.compile()


def recursion_limit(limits: AgentLimits) -> int:
    """LangGraph's own step ceiling, set high enough that this graph's limits act first."""
    return 4 * (limits.max_steps + limits.max_retries) + 10
