"""The agent as a LangGraph state graph: reason, act, observe, and stop safely.

::

    START -> reason -+-> approval -+-> retrieve      (a tool that changes data: ask a person)
                     |             +-> tools
                     +-> retrieve -+-> reason        (knowledge-base tools)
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

With guardrails, ``retrieve`` and ``tools`` withhold retrieved passages and
remove tool-result lines that address instructions to the assistant, and
``finish`` checks the reply: a harmful or leaking reply goes to ``fallback``,
one that corrects itself or has no supported sentence goes back to ``reason``.

A move that includes a tool marked as a write goes to ``approval`` first.
That node calls LangGraph's ``interrupt``: the run stops there, its state is
saved by the checkpointer, and nothing else happens until someone resumes it
with a decision for each write. ``tools`` runs a write only when the saved
decision for that exact call is approve or edit.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import langsmith as ls
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from rag_assistant.agent.models import CHECK_NOTE, AgentModel, message_text
from rag_assistant.agent.observations import (
    NO_DECISION,
    WRITE_EDITED,
    WRITE_NOT_APPROVED,
    WRITE_REJECTED,
    format_document,
    format_result,
    format_search,
    source_from_document,
    sources_from_search,
)
from rag_assistant.agent.state import AgentState, Decision, FallbackReason, Source, ToolRecord
from rag_assistant.agent.tools import KNOWLEDGE_BASE, AgentTool, ToolBox, ToolBoxError
from rag_assistant.guardrails import OUTPUT_BLOCKED_MESSAGE, GuardDecision, Guardrails, Passage
from rag_assistant.llm.base import LLMError
from rag_assistant.rag.citations import check_citations
from rag_assistant.rag.context import INSUFFICIENT
from rag_assistant.tracing.recorder import NodeEvent

NODES = ("reason", "approval", "retrieve", "tools", "finish", "fallback")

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
    "blocked_output": OUTPUT_BLOCKED_MESSAGE,
}


def fallback_message(reason: str, contact: str) -> str:
    """The fixed reply for a run that could not be completed, with a way to reach a person."""
    opening = FALLBACK_OPENINGS.get(reason, FALLBACK_OPENINGS["retries_exhausted"])
    return (
        f"{opening} For help from a person, write to {contact} and include your question, "
        "or ask me to open a support ticket for you."
    )


@dataclass(frozen=True)
class AgentLimits:
    max_retries: int = 2
    max_steps: int = 6
    escalation_contact: str = "support@calderwick.example"


def _question(state: AgentState) -> str:
    """The user's current question."""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage) and message.name != CHECK_NOTE:
            return message_text(message)
    return ""


def _context(state: AgentState) -> list[str]:
    """What a reply to the current question could lean on: passages and tool results."""
    texts = [source["text"] for source in state["sources"]]
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage) and message.name != CHECK_NOTE:
            break
        if isinstance(message, ToolMessage):
            texts.append(message_text(message))
    return texts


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


def parse_decisions(answer: Any, calls: Sequence[dict[str, Any]]) -> dict[str, Decision]:
    """Decisions for ``calls`` from what the run was resumed with. Fails closed.

    ``answer`` should be ``{"decisions": {call_id: {"action": ..., ...}}}``. A call
    with no entry, an unknown action, or an edit without usable arguments is
    rejected: only an explicit approve or edit lets a write run.
    """
    given = answer.get("decisions") if isinstance(answer, dict) else None
    given = given if isinstance(given, dict) else {}
    decisions: dict[str, Decision] = {}
    for call in calls:
        requested = dict(call.get("args") or {})
        entry = given.get(call["id"])
        entry = entry if isinstance(entry, dict) else {}
        action = entry.get("action")
        reason = str(entry.get("reason") or "").strip()[:300]
        if action == "approve":
            decisions[call["id"]] = Decision(action="approve", arguments=requested, reason="")
        elif action == "edit" and isinstance(entry.get("arguments"), dict):
            edited = dict(entry["arguments"])
            decisions[call["id"]] = Decision(
                action="approve" if edited == requested else "edit", arguments=edited, reason=""
            )
        else:
            decisions[call["id"]] = Decision(
                action="reject",
                arguments=requested,
                reason=reason if action == "reject" else NO_DECISION,
            )
    return decisions


#: Called after every node execution with the conversation's thread ID and what happened.
NodeObserver = Callable[[str, NodeEvent], None]


def _observed(
    name: str, node: Callable[[AgentState], dict[str, Any]], observer: NodeObserver | None
) -> Callable[..., dict[str, Any]]:
    """Wrap a node so that each execution is timed and reported to ``observer``."""
    if observer is None:
        return node

    def timed(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        thread_id = str((config.get("configurable") or {}).get("thread_id", ""))
        started = time.perf_counter()
        status: Literal["ok", "paused", "error"] = "ok"
        update: dict[str, Any] = {}
        try:
            update = node(state)
            return update
        except GraphInterrupt:
            status = "paused"  # the run stops here until someone resumes it
            raise
        except Exception:
            status = "error"
            raise
        finally:
            note = ""
            if name == "reason" and update.get("error") and "messages" not in update:
                note = "model_error"
            elif name == "finish" and "retries" in update:
                note = "reply_rejected"
            usage: Any = {}
            for message in update.get("messages", []) if name == "reason" else []:
                usage = getattr(message, "usage_metadata", None) or {}
            observer(
                thread_id,
                NodeEvent(
                    node=name,
                    ms=round((time.perf_counter() - started) * 1000, 2),
                    status=status,
                    note=note,
                    input_tokens=int(usage.get("input_tokens", 0)),
                    output_tokens=int(usage.get("output_tokens", 0)),
                    tool_calls=len(update.get("tool_log") or []),
                ),
            )

    return timed


def build_agent_graph(
    model: AgentModel,
    toolbox: ToolBox,
    *,
    system_prompt: str,
    limits: AgentLimits | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    observer: NodeObserver | None = None,
    guardrails: Guardrails | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Compile the agent. ``model`` decides, ``toolbox`` acts, ``limits`` say when to stop.

    ``guardrails`` screen what tools return and check the final reply; without
    them neither happens.

    A run that asks for a tool that changes data pauses for approval, which needs
    a ``checkpointer`` to save the paused state and a thread ID on each call.
    ``observer`` is told about every node execution: which node, how long it took,
    and for a model turn the tokens it used.
    """
    limits = limits or AgentLimits()
    guards = guardrails if guardrails is not None and guardrails.active else None
    tools: Sequence[AgentTool] = list(toolbox.tools())
    by_name = {tool.name: tool for tool in tools}

    def is_retrieval(call: dict[str, Any]) -> bool:
        tool = by_name.get(call["name"])
        return tool is not None and tool.server == KNOWLEDGE_BASE

    def undecided_writes(state: AgentState) -> list[dict[str, Any]]:
        """Write calls of the current turn that nobody has decided on yet."""
        return [
            call
            for call in pending_calls(state)
            if (tool := by_name.get(call["name"])) is not None
            and tool.access == "write"
            and call["id"] not in state["decisions"]
        ]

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
        screening: list[GuardDecision] = []
        failures = 0
        error = ""

        for call in calls:
            name, arguments = str(call["name"]), dict(call.get("args") or {})
            tool = by_name.get(name)
            result: Literal["ok", "error", "rejected"] = "ok"
            approval: Literal["", "approved", "edited", "rejected"] = ""
            note = ""
            if tool is not None and tool.access == "write":
                # A write runs only on an explicit approve or edit for this exact call.
                decision = state["decisions"].get(call["id"])
                if decision is None or (
                    decision["action"] == "reject" and decision["reason"] == NO_DECISION
                ):
                    approval, content = "rejected", WRITE_NOT_APPROVED.format(name=name)
                elif decision["action"] == "reject":
                    reason = f": {decision['reason']}" if decision["reason"] else ""
                    approval = "rejected"
                    content = WRITE_REJECTED.format(name=name, reason=reason)
                else:
                    approval = "edited" if decision["action"] == "edit" else "approved"
                    arguments = dict(decision["arguments"])
                    if approval == "edited":
                        as_run = json.dumps(arguments, ensure_ascii=False)
                        note = WRITE_EDITED.format(arguments=as_run) + "\n"
            # Each call is its own run of type "tool" in LangSmith, marked as failed when
            # the tool fails. With tracing off this context manager sends nothing.
            span_details = {
                "server": tool.server if tool else "",
                "access": tool.access if tool else "",
                "approval": approval,
            }
            started = time.perf_counter()
            with ls.trace(name, run_type="tool", inputs=arguments, metadata=span_details) as span:
                if tool is None:
                    content = (
                        f"There is no tool named {name}. "
                        f"The tools are: {', '.join(sorted(by_name))}."
                    )
                    result = "error"
                elif approval == "rejected":
                    result = "rejected"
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
                            data = outcome.data
                            if guards is not None:
                                hits = list(data.get("results") or [])
                                screened = guards.screen_passages(
                                    [str(hit.get("text", "")) for hit in hits]
                                )
                                screening.extend(screened.decisions)
                                data = {**data, "results": [hits[i] for i in screened.kept]}
                            known = [*state["sources"], *new_sources]
                            fresh, shown = sources_from_search(data, known)
                            new_sources.extend(fresh)
                            content = format_search(data, shown)
                        elif name == "get_document" and outcome.data is not None:
                            known = [*state["sources"], *new_sources]
                            source = source_from_document(outcome.data, known)
                            if source["number"] > len(known):
                                new_sources.append(source)
                            content = format_document(
                                source, truncated=bool(outcome.data.get("truncated"))
                            )
                        else:
                            content = note + format_result(outcome.text, outcome.data)
                            if guards is not None:
                                content, found = guards.screen_tool_text(content)
                                screening.extend(found)
                first_line = content.splitlines()[0] if content else f"{name} failed"
                span.end(
                    outputs={"result": content, "outcome": result},
                    error=first_line if result == "error" else None,
                )
            elapsed_ms = (time.perf_counter() - started) * 1000
            if result == "error":
                failures += 1
                error = first_line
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
                    approval=approval,
                    ms=round(elapsed_ms, 1),
                    detail="" if result == "ok" else first_line[:200],
                )
            )

        update: dict[str, Any] = {
            "path": [node],
            "messages": messages,
            "tool_log": records,
            "sources": new_sources,
        }
        if screening:
            update["guardrails"] = [decision.to_json() for decision in screening]
        if failures:
            update["retries"] = state["retries"] + failures
            update["error"] = error
        return update

    def retrieve(state: AgentState) -> dict[str, Any]:
        """Run the knowledge-base calls of this turn; passages become numbered sources."""
        return act(state, [c for c in pending_calls(state) if is_retrieval(c)], "retrieve")

    def run_tools(state: AgentState) -> dict[str, Any]:
        """Run every other tool call of this turn; a write only as its decision allows."""
        return act(state, pending_calls(state), "tools")

    def approval(state: AgentState) -> dict[str, Any]:
        """Pause until a person decides on each tool call that changes data.

        Nothing happens in this node before the pause, so it is safe that LangGraph
        runs it again from the top when the run is resumed.
        """
        calls = undecided_writes(state)
        answer = interrupt(
            {
                "type": "approval_request",
                "actions": [
                    {
                        "id": call["id"],
                        "name": call["name"],
                        "server": by_name[call["name"]].server,
                        "overwrites": by_name[call["name"]].overwrites,
                        "arguments": dict(call.get("args") or {}),
                    }
                    for call in calls
                ],
            }
        )
        return {"path": ["approval"], "decisions": parse_decisions(answer, calls)}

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
            # Both are about this question: the tool log starts empty with each one.
            retrieved = any(record["server"] == KNOWLEDGE_BASE for record in state["tool_log"])
            used_other_tool = any(
                record["server"] not in ("", KNOWLEDGE_BASE) for record in state["tool_log"]
            )
            if check.invalid:
                numbers = ", ".join(f"[{n}]" for n in check.invalid)
                problem = (
                    f"it cites {numbers}, and no passage with that number was retrieved. "
                    "Cite only passages you were given"
                )
            elif retrieved and state["sources"] and not check.cited and not used_other_tool:
                problem = (
                    "it cites no passage, although passages were retrieved. End each sentence "
                    "that uses a passage with its number in square brackets"
                )
            elif guards is None:
                return {
                    "path": ["finish"],
                    "outcome": "answered",
                    "answer": text,
                    "citations": list(check.cited),
                }
            else:
                verdict = guards.check_output(
                    text,
                    question=_question(state),
                    context=_context(state),
                    # Sentences are held to the passages only in a reply written from them alone:
                    # a reply about a ticket may name things no passage contains.
                    passages=(
                        {
                            source["number"]: Passage(
                                source["text"],
                                source["title"],
                                source["section"],
                                source["region"],
                                source["status"],
                            )
                            for source in state["sources"]
                        }
                        if retrieved and not used_other_tool
                        else {}
                    ),
                )
                decided = [decision.to_json() for decision in verdict.decisions]
                if verdict.blocked:
                    return {
                        "path": ["finish"],
                        "fallback_reason": "blocked_output",
                        "guardrails": decided,
                    }
                if not verdict.rejected:
                    final = verdict.text
                    return {
                        "path": ["finish"],
                        "outcome": "answered",
                        "answer": final,
                        "citations": list(check_citations(final, len(state["sources"])).cited),
                        "guardrails": decided,
                    }
                problem = verdict.problem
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
                    "guardrails": decided,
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
    ) -> Literal["approval", "retrieve", "tools", "finish", "reason", "fallback"]:
        if state["fallback_reason"]:
            return "fallback"
        if _last_ai(state) is None or state["error"]:  # the model call failed
            return "fallback" if exhausted(state) else "reason"
        if undecided_writes(state):
            return "approval"  # before anything else in this turn runs
        calls = pending_calls(state)
        if any(is_retrieval(call) for call in calls):
            return "retrieve"
        return "tools" if calls else "finish"

    def after_approval(state: AgentState) -> Literal["retrieve", "tools"]:
        if any(is_retrieval(call) for call in pending_calls(state)):
            return "retrieve"
        return "tools"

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
    builder.add_node("reason", _observed("reason", reason, observer))
    builder.add_node("approval", _observed("approval", approval, observer))
    builder.add_node("retrieve", _observed("retrieve", retrieve, observer))
    builder.add_node("tools", _observed("tools", run_tools, observer))
    builder.add_node("finish", _observed("finish", finish, observer))
    builder.add_node("fallback", _observed("fallback", fallback, observer))

    builder.add_edge(START, "reason")
    builder.add_conditional_edges(
        "reason",
        after_reason,
        {
            "approval": "approval",
            "retrieve": "retrieve",
            "tools": "tools",
            "finish": "finish",
            "reason": "reason",
            "fallback": "fallback",
        },
    )
    builder.add_conditional_edges(
        "approval", after_approval, {"retrieve": "retrieve", "tools": "tools"}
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
    return builder.compile(checkpointer=checkpointer)


def recursion_limit(limits: AgentLimits) -> int:
    """LangGraph's own step ceiling, set high enough that this graph's limits act first."""
    return 5 * (limits.max_steps + limits.max_retries) + 10
