"""The agent's graph as a Mermaid diagram, generated from the compiled graph itself."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag_assistant.agent.graph import NODES, build_agent_graph
from rag_assistant.agent.models import ScriptedAgentModel
from rag_assistant.agent.tools import AgentTool, ToolResult

HEADER = """\
# Agent graph

Generated from the compiled LangGraph graph by `rag-assistant agent graph`. Do not edit by
hand: a test fails when this file and the code disagree. Dashed lines are conditional edges.

| Node | What it does |
|------|--------------|
| `reason` | Asks the model for the next move: tool calls, or the final reply |
| `approval` | Pauses the run (a LangGraph interrupt) until a person decides on each write |
| `retrieve` | Runs knowledge-base tool calls; the passages become numbered, citable sources |
| `tools` | Runs every other MCP tool call. A call that changes data runs only if it was approved |
| `finish` | Checks the final reply: every citation must point at a retrieved passage |
| `fallback` | Fixed, safe message that says how to reach a person. No model call |

| From | To | When |
|------|----|------|
| `reason` | `approval` | the model asked for a tool that changes data |
| `reason` | `retrieve` | the model asked for a knowledge-base tool, and for no write |
| `reason` | `tools` | the model asked only for other tools that read |
| `approval` | `retrieve`, `tools` | the run was resumed with a decision for each write |
| `reason` | `finish` | the model replied without asking for a tool |
| `reason` | `reason` | the model call failed and retries remain |
| `reason` | `fallback` | the step limit is reached, the model is unavailable, or retries ran out |
| `retrieve` | `tools` | the same model turn also asked for other tools |
| `retrieve`, `tools` | `reason` | the results are ready for the model to read |
| `retrieve`, `tools` | `fallback` | too many tool calls failed |
| `finish` | end | the reply passed its checks |
| `finish` | `reason` | the reply failed a check and retries remain |
| `finish` | `fallback` | the model said the sources do not cover the question, or retries ran out |
"""


class _NoTools:
    def tools(self) -> Sequence[AgentTool]:
        return []

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        raise NotImplementedError


def edges() -> list[tuple[str, str, bool]]:
    """Every edge of the compiled graph as ``(from, to, conditional)``, in a fixed order.

    The edges do not depend on which model or tools the graph is built with.
    """
    graph = build_agent_graph(ScriptedAgentModel([]), _NoTools(), system_prompt="").get_graph()
    order = {name: index for index, name in enumerate(("__start__", *NODES, "__end__"))}
    found = {(edge.source, edge.target, bool(edge.conditional)) for edge in graph.edges}
    return sorted(found, key=lambda edge: (order.get(edge[0], 99), order.get(edge[1], 99)))


def mermaid() -> str:
    """Mermaid source drawn from the graph's own edges: solid for fixed, dashed for conditional."""

    def label(name: str) -> str:
        return {"__start__": "start([Start])", "__end__": "stop([End])"}.get(name, name)

    lines = ["flowchart TD"]
    for source, target, conditional in edges():
        arrow = "-.->" if conditional else "-->"
        lines.append(f"    {label(source)} {arrow} {label(target)}")
    return "\n".join(lines)


def diagram_markdown() -> str:
    return f"{HEADER}\n```mermaid\n{mermaid()}\n```\n"
