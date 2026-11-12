"""The agent's tools: what the MCP servers offer, in the shape the agent needs.

This is the small adapter between MCP and the agent. A :class:`ToolBox` lists
the tools (name, description, argument schema, and whether each one reads or
writes) and calls them. :class:`McpToolBox` does both through the MCP SDK's
client, either against servers running inside this process or against servers
started as separate programs.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from rag_assistant.config import AppConfig

T = TypeVar("T")

#: The server whose tools count as retrieval. Its results become citable sources.
KNOWLEDGE_BASE = "knowledge-base"


class ToolBoxError(RuntimeError):
    """The tools could not be listed or a server could not be reached."""


@dataclass(frozen=True)
class AgentTool:
    name: str
    server: str
    description: str
    input_schema: dict[str, Any]
    access: Literal["read", "write"]
    overwrites: bool = False  # a write that can change or remove existing data

    def for_model(self) -> dict[str, Any]:
        """The tool definition sent to the model."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass(frozen=True)
class ToolResult:
    is_error: bool
    text: str  # what the tool returned as text
    data: dict[str, Any] | None  # the structured result, when there is one


class ToolBox(Protocol):
    def tools(self) -> Sequence[AgentTool]:
        """Every tool the agent may ask for."""

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run one tool. A tool's own failure comes back as ``is_error``, not an exception."""


def _run(coroutine: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion from synchronous code.

    Graph nodes here are plain functions. When they are themselves called from
    inside a running event loop, the coroutine runs on a thread of its own.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    box: dict[str, Any] = {}

    def work() -> None:
        try:
            box["value"] = asyncio.run(coroutine)
        except BaseException as exc:
            box["error"] = exc

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]  # type: ignore[no-any-return]


class McpToolBox:
    """Tools served by MCP servers, reached with the SDK's client.

    ``targets`` maps a server's name to how to reach it: a server object (it
    is then run inside this process) or the parameters for starting it as a
    program. Each call opens a connection, makes the call and closes it.
    """

    def __init__(self, targets: Mapping[str, Any]) -> None:
        self._targets = dict(targets)
        self._tools: dict[str, AgentTool] | None = None

    @property
    def targets(self) -> Mapping[str, Any]:
        """How each server is reached, by server name."""
        return dict(self._targets)

    def tools(self) -> Sequence[AgentTool]:
        return list(self._discover().values())

    def _discover(self) -> dict[str, AgentTool]:
        if self._tools is None:
            from rag_assistant.mcp_servers.client import inspect_server

            found: dict[str, AgentTool] = {}
            for server, target in self._targets.items():
                try:
                    info = _run(inspect_server(target))
                except Exception as exc:
                    raise ToolBoxError(f"The {server} tools could not be listed.") from exc
                for tool in info.tools:
                    if tool.name in found:
                        raise ToolBoxError(
                            f"Two servers offer a tool named {tool.name}: "
                            f"{found[tool.name].server} and {server}."
                        )
                    found[tool.name] = AgentTool(
                        name=tool.name,
                        server=server,
                        description=tool.description,
                        input_schema=tool.input_schema,
                        access=tool.access,
                        overwrites=tool.overwrites,
                    )
            self._tools = found
        return self._tools

    def call(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        from rag_assistant.mcp_servers.client import call_tool

        tool = self._discover().get(name)
        if tool is None:
            raise ToolBoxError(f"There is no tool named {name}.")
        try:
            outcome = _run(call_tool(self._targets[tool.server], name, arguments))
        except Exception as exc:
            raise ToolBoxError(f"The {tool.server} server could not be reached.") from exc
        return ToolResult(is_error=outcome.is_error, text=outcome.text, data=outcome.data)


def build_toolbox(config: AppConfig) -> McpToolBox:
    """The two MCP servers of this project, reached as ``agent.mcp_transport`` says.

    Raises :class:`EmbeddingError` or :class:`VectorStoreError` when a selected
    live provider is missing its key (in-process only; a separate program
    reports that itself when it starts).
    """
    from rag_assistant.mcp_servers import SERVERS

    if config.settings.agent.mcp_transport == "stdio":
        from rag_assistant.mcp_servers.client import stdio_parameters

        return McpToolBox({name: stdio_parameters(name, config.root) for name in SERVERS})

    from rag_assistant.mcp_servers.knowledge_base import (
        build_knowledge_base_server,
        knowledge_base_from_config,
    )
    from rag_assistant.mcp_servers.ticketing import build_ticketing_server
    from rag_assistant.tickets import TicketStore

    paths = config.settings.paths
    store = TicketStore(config.resolve(paths.tickets), seed_path=config.resolve(paths.tickets_seed))
    return McpToolBox(
        {
            KNOWLEDGE_BASE: build_knowledge_base_server(knowledge_base_from_config(config)),
            "ticketing": build_ticketing_server(store),
        }
    )
