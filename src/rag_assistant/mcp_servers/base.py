"""What both servers share: how a server is created, and a guard on tool arguments."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mcp.server.context import CallNext, HandlerResult, ServerRequestContext
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from rag_assistant import __version__


class UnknownArgumentGuard:
    """Turns a tool call with an argument the tool does not have into an error.

    The SDK validates the arguments a tool declares and silently drops any
    others. For a tool that changes data that is a trap: ``{"priorty": "urgent"}``
    would be accepted and do nothing. This middleware runs before the tool and
    refuses the call instead, naming the arguments the tool does take.
    """

    def __init__(self) -> None:
        self._server: MCPServer | None = None
        self._allowed: dict[str, frozenset[str]] | None = None

    def attach(self, server: MCPServer) -> None:
        self._server = server

    async def _arguments_of(self, tool: str) -> frozenset[str] | None:
        if self._server is None:
            return None
        if self._allowed is None or tool not in self._allowed:
            self._allowed = {
                item.name: frozenset(item.input_schema.get("properties", {}))
                for item in await self._server.list_tools()
            }
        return self._allowed.get(tool)

    async def __call__(
        self, ctx: ServerRequestContext[Any, Any], call_next: CallNext
    ) -> HandlerResult:
        if ctx.method == "tools/call" and ctx.params is not None:
            name = ctx.params.get("name")
            arguments = ctx.params.get("arguments")
            if isinstance(name, str) and isinstance(arguments, Mapping):
                allowed = await self._arguments_of(name)
                if allowed is not None:
                    unknown = sorted(str(key)[:40] for key in arguments if key not in allowed)
                    if unknown:
                        message = (
                            f"Error executing tool {name}: unknown argument"
                            f"{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}. "
                            f"It accepts: {', '.join(sorted(allowed))}. Nothing was done."
                        )
                        return CallToolResult(
                            content=[TextContent(type="text", text=message)], is_error=True
                        )
        return await call_next(ctx)


def new_server(name: str, *, title: str, instructions: str, log_level: str) -> MCPServer:
    """An MCP server with this project's version and the unknown-argument guard installed."""
    guard = UnknownArgumentGuard()
    server = MCPServer(
        name,
        title=title,
        instructions=instructions,
        version=__version__,
        log_level=log_level,  # type: ignore[arg-type]  # validated by the settings model
        middleware=[guard],
    )
    guard.attach(server)
    return server
