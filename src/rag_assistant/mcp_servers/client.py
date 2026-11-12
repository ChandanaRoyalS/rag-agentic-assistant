"""Talk to this project's MCP servers with the official SDK's client.

Used by the ``rag-assistant mcp`` commands now and by the agent later. The
part that matters most is :func:`describe_tool`: it decides which tools count
as writes, and it errs toward "write".
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent, Tool

from rag_assistant.mcp_servers import SERVERS

Target = MCPServer | StdioServerParameters | str


def stdio_parameters(server: str, root: Path) -> StdioServerParameters:
    """How to start one of this project's servers as a subprocess speaking over stdio.

    The SDK passes a child only a short list of environment variables. These are
    this project's own servers, so they get the caller's full environment: that is
    where settings overrides and API keys come from.
    """
    if server not in SERVERS:
        raise ValueError(f"Unknown server {server!r}. Choose from: {', '.join(SERVERS)}.")
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_assistant", "mcp", "serve", server],
        cwd=root,
        env=dict(os.environ),
    )


@dataclass(frozen=True)
class ToolInfo:
    name: str
    title: str
    description: str
    access: Literal["read", "write"]
    overwrites: bool  # a write that can change or remove existing data
    input_schema: dict[str, Any]
    output_schema: dict[str, Any] | None


def describe_tool(tool: Tool) -> ToolInfo:
    """Classify a tool from its annotations.

    A tool is a read only when its server says so explicitly with
    ``readOnlyHint: true``. No annotation means write, and so does a missing
    hint. The same goes for ``destructiveHint``, which the protocol defines as
    true unless stated otherwise. Annotations are a server's own description of
    itself, so this is only as trustworthy as the server.
    """
    annotations = tool.annotations
    read_only = annotations is not None and annotations.read_only_hint is True
    additive = annotations is not None and annotations.destructive_hint is False
    return ToolInfo(
        name=tool.name,
        title=tool.title or (annotations.title if annotations and annotations.title else ""),
        description=(tool.description or "").strip(),
        access="read" if read_only else "write",
        overwrites=not read_only and not additive,
        input_schema=dict(tool.input_schema),
        output_schema=dict(tool.output_schema) if tool.output_schema else None,
    )


@dataclass(frozen=True)
class ServerInfo:
    name: str
    version: str
    protocol_version: str
    instructions: str
    tools: list[ToolInfo]


@dataclass(frozen=True)
class ToolOutcome:
    is_error: bool
    text: str  # what a model would read
    data: dict[str, Any] | None  # the structured result, when the tool returns one


async def inspect_server(target: Target) -> ServerInfo:
    """Connect, read what the server says about itself, and list every tool."""
    async with Client(target) as client:
        tools: list[ToolInfo] = []
        cursor: str | None = None
        while True:
            page = await client.list_tools(cursor=cursor)
            tools.extend(describe_tool(tool) for tool in page.tools)
            cursor = page.next_cursor
            if not cursor:
                break
        info = client.server_info
        return ServerInfo(
            name=info.name if info else "",
            version=info.version if info else "",
            protocol_version=client.protocol_version,
            instructions=client.instructions or "",
            tools=tools,
        )


async def call_tool(target: Target, name: str, arguments: dict[str, Any]) -> ToolOutcome:
    async with Client(target) as client:
        result = await client.call_tool(name, arguments)
        text = "\n".join(block.text for block in result.content if isinstance(block, TextContent))
        return ToolOutcome(
            is_error=bool(result.is_error), text=text, data=result.structured_content
        )
