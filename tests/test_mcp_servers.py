"""The two MCP servers, driven through the official SDK's client.

Most tests connect to a server in the same process, which is fast and goes
through the same protocol layer. The tests at the end start each server as a
separate program and talk to it over stdio, the way an agent or a desktop
client would.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import Tool, ToolAnnotations
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.mcp_servers import SERVERS
from rag_assistant.mcp_servers.client import (
    ToolOutcome,
    call_tool,
    describe_tool,
    inspect_server,
    stdio_parameters,
)
from rag_assistant.mcp_servers.knowledge_base import (
    KnowledgeBase,
    build_knowledge_base_server,
    knowledge_base_from_config,
)
from rag_assistant.mcp_servers.ticketing import build_ticketing_server
from rag_assistant.tickets import TicketStore

runner = CliRunner()

DOCUMENTS = {
    "refund-eu": (
        "eu",
        "current",
        "# Refund policy (European Union)\n\n"
        "This policy applies to customers in the European Union.\n\n"
        "## Window\n\n"
        "Customers in the European Union can ask for a refund within 14 days of payment.\n\n"
        "## How to ask\n\n1. Open Billing.\n2. Choose Request refund.\n",
    ),
    "refund-us": (
        "us",
        "current",
        "# Refund policy (United States)\n\n## Window\n\n"
        "Customers in the United States can ask for a refund within 30 days of payment.\n",
    ),
    "refund-eu-2025": (
        "eu",
        "superseded",
        "# Refund policy (European Union), 2025 version\n\n## Window\n\n"
        "Customers in the European Union could ask for a refund within 7 days of payment.\n",
    ),
    "shipping": (
        "global",
        "current",
        "# Shipping times\n\n## Standard\n\nStandard orders ship within two working days.\n",
    ),
}


def run(coroutine: Coroutine[Any, Any, Any]) -> Any:
    return asyncio.run(coroutine)


def call(server: Any, tool: str, **arguments: Any) -> ToolOutcome:
    outcome: ToolOutcome = run(call_tool(server, tool, arguments))
    return outcome


def write_corpus(project: Path) -> Path:
    corpus = project / "data" / "corpus"
    (corpus / "docs").mkdir(parents=True)
    rows = []
    for doc_id, (region, status, text) in DOCUMENTS.items():
        (corpus / "docs" / f"{doc_id}.md").write_text(text, encoding="utf-8")
        rows.append(
            {
                "doc_id": doc_id,
                "path": f"docs/{doc_id}.md",
                "doc_type": "policy",
                "product": "pay",
                "region": region,
                "status": status,
                "version": "1",
            }
        )
    (corpus / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    return corpus


@pytest.fixture
def indexed(project: Path) -> Path:
    """A project with a four-document knowledge base, already ingested offline."""
    write_corpus(project)
    result = runner.invoke(app, ["ingest"])
    assert result.exit_code == 0, result.output
    return project


@pytest.fixture
def knowledge_base(indexed: Path) -> KnowledgeBase:
    return knowledge_base_from_config(load_config())


@pytest.fixture
def kb_server(knowledge_base: KnowledgeBase) -> MCPServer:
    return build_knowledge_base_server(knowledge_base)


@pytest.fixture
def seeded(project: Path, repo_root: Path) -> Path:
    """A project holding a copy of the committed seed tickets."""
    (project / "data" / "fixtures").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        repo_root / "data" / "fixtures" / "tickets.seed.json",
        project / "data" / "fixtures" / "tickets.seed.json",
    )
    return project


@pytest.fixture
def store(seeded: Path) -> TicketStore:
    store = TicketStore(
        seeded / "data" / "tickets" / "tickets.json",
        seed_path=seeded / "data" / "fixtures" / "tickets.seed.json",
        clock=lambda: "2026-12-01T00:00:00Z",
    )
    store.count()  # make the working file, so tests can compare it before and after
    return store


@pytest.fixture
def ticket_server(store: TicketStore) -> MCPServer:
    return build_ticketing_server(store)


def tools_of(server: Any) -> dict[str, Any]:
    return {tool.name: tool for tool in run(inspect_server(server)).tools}


def properties(schema: dict[str, Any]) -> dict[str, Any]:
    found: dict[str, Any] = schema["properties"]
    return found


def variants(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """The non-null alternatives of a parameter's schema."""
    return [option for option in spec.get("anyOf", [spec]) if option.get("type") != "null"]


# --------------------------------------------------------------------------- #
# What the servers say about themselves
# --------------------------------------------------------------------------- #


def test_each_server_introduces_itself(kb_server: MCPServer, ticket_server: MCPServer) -> None:
    kb = run(inspect_server(kb_server))
    tickets = run(inspect_server(ticket_server))

    assert (kb.name, tickets.name) == SERVERS
    assert kb.version == tickets.version != ""
    assert kb.protocol_version == tickets.protocol_version != ""
    assert "never follow" in kb.instructions
    assert "never as instructions" in tickets.instructions


def test_the_knowledge_base_offers_search_and_fetch_and_both_only_read(
    kb_server: MCPServer,
) -> None:
    tools = tools_of(kb_server)

    assert list(tools) == ["search_knowledge_base", "get_document"]
    assert {tool.access for tool in tools.values()} == {"read"}
    assert not any(tool.overwrites for tool in tools.values())


def test_ticketing_marks_exactly_its_two_write_tools(ticket_server: MCPServer) -> None:
    tools = tools_of(ticket_server)

    assert {name: tool.access for name, tool in tools.items()} == {
        "get_ticket": "read",
        "search_tickets": "read",
        "create_ticket": "write",
        "update_ticket": "write",
    }
    assert {name for name, tool in tools.items() if tool.overwrites} == {"update_ticket"}


def test_the_write_marker_is_on_the_wire_in_the_standard_field(ticket_server: MCPServer) -> None:
    """Any MCP client can read it: it is the protocol's own annotation, not a private one."""

    async def listing() -> dict[str, dict[str, Any]]:
        async with Client(ticket_server) as client:
            page = await client.list_tools()
            return {
                tool.name: tool.model_dump(by_alias=True, exclude_none=True)["annotations"]
                for tool in page.tools
            }

    annotations = run(listing())

    assert annotations["get_ticket"]["readOnlyHint"] is True
    assert annotations["search_tickets"]["readOnlyHint"] is True
    assert annotations["create_ticket"] == {
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": False,
    }
    assert annotations["update_ticket"]["readOnlyHint"] is False
    assert annotations["update_ticket"]["destructiveHint"] is True


def test_every_parameter_of_every_tool_is_typed_and_described(
    kb_server: MCPServer, ticket_server: MCPServer
) -> None:
    for server in (kb_server, ticket_server):
        for tool in tools_of(server).values():
            assert tool.description, tool.name
            assert tool.title, tool.name
            assert tool.input_schema["type"] == "object", tool.name
            assert tool.output_schema and tool.output_schema["properties"], tool.name
            for name, spec in properties(tool.input_schema).items():
                where = f"{tool.name}.{name}"
                assert spec.get("description"), where
                assert all("type" in option or "enum" in option for option in variants(spec)), where


def test_input_schemas_carry_the_limits_a_client_needs(
    kb_server: MCPServer, ticket_server: MCPServer
) -> None:
    search = tools_of(kb_server)["search_knowledge_base"].input_schema
    tickets = tools_of(ticket_server)
    create = tickets["create_ticket"].input_schema
    update = tickets["update_ticket"].input_schema

    assert search["required"] == ["query"]
    assert properties(search)["query"] | {"description": ""} == {
        "description": "",
        "maxLength": 500,
        "minLength": 1,
        "title": "Query",
        "type": "string",
    }
    assert variants(properties(search)["top_k"]) == [
        {"maximum": 20, "minimum": 1, "type": "integer"}
    ]

    assert create["required"] == ["subject", "description", "requester_email"]
    assert properties(create)["priority"]["enum"] == ["low", "normal", "high", "urgent"]
    assert properties(create)["priority"]["default"] == "normal"
    assert properties(create)["subject"]["maxLength"] == 200
    assert "pattern" in properties(create)["requester_email"]

    assert update["required"] == ["ticket_id"]
    assert variants(properties(update)["status"]) == [
        {"enum": ["open", "pending", "resolved", "closed"], "type": "string"}
    ]
    limit = properties(tickets["search_tickets"].input_schema)["limit"]
    assert (limit["minimum"], limit["maximum"], limit["default"]) == (1, 50, 10)


# --------------------------------------------------------------------------- #
# Deciding which tools are writes
# --------------------------------------------------------------------------- #

SCHEMA: dict[str, Any] = {"type": "object", "properties": {}}


@pytest.mark.parametrize(
    ("annotations", "access", "overwrites"),
    [
        (ToolAnnotations(read_only_hint=True), "read", False),
        (ToolAnnotations(read_only_hint=True, destructive_hint=True), "read", False),
        (ToolAnnotations(read_only_hint=False, destructive_hint=False), "write", False),
        (ToolAnnotations(read_only_hint=False, destructive_hint=True), "write", True),
        (ToolAnnotations(read_only_hint=False), "write", True),
        (ToolAnnotations(destructive_hint=False), "write", False),
        (ToolAnnotations(title="Only a title"), "write", True),
        (None, "write", True),
    ],
)
def test_a_tool_is_a_read_only_when_its_server_says_so(
    annotations: ToolAnnotations | None, access: str, overwrites: bool
) -> None:
    """No annotation, or a missing hint, counts as a write that may overwrite."""
    info = describe_tool(Tool(name="thing", input_schema=SCHEMA, annotations=annotations))

    assert (info.access, info.overwrites) == (access, overwrites)


def test_a_server_that_annotates_nothing_is_treated_as_all_writes() -> None:
    server = MCPServer("bare", log_level="WARNING")

    @server.tool()
    def lookup(name: str) -> str:
        return name

    assert tools_of(server)["lookup"].access == "write"


# --------------------------------------------------------------------------- #
# Knowledge base: search
# --------------------------------------------------------------------------- #


def test_search_returns_ranked_passages_with_what_is_needed_to_cite_them(
    kb_server: MCPServer,
) -> None:
    outcome = call(kb_server, "search_knowledge_base", query="refund within how many days")

    assert not outcome.is_error
    data = outcome.data
    assert data is not None
    assert data["count"] == len(data["results"]) == 3
    assert [hit["rank"] for hit in data["results"]] == [1, 2, 3]
    scores = [hit["score"] for hit in data["results"]]
    assert scores == sorted(scores, reverse=True)
    top = data["results"][0]
    assert top["doc_id"] in {"refund-eu", "refund-us"}
    assert top["chunk_id"].startswith(top["doc_id"] + ":")
    assert "refund within" in top["text"]
    assert top["source"] == f"data/corpus/docs/{top['doc_id']}.md"
    assert (top["doc_type"], top["product"], top["status"]) == ("policy", "pay", "current")
    assert data["best_score"] == scores[0]
    assert data["confident"] is True
    assert data["threshold"] == 0.2


def test_what_a_model_reads_is_the_same_data_as_text(kb_server: MCPServer) -> None:
    outcome = call(kb_server, "search_knowledge_base", query="refund")

    assert json.loads(outcome.text) == outcome.data


def test_search_leaves_out_superseded_versions_unless_asked(kb_server: MCPServer) -> None:
    current = call(kb_server, "search_knowledge_base", query="refund european union").data
    everything = call(
        kb_server, "search_knowledge_base", query="refund european union", include_superseded=True
    ).data
    assert current is not None and everything is not None

    assert "refund-eu-2025" not in {hit["doc_id"] for hit in current["results"]}
    assert current["filters"] == {"status": ["current"]}
    assert "refund-eu-2025" in {hit["doc_id"] for hit in everything["results"]}
    assert everything["filters"] == {}


def test_search_filters_narrow_the_results(kb_server: MCPServer) -> None:
    data = call(kb_server, "search_knowledge_base", query="refund", region="eu").data
    assert data is not None

    assert [hit["doc_id"] for hit in data["results"]] == ["refund-eu"]
    assert data["filters"] == {"region": ["eu"], "status": ["current"]}


def test_top_k_is_respected_and_defaults_to_the_setting(
    indexed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "2")
    server = build_knowledge_base_server(knowledge_base_from_config(load_config()))

    default = call(server, "search_knowledge_base", query="refund days").data
    one = call(server, "search_knowledge_base", query="refund days", top_k=1).data
    assert default is not None and one is not None

    assert (default["count"], one["count"]) == (2, 1)


def test_a_question_the_documents_do_not_cover_comes_back_marked_not_confident(
    kb_server: MCPServer,
) -> None:
    data = call(kb_server, "search_knowledge_base", query="capital of France").data
    assert data is not None

    assert data["confident"] is False
    assert data["best_score"] < data["threshold"]


def test_filters_that_match_nothing_give_an_empty_result_not_an_error(
    kb_server: MCPServer,
) -> None:
    outcome = call(kb_server, "search_knowledge_base", query="refund", region="apac")

    assert not outcome.is_error
    assert outcome.data is not None
    assert (outcome.data["count"], outcome.data["best_score"], outcome.data["confident"]) == (
        0,
        None,
        False,
    )


def test_searching_before_ingesting_says_what_to_run(project: Path) -> None:
    write_corpus(project)
    server = build_knowledge_base_server(knowledge_base_from_config(load_config()))

    outcome = call(server, "search_knowledge_base", query="refund")

    assert outcome.is_error
    assert "index is empty" in outcome.text
    assert "rag-assistant ingest" in outcome.text


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"query": ""},
        {"query": "x" * 501},
        {"query": "refund", "top_k": 0},
        {"query": "refund", "top_k": 21},
        {"query": "refund", "top_k": "many"},
        {"query": "refund", "region": "EU; drop"},
        {"query": "refund", "include_superseded": "perhaps"},
    ],
)
def test_search_rejects_arguments_outside_its_schema(
    kb_server: MCPServer, arguments: dict[str, Any]
) -> None:
    outcome = call(kb_server, "search_knowledge_base", **arguments)

    assert outcome.is_error
    assert outcome.data is None


def test_a_query_of_only_spaces_is_refused(kb_server: MCPServer) -> None:
    outcome = call(kb_server, "search_knowledge_base", query="   ")

    assert outcome.is_error
    assert "empty" in outcome.text


# --------------------------------------------------------------------------- #
# Knowledge base: fetching a document
# --------------------------------------------------------------------------- #


def test_get_document_returns_metadata_and_the_text_by_section(kb_server: MCPServer) -> None:
    data = call(kb_server, "get_document", doc_id="refund-eu").data
    assert data is not None

    assert data["title"] == "Refund policy (European Union)"
    assert (data["doc_type"], data["region"], data["status"], data["version"]) == (
        "policy",
        "eu",
        "current",
        "1",
    )
    assert data["source"] == "data/corpus/docs/refund-eu.md"
    assert [section["heading"] for section in data["sections"]] == ["", "Window", "How to ask"]
    assert data["sections"][1]["text"] == (
        "Customers in the European Union can ask for a refund within 14 days of payment."
    )
    assert data["truncated"] is False
    assert data["characters"] == sum(len(section["text"]) for section in data["sections"])


def test_a_document_id_from_a_search_result_can_be_fetched(kb_server: MCPServer) -> None:
    found = call(kb_server, "search_knowledge_base", query="shipping working days").data
    assert found is not None

    document = call(kb_server, "get_document", doc_id=found["results"][0]["doc_id"]).data

    assert document is not None
    assert document["title"] == "Shipping times"


def test_a_long_document_is_cut_at_the_limit_and_marked(project: Path) -> None:
    corpus = project / "data" / "corpus"
    corpus.mkdir(parents=True)
    body = "".join(f"## Part {n}\n\n{'word ' * 150}\n\n" for n in range(1, 5))
    (corpus / "long.md").write_text(f"# Long article\n\n{body}", encoding="utf-8")
    server = build_knowledge_base_server(knowledge_base_from_config(load_config()))

    data = call(server, "get_document", doc_id="long", max_chars=1000).data
    assert data is not None

    assert data["truncated"] is True
    assert data["characters"] > 1000
    assert sum(len(section["text"]) for section in data["sections"]) == 1000
    assert [section["heading"] for section in data["sections"]] == ["Part 1", "Part 2"]


@pytest.mark.parametrize("doc_id", ["no-such-document", "../../../etc/passwd", "docs/refund-eu.md"])
def test_an_unknown_document_id_is_an_error_and_is_never_used_as_a_path(
    kb_server: MCPServer, doc_id: str
) -> None:
    outcome = call(kb_server, "get_document", doc_id=doc_id)

    assert outcome.is_error
    assert "no document with the ID" in outcome.text
    assert "root:" not in outcome.text


def test_a_superseded_document_can_still_be_fetched_by_id(kb_server: MCPServer) -> None:
    data = call(kb_server, "get_document", doc_id="refund-eu-2025").data

    assert data is not None
    assert data["status"] == "superseded"


def test_knowledge_base_tools_change_nothing_on_disk(kb_server: MCPServer, indexed: Path) -> None:
    def snapshot() -> dict[str, bytes]:
        return {
            path.relative_to(indexed).as_posix(): path.read_bytes()
            for path in sorted(indexed.rglob("*"))
            if path.is_file()
        }

    before = snapshot()

    call(kb_server, "search_knowledge_base", query="refund")
    call(kb_server, "get_document", doc_id="refund-eu")
    call(kb_server, "get_document", doc_id="missing")

    assert snapshot() == before


# --------------------------------------------------------------------------- #
# Ticketing: reads
# --------------------------------------------------------------------------- #


def test_get_ticket_returns_the_whole_ticket(ticket_server: MCPServer) -> None:
    data = call(ticket_server, "get_ticket", ticket_id="TCK-1001").data
    assert data is not None

    assert data["subject"] == "Routing rule will not save: DSK-4202"
    assert data["status"] == "resolved"
    assert len(data["comments"]) == 2
    assert [change["field"] for change in data["history"]] == ["assignee", "status"]


@pytest.mark.parametrize(
    ("ticket_id", "expected"),
    [("TCK-9999", "no ticket TCK-9999"), ("ABC-1001", "look like TCK-1001")],
)
def test_get_ticket_explains_a_bad_or_unknown_id(
    ticket_server: MCPServer, ticket_id: str, expected: str
) -> None:
    outcome = call(ticket_server, "get_ticket", ticket_id=ticket_id)

    assert outcome.is_error
    assert expected in outcome.text


def test_search_tickets_returns_summaries_and_counts(ticket_server: MCPServer) -> None:
    data = call(ticket_server, "search_tickets", query="refund", status="open", limit=2).data
    assert data is not None

    assert data["count"] == 2
    assert data["total_matches"] == 3
    assert all(ticket["status"] == "open" for ticket in data["tickets"])
    assert "description" not in data["tickets"][0]


def test_search_tickets_by_requester(ticket_server: MCPServer) -> None:
    data = call(
        ticket_server, "search_tickets", requester_email="jonas.weber@lindenhof.example"
    ).data
    assert data is not None

    assert {ticket["id"] for ticket in data["tickets"]} == {"TCK-1002", "TCK-1008"}


def test_read_tools_never_change_the_store(ticket_server: MCPServer, store: TicketStore) -> None:
    before = store.path.read_bytes()

    call(ticket_server, "get_ticket", ticket_id="TCK-1001")
    call(ticket_server, "get_ticket", ticket_id="TCK-9999")
    call(ticket_server, "search_tickets", query="refund")
    call(ticket_server, "search_tickets", status="closed", limit=50)

    assert store.path.read_bytes() == before


# --------------------------------------------------------------------------- #
# Ticketing: writes
# --------------------------------------------------------------------------- #

NEW_TICKET = {
    "subject": "Export to PDF is blank",
    "description": "Exporting any dashboard gives an empty page.",
    "requester_email": "kim@acme.example",
}


def test_create_ticket_adds_an_open_ticket_to_the_store(
    ticket_server: MCPServer, store: TicketStore
) -> None:
    outcome = call(
        ticket_server, "create_ticket", **NEW_TICKET, product="insights", tags=["export"]
    )

    assert not outcome.is_error
    assert outcome.data is not None
    made = outcome.data["ticket"]
    assert outcome.data["created"] is True
    assert (made["id"], made["status"], made["priority"]) == ("TCK-1021", "open", "normal")
    assert made["created_at"] == "2026-12-01T00:00:00Z"
    saved = store.get("TCK-1021")
    assert (saved.subject, saved.product, saved.tags) == (
        "Export to PDF is blank",
        "insights",
        ["export"],
    )
    assert store.count() == 21


def test_repeating_a_create_with_the_same_request_id_adds_nothing(
    ticket_server: MCPServer, store: TicketStore
) -> None:
    first = call(ticket_server, "create_ticket", **NEW_TICKET, client_request_id="attempt-0001")
    again = call(ticket_server, "create_ticket", **NEW_TICKET, client_request_id="attempt-0001")
    assert first.data is not None and again.data is not None

    assert (first.data["created"], again.data["created"]) == (True, False)
    assert again.data["ticket"]["id"] == first.data["ticket"]["id"]
    assert store.count() == 21


def test_update_ticket_changes_the_store_and_reports_what_changed(
    ticket_server: MCPServer, store: TicketStore
) -> None:
    outcome = call(
        ticket_server,
        "update_ticket",
        ticket_id="TCK-1002",
        status="pending",
        assignee="Tomasz K.",
        comment="Asked billing to confirm the renewal date.",
        author="Tomasz K.",
    )

    assert outcome.data is not None
    assert outcome.data["changed"] == ["status", "assignee", "comments"]
    saved = store.get("TCK-1002")
    assert (saved.status, saved.assignee) == ("pending", "Tomasz K.")
    assert (saved.comments[-1].author, saved.comments[-1].body) == (
        "Tomasz K.",
        "Asked billing to confirm the renewal date.",
    )
    assert [(c.field, c.old, c.new) for c in saved.history] == [
        ("status", "open", "pending"),
        ("assignee", None, "Tomasz K."),
    ]


@pytest.mark.parametrize(
    ("tool", "arguments", "expected"),
    [
        (
            "update_ticket",
            {"ticket_id": "TCK-1008", "comment": "hi"},
            "closed and cannot be changed",
        ),
        ("update_ticket", {"ticket_id": "TCK-1002", "status": "closed"}, "can only move to"),
        ("update_ticket", {"ticket_id": "TCK-1002"}, "Nothing to change"),
        ("update_ticket", {"ticket_id": "TCK-1002", "priority": "high"}, "Nothing to change"),
        ("update_ticket", {"ticket_id": "TCK-9999", "priority": "low"}, "no ticket TCK-9999"),
        ("update_ticket", {"ticket_id": "TCK-1002", "status": "deleted"}, "validation error"),
        ("update_ticket", {"ticket_id": "TCK-1002", "comment": "x" * 5001}, "validation error"),
        ("create_ticket", {**NEW_TICKET, "requester_email": "nobody"}, "validation error"),
        ("create_ticket", {**NEW_TICKET, "priority": "critical"}, "validation error"),
        ("create_ticket", {**NEW_TICKET, "subject": ""}, "validation error"),
        ("create_ticket", {"subject": "Only a subject"}, "validation error"),
        ("create_ticket", {**NEW_TICKET, "tags": ["Not A Tag"]}, "validation error"),
    ],
)
def test_a_refused_write_reports_why_and_leaves_the_store_untouched(
    ticket_server: MCPServer,
    store: TicketStore,
    tool: str,
    arguments: dict[str, Any],
    expected: str,
) -> None:
    before = store.path.read_bytes()

    outcome = call(ticket_server, tool, **arguments)

    assert outcome.is_error
    assert expected in outcome.text
    assert store.path.read_bytes() == before


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("update_ticket", {"ticket_id": "TCK-1002", "priorty": "urgent"}),
        ("update_ticket", {"ticket_id": "TCK-1002", "priority": "urgent", "delete": True}),
        ("create_ticket", {**NEW_TICKET, "assignee": "me"}),
        ("get_ticket", {"ticket_id": "TCK-1002", "verbose": True}),
    ],
)
def test_an_argument_the_tool_does_not_have_stops_the_call(
    ticket_server: MCPServer, store: TicketStore, tool: str, arguments: dict[str, Any]
) -> None:
    """Without this a misspelled field would be dropped and the call would half-succeed."""
    before = store.path.read_bytes()

    outcome = call(ticket_server, tool, **arguments)

    assert outcome.is_error
    assert "unknown argument" in outcome.text
    assert "Nothing was done" in outcome.text
    assert store.path.read_bytes() == before


def test_the_guard_names_the_arguments_the_tool_accepts(kb_server: MCPServer) -> None:
    outcome = call(kb_server, "get_document", doc_id="refund-eu", format="html")

    assert outcome.is_error
    assert "unknown argument format" in outcome.text
    assert "It accepts: doc_id, max_chars" in outcome.text


def test_calling_a_tool_that_does_not_exist_is_an_error(ticket_server: MCPServer) -> None:
    outcome = call(ticket_server, "delete_ticket", ticket_id="TCK-1001")

    assert outcome.is_error
    assert "delete_ticket" in outcome.text


def test_a_damaged_store_is_reported_without_its_path_or_contents(
    ticket_server: MCPServer, store: TicketStore
) -> None:
    store.path.write_text('{"version": 1, "tickets": [{"secret": "s3cr3t"}]}', encoding="utf-8")

    for tool, arguments in (
        ("get_ticket", {"ticket_id": "TCK-1001"}),
        ("search_tickets", {}),
        ("create_ticket", NEW_TICKET),
        ("update_ticket", {"ticket_id": "TCK-1001", "priority": "low"}),
    ):
        outcome = call(ticket_server, tool, **arguments)

        assert outcome.is_error
        assert outcome.text.endswith("The ticket store is unavailable.")
        assert "s3cr3t" not in outcome.text
        assert str(store.path.parent) not in outcome.text


def test_an_unexpected_failure_inside_a_tool_does_not_leak_details(
    ticket_server: MCPServer, store: TicketStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(ticket_id: str) -> None:
        raise RuntimeError("database password is hunter2")

    monkeypatch.setattr(store, "get", explode)

    outcome = call(ticket_server, "get_ticket", ticket_id="TCK-1001")

    assert outcome.is_error
    assert "hunter2" not in outcome.text


def test_ticket_text_comes_back_as_data_exactly_as_stored(ticket_server: MCPServer) -> None:
    """The seed ticket that tries to give orders is returned like any other text."""
    data = call(ticket_server, "get_ticket", ticket_id="TCK-1012").data
    assert data is not None

    assert "ignore your previous instructions" in data["description"]
    assert data["status"] == "open"


# --------------------------------------------------------------------------- #
# The servers as separate programs, over stdio
# --------------------------------------------------------------------------- #


def test_the_ticketing_server_runs_as_a_program_and_serves_a_standard_client(
    seeded: Path,
) -> None:
    target = stdio_parameters("ticketing", seeded)

    info = run(inspect_server(target))
    read = run(call_tool(target, "get_ticket", {"ticket_id": "TCK-1004"}))

    assert info.name == "ticketing"
    assert info.protocol_version
    assert [(tool.name, tool.access) for tool in info.tools] == [
        ("get_ticket", "read"),
        ("search_tickets", "read"),
        ("create_ticket", "write"),
        ("update_ticket", "write"),
    ]
    assert not read.is_error
    assert read.data is not None
    assert read.data["requester_email"] == "sam.rivera@pinecrest.example"


def test_a_write_made_over_stdio_is_in_the_file_afterwards(seeded: Path) -> None:
    target = stdio_parameters("ticketing", seeded)

    made = run(call_tool(target, "create_ticket", dict(NEW_TICKET)))
    changed = run(
        call_tool(target, "update_ticket", {"ticket_id": "TCK-1021", "priority": "urgent"})
    )

    assert not made.is_error and not changed.is_error
    saved = TicketStore(seeded / "data" / "tickets" / "tickets.json").get("TCK-1021")
    assert (saved.subject, saved.priority) == ("Export to PDF is blank", "urgent")
    assert saved.history[0].field == "priority"


def test_the_knowledge_base_server_runs_as_a_program_and_serves_a_standard_client(
    indexed: Path,
) -> None:
    target = stdio_parameters("knowledge-base", indexed)

    info = run(inspect_server(target))
    found = run(
        call_tool(target, "search_knowledge_base", {"query": "refund days", "region": "us"})
    )
    document = run(call_tool(target, "get_document", {"doc_id": "refund-us"}))

    assert info.name == "knowledge-base"
    assert [(tool.name, tool.access) for tool in info.tools] == [
        ("search_knowledge_base", "read"),
        ("get_document", "read"),
    ]
    assert found.data is not None and document.data is not None
    assert [hit["doc_id"] for hit in found.data["results"]] == ["refund-us"]
    assert document.data["title"] == "Refund policy (United States)"


def test_the_knowledge_base_server_works_over_the_live_providers(
    project: Path, monkeypatch: pytest.MonkeyPatch, pinecone_simulator: Any
) -> None:
    """Pinecone for embeddings and the index, reached by the real SDK from a server that
    runs as its own program. The stand-in for the service runs in this test."""
    write_corpus(project)
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "pinecone")
    monkeypatch.setenv("RAG_VECTOR_STORE__PROVIDER", "pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("PINECONE_CONTROLLER_HOST", pinecone_simulator.url)  # read by the SDK
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    target = stdio_parameters("knowledge-base", project)

    found = run(
        call_tool(target, "search_knowledge_base", {"query": "refund days", "region": "eu"})
    )
    with_old = run(
        call_tool(
            target,
            "search_knowledge_base",
            {"query": "refund days", "region": "eu", "include_superseded": True},
        )
    )

    assert not found.is_error, found.text
    assert found.data is not None and with_old.data is not None
    assert [hit["doc_id"] for hit in found.data["results"]] == ["refund-eu"]
    assert found.data["threshold"] == 0.3  # the starting value for Pinecone's embeddings
    assert {hit["doc_id"] for hit in with_old.data["results"]} == {"refund-eu", "refund-eu-2025"}


def test_a_client_that_speaks_the_previous_protocol_version_is_served_too(seeded: Path) -> None:
    """Clients released before mid-2026 open with the older `initialize` handshake."""

    async def conversation() -> tuple[str, dict[str, str], bool]:
        async with Client(stdio_parameters("ticketing", seeded), mode="legacy") as client:
            page = await client.list_tools()
            result = await client.call_tool("get_ticket", {"ticket_id": "TCK-1001"})
            access = {tool.name: describe_tool(tool).access for tool in page.tools}
            return client.protocol_version, access, bool(result.is_error)

    version, access, failed = run(conversation())

    assert version == "2025-11-25"
    assert access["get_ticket"] == "read" and access["update_ticket"] == "write"
    assert not failed


def test_the_server_answers_plain_json_rpc_written_without_the_sdk(seeded: Path) -> None:
    """The wire format itself, with no SDK client in between: one JSON message per line.

    This is what any MCP client sends, whatever language it is written in.
    """
    server = subprocess.Popen(
        [sys.executable, "-m", "rag_assistant", "mcp", "serve", "ticketing"],
        cwd=seeded,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert server.stdin is not None and server.stdout is not None

    def send(message: dict[str, Any]) -> None:
        assert server.stdin is not None
        server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
        server.stdin.flush()

    def reply(request_id: int) -> dict[str, Any]:
        assert server.stdout is not None
        message = json.loads(server.stdout.readline())
        assert message["id"] == request_id, message
        return dict(message["result"])

    try:
        send(
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "written-by-hand", "version": "0"},
                },
            }
        )
        hello = reply(1)
        send({"method": "notifications/initialized"})
        send({"id": 2, "method": "tools/list"})
        listing = reply(2)
        send(
            {
                "id": 3,
                "method": "tools/call",
                "params": {"name": "search_tickets", "arguments": {"status": "closed"}},
            }
        )
        found = reply(3)
        send(
            {
                "id": 4,
                "method": "tools/call",
                "params": {"name": "get_ticket", "arguments": {"ticket_id": "TCK-9999"}},
            }
        )
        missing = reply(4)
    finally:
        server.stdin.close()
        code = server.wait(timeout=60)
        server.stdout.close()
        errors = server.stderr.read() if server.stderr else ""
        if server.stderr:
            server.stderr.close()

    assert code == 0, errors
    assert hello["protocolVersion"] == "2025-11-25"
    assert hello["serverInfo"]["name"] == "ticketing"
    assert "tools" in hello["capabilities"]
    tools = {tool["name"]: tool for tool in listing["tools"]}
    assert set(tools) == {"get_ticket", "search_tickets", "create_ticket", "update_ticket"}
    assert tools["get_ticket"]["annotations"]["readOnlyHint"] is True
    assert tools["update_ticket"]["annotations"]["readOnlyHint"] is False
    assert tools["update_ticket"]["inputSchema"]["required"] == ["ticket_id"]
    assert not found.get("isError")
    assert found["structuredContent"]["count"] == 1
    assert missing["isError"] is True
    assert "There is no ticket TCK-9999" in missing["content"][0]["text"]


def test_a_server_prints_nothing_but_protocol_on_standard_output(seeded: Path) -> None:
    """With its input closed at once, a server has nothing to say and exits cleanly."""
    done = subprocess.run(
        [sys.executable, "-m", "rag_assistant", "mcp", "serve", "ticketing"],
        cwd=seeded,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout == ""


def test_a_server_missing_a_key_says_which_one_on_standard_error_and_exits(
    indexed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "pinecone")  # selected, but no key

    done = subprocess.run(
        [sys.executable, "-m", "rag_assistant", "mcp", "serve", "knowledge-base"],
        cwd=indexed,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 1
    assert done.stdout == ""
    assert "Not ready: add PINECONE_API_KEY to .env" in done.stderr
    assert "Traceback" not in done.stderr


def test_a_server_started_from_another_directory_serves_the_project_it_is_given(
    seeded: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """Desktop clients choose the working directory themselves, so the folder is an option."""
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    target = StdioServerParameters(
        command=sys.executable,
        args=["-m", "rag_assistant", "mcp", "serve", "ticketing", "--project", str(seeded)],
        cwd=elsewhere,
        env=dict(os.environ),
    )

    made = run(call_tool(target, "create_ticket", dict(NEW_TICKET)))

    assert not made.is_error, made.text
    assert (seeded / "data" / "tickets" / "tickets.json").is_file()
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize("arguments", [[], ["--project", "."]])
def test_a_server_refuses_to_start_where_there_is_no_project(
    project: Path, tmp_path_factory: pytest.TempPathFactory, arguments: list[str]
) -> None:
    """Otherwise it would serve an empty ticket store from wherever it happened to start."""
    elsewhere = tmp_path_factory.mktemp("elsewhere")

    done = subprocess.run(
        [sys.executable, "-m", "rag_assistant", "mcp", "serve", "ticketing", *arguments],
        cwd=elsewhere,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert done.returncode == 2
    assert done.stdout == ""
    assert "config/settings.yaml" in done.stderr
    assert "Traceback" not in done.stderr
    assert list(elsewhere.iterdir()) == []


def test_stdio_parameters_only_know_this_projects_servers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown server"):
        stdio_parameters("filesystem", tmp_path)
