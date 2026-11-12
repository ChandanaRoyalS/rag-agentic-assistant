"""`rag-assistant mcp ...` and `rag-assistant tickets ...`.

Tests marked "as a separate program" let the command start the real server
process and talk to it over stdio. The others swap that process for a server
in this process, so the command's own logic can be tested quickly.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.mcp_servers import client as mcp_client
from rag_assistant.mcp_servers.knowledge_base import (
    build_knowledge_base_server,
    knowledge_base_from_config,
)
from rag_assistant.mcp_servers.ticketing import build_ticketing_server
from rag_assistant.tickets import TicketStore

runner = CliRunner()

NEW_TICKET = json.dumps(
    {
        "subject": "Export to PDF is blank",
        "description": "Exporting any dashboard gives an empty page.",
        "requester_email": "kim@acme.example",
    }
)


def run(*args: str, input: str | None = None) -> Any:
    return runner.invoke(app, list(args), input=input)


@pytest.fixture
def seeded(project: Path, repo_root: Path) -> Path:
    (project / "data" / "fixtures").mkdir(parents=True)
    shutil.copy(
        repo_root / "data" / "fixtures" / "tickets.seed.json",
        project / "data" / "fixtures" / "tickets.seed.json",
    )
    return project


@pytest.fixture
def indexed(seeded: Path) -> Path:
    corpus = seeded / "data" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "refunds.md").write_text(
        "# Refund policy\n\n## Window\n\nCustomers can ask for a refund within 14 days.\n",
        encoding="utf-8",
    )
    assert run("ingest").exit_code == 0
    return seeded


def working_store(project: Path) -> TicketStore:
    return TicketStore(
        project / "data" / "tickets" / "tickets.json",
        seed_path=project / "data" / "fixtures" / "tickets.seed.json",
    )


@pytest.fixture
def in_process(seeded: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve from this process instead of starting a program. Returns the servers asked for."""
    asked: list[str] = []

    def connect(server: str, root: Path) -> Any:
        asked.append(server)
        config = load_config()
        if server == "ticketing":
            return build_ticketing_server(working_store(root))
        return build_knowledge_base_server(knowledge_base_from_config(config))

    monkeypatch.setattr(mcp_client, "stdio_parameters", connect)
    return asked


def tickets_file(project: Path) -> Path:
    return project / "data" / "tickets" / "tickets.json"


# --------------------------------------------------------------------------- #
# mcp tools
# --------------------------------------------------------------------------- #


def test_tools_lists_both_servers_as_separate_programs(indexed: Path) -> None:
    result = run("mcp", "tools")

    assert result.exit_code == 0, result.output
    lines = [" ".join(line.split()) for line in result.output.splitlines()]
    assert any(line.startswith("knowledge-base (version ") for line in lines)
    assert any(line.startswith("ticketing (version ") for line in lines)
    for expected in (
        "search_knowledge_base read",
        "get_document read",
        "get_ticket read",
        "search_tickets read",
        "create_ticket write",
        "update_ticket write",
    ):
        assert any(line.startswith(expected) for line in lines), expected


def test_tools_for_one_server_only_starts_that_one(in_process: list[str]) -> None:
    result = run("mcp", "tools", "ticketing")

    assert result.exit_code == 0, result.output
    assert in_process == ["ticketing"]
    assert "knowledge-base" not in result.output


def test_tools_as_json_includes_schemas_and_access(in_process: list[str]) -> None:
    result = run("mcp", "tools", "ticketing", "--json")

    report = json.loads(result.output)["ticketing"]
    tools = {tool["name"]: tool for tool in report["tools"]}
    assert report["name"] == "ticketing"
    assert report["protocol_version"]
    assert tools["create_ticket"]["access"] == "write"
    assert tools["create_ticket"]["overwrites"] is False
    assert tools["update_ticket"]["overwrites"] is True
    assert tools["get_ticket"]["input_schema"]["required"] == ["ticket_id"]
    assert tools["get_ticket"]["output_schema"]["properties"]["subject"]


def test_an_unknown_server_name_is_a_usage_error(in_process: list[str]) -> None:
    for command in (("mcp", "tools", "filesystem"), ("mcp", "serve", "filesystem")):
        result = run(*command)

        assert result.exit_code == 2
        assert "knowledge-base, ticketing" in result.output
    assert in_process == []


def test_a_server_that_cannot_start_is_reported_cleanly(
    indexed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "pinecone")  # selected, but no key

    result = run("mcp", "tools", "knowledge-base")

    assert result.exit_code == 1
    assert "stopped before answering" in result.output
    assert "Traceback" not in result.output


# --------------------------------------------------------------------------- #
# mcp call
# --------------------------------------------------------------------------- #


def test_call_runs_a_read_tool_as_a_separate_program_and_prints_json(indexed: Path) -> None:
    result = run(
        "mcp", "call", "knowledge-base", "search_knowledge_base", "--args", '{"query": "refund"}'
    )

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["results"][0]["doc_id"] == "refunds"
    assert data["confident"] is True


def test_a_read_tool_runs_without_asking(in_process: list[str]) -> None:
    result = run("mcp", "call", "ticketing", "get_ticket", "--args", '{"ticket_id": "TCK-1001"}')

    assert result.exit_code == 0, result.output
    assert "changes data" not in result.output
    assert json.loads(result.output)["id"] == "TCK-1001"


@pytest.mark.parametrize("answer", ["n\n", "\n", "no\n", None])
def test_a_write_tool_asks_first_and_does_nothing_unless_the_answer_is_yes(
    in_process: list[str], seeded: Path, answer: str | None
) -> None:
    working_store(seeded).count()
    before = tickets_file(seeded).read_bytes()

    result = run("mcp", "call", "ticketing", "create_ticket", "--args", NEW_TICKET, input=answer)

    assert result.exit_code == 1
    assert "create_ticket changes data" in result.output
    assert "kim@acme.example" in result.output  # the arguments are shown before asking
    assert tickets_file(seeded).read_bytes() == before


def test_answering_yes_runs_the_write(in_process: list[str], seeded: Path) -> None:
    result = run("mcp", "call", "ticketing", "create_ticket", "--args", NEW_TICKET, input="y\n")

    assert result.exit_code == 0, result.output
    assert working_store(seeded).get("TCK-1021").subject == "Export to PDF is blank"


def test_yes_flag_runs_a_write_as_a_separate_program_without_asking(seeded: Path) -> None:
    result = run("mcp", "call", "ticketing", "create_ticket", "--yes", "--args", NEW_TICKET)

    assert result.exit_code == 0, result.output
    assert "changes data" not in result.output
    made = json.loads(result.output)
    assert made["created"] is True
    assert working_store(seeded).get(made["ticket"]["id"]).requester_email == "kim@acme.example"


def test_a_tool_error_is_printed_and_exits_1(in_process: list[str], seeded: Path) -> None:
    result = run(
        "mcp",
        "call",
        "ticketing",
        "update_ticket",
        "--yes",
        "--args",
        '{"ticket_id": "TCK-1008", "comment": "hello"}',
    )

    assert result.exit_code == 1
    assert "closed and cannot be changed" in result.output


def test_an_unknown_tool_is_refused_with_the_list_of_real_ones(in_process: list[str]) -> None:
    result = run("mcp", "call", "ticketing", "delete_ticket")

    assert result.exit_code == 2
    assert "no tool 'delete_ticket'" in result.output
    assert "create_ticket, get_ticket, search_tickets, update_ticket" in result.output


@pytest.mark.parametrize("args", ["{not json", "[1, 2]", '"text"', "7"])
def test_arguments_must_be_a_json_object_and_nothing_starts_otherwise(
    in_process: list[str], args: str
) -> None:
    result = run("mcp", "call", "ticketing", "get_ticket", "--args", args)

    assert result.exit_code == 2
    assert "--args" in result.output
    assert in_process == []


# --------------------------------------------------------------------------- #
# tickets reset
# --------------------------------------------------------------------------- #


def test_reset_restores_the_seed_after_changes(seeded: Path) -> None:
    store = working_store(seeded)
    store.create(subject="Extra one", description="d", requester_email="a@b.example")
    assert store.count() == 21

    result = run("tickets", "reset", "--yes")

    assert result.exit_code == 0, result.output
    assert "data/tickets/tickets.json now holds the 20 seed tickets" in result.output
    assert store.count() == 20


def test_reset_asks_before_discarding_changes(seeded: Path) -> None:
    store = working_store(seeded)
    store.create(subject="Extra one", description="d", requester_email="a@b.example")

    declined = run("tickets", "reset", input="n\n")

    assert declined.exit_code == 1
    assert store.count() == 21

    accepted = run("tickets", "reset", input="y\n")

    assert accepted.exit_code == 0
    assert store.count() == 20


def test_reset_with_nothing_to_lose_does_not_ask(seeded: Path) -> None:
    result = run("tickets", "reset")

    assert result.exit_code == 0, result.output
    assert tickets_file(seeded).is_file()


# --------------------------------------------------------------------------- #
# Settings and start-up cost
# --------------------------------------------------------------------------- #


def test_ticket_paths_come_from_settings(seeded: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    defaults = load_config().settings.paths
    assert defaults.tickets == Path("data/tickets/tickets.json")
    assert defaults.tickets_seed == Path("data/fixtures/tickets.seed.json")

    monkeypatch.setenv("RAG_PATHS__TICKETS", "elsewhere/t.json")
    result = run("tickets", "reset")

    assert result.exit_code == 0, result.output
    assert (seeded / "elsewhere" / "t.json").is_file()
    assert not (seeded / "data" / "tickets").exists()


def test_reset_without_seed_tickets_refuses_and_writes_nothing(project: Path) -> None:
    result = run("tickets", "reset", "--yes")

    assert result.exit_code == 1
    assert "seed tickets were not found" in result.output
    assert not (project / "data" / "tickets").exists()


def test_commands_that_do_not_use_mcp_do_not_load_it() -> None:
    """The SDK takes about half a second to import; `doctor` and `ask` should not pay for it."""
    done = subprocess.run(
        [sys.executable, "-c", "import sys, rag_assistant.cli; print('mcp' in sys.modules)"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert done.stdout.strip() == "False"
