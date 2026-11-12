"""The `rag-assistant agent` commands, offline and against stand-ins for the live services."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mcp.client.stdio  # noqa: F401  (see the note below)
import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app

# The MCP SDK's stdio client takes "where a server's error output goes" from
# sys.stderr at the moment it is first imported. The commands import it lazily,
# and CliRunner swaps sys.stderr for a temporary stream while a command runs, so
# without the import above the SDK would hold on to a stream that is closed by
# the time a later command starts a server. Outside tests there is no swap.

runner = CliRunner()


def run(*args: str) -> Any:
    return runner.invoke(app, list(args))


@pytest.fixture
def desk(support_desk: Path) -> Path:
    assert run("ingest").exit_code == 0
    return support_desk


REFUND_QUESTION = "How many days do customers in the EU have to ask for a refund?"


# --------------------------------------------------------------------------- #
# agent ask, offline
# --------------------------------------------------------------------------- #


def test_ask_answers_with_sources_and_says_how_it_got_there(desk: Path) -> None:
    result = run("agent", "ask", REFUND_QUESTION)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == (
        "Customers in the European Union can ask for a refund within 14 days of payment [1]."
    )
    assert "Sources" in lines
    assert "  [1] Refund policy (European Union) > Window" in lines
    assert any(line.strip().startswith("data/corpus/docs/refund-eu.md") for line in lines)
    assert (
        "Route: retrieval (reason > retrieve > reason > finish). "
        "2 model turns, 0 failures along the way." in lines
    )
    assert "Tools: search_knowledge_base (read, ok)" in lines
    assert lines[-1].startswith("Model: rules-v1, agent prompt v1, ")
    assert lines[-1].endswith("output tokens (estimated).")


def test_ask_shows_a_ticket_lookup(desk: Path) -> None:
    result = run("agent", "ask", "What is the status of TCK-1004?")

    assert result.exit_code == 0, result.output
    assert result.output.startswith("TCK-1004 is resolved, priority normal")
    assert "Route: tool (reason > tools > reason > finish)." in result.output
    assert "Tools: get_ticket (read, ok)" in result.output
    assert "Sources" not in result.output


def test_ask_replies_directly_to_a_greeting(desk: Path) -> None:
    result = run("agent", "ask", "Hello!")

    assert result.exit_code == 0, result.output
    assert "Route: direct (reason > finish). 1 model turn, 0 failures along the way." in (
        result.output
    )
    assert "Tools:" not in result.output


def test_ask_falls_back_safely_and_still_exits_0(desk: Path) -> None:
    result = run("agent", "ask", "What is the capital of France?")

    assert result.exit_code == 0, result.output
    assert result.output.startswith("I could not find an answer to that in the knowledge base")
    assert "write to support@calderwick.example" in result.output
    assert "Fallback: not covered." in result.output
    assert "Route: fallback (reason > retrieve > reason > finish > fallback)." in result.output
    assert "Paris" not in result.output


def test_ask_does_not_change_a_ticket(desk: Path) -> None:
    result = run("agent", "ask", "Please close TCK-1002")
    ticket = run("mcp", "call", "ticketing", "get_ticket", "--args", '{"ticket_id": "TCK-1002"}')

    assert result.exit_code == 0, result.output
    assert "nothing was changed" in result.output
    assert "Tools: update_ticket (write, refused)" in result.output
    assert json.loads(ticket.output)["status"] == "open"


def test_show_steps_lists_each_tool_call_with_its_arguments(desk: Path) -> None:
    result = run("agent", "ask", REFUND_QUESTION, "--show-steps")

    assert result.exit_code == 0, result.output
    assert "Tool calls" in result.output
    assert (
        "  turn 1: knowledge-base search_knowledge_base "
        f'{{"query": "{REFUND_QUESTION}", "region": "eu"}}' in result.output
    )


def test_json_output_carries_the_whole_result(desk: Path) -> None:
    result = run("agent", "ask", REFUND_QUESTION, "--json")

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["outcome"] == "answered" and data["route"] == "retrieval"
    assert data["path"] == ["reason", "retrieve", "reason", "finish"]
    assert data["citations"][0]["doc_id"] == "refund-eu" and data["citations"][0]["number"] == 1
    assert data["tool_calls"][0]["name"] == "search_knowledge_base"
    assert data["tool_calls"][0]["result"] == "ok"
    assert (data["steps"], data["retries"], data["fallback_reason"]) == (2, 0, "")
    assert data["model"] == "rules-v1" and data["prompt_version"] == "v1"
    assert data["tokens"]["input"] > 0


def test_an_empty_question_is_a_usage_error(desk: Path) -> None:
    result = run("agent", "ask", "   ")

    assert result.exit_code == 2
    assert "The question is empty." in result.output


def test_a_missing_key_is_named_before_anything_runs(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")

    result = run("agent", "ask", "Hello")

    assert result.exit_code == 1
    assert "Not ready: add ANTHROPIC_API_KEY to .env" in result.output


def test_a_missing_prompt_file_is_reported(desk: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_AGENT__PROMPT_VERSION", "v9")

    result = run("agent", "ask", "Hello")

    assert result.exit_code == 2
    assert "No agent prompt 'v9'" in result.output


# --------------------------------------------------------------------------- #
# agent ask in the live configuration, against local stand-ins
# --------------------------------------------------------------------------- #


def test_ask_with_claude_and_pinecone(
    support_desk: Path,
    monkeypatch: pytest.MonkeyPatch,
    pinecone_simulator: Any,
    claude_simulator: Any,
) -> None:
    """Claude chooses the search and writes the answer; Pinecone embeds and stores.
    Both are the real SDKs talking to stand-ins that run in this test."""
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "pinecone")
    monkeypatch.setenv("RAG_VECTOR_STORE__PROVIDER", "pinecone")
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    monkeypatch.setenv("PINECONE_CONTROLLER_HOST", pinecone_simulator.url)  # read by the SDK
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_simulator.url)  # read by the SDK
    assert run("ingest").exit_code == 0
    claude_simulator.turns += [
        [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "search_knowledge_base",
                "input": {"query": "refund days", "region": "eu"},
            }
        ],
        [{"type": "text", "text": "In the European Union you have 14 days from payment [1]."}],
    ]

    result = run("agent", "ask", "How long do I have to ask for a refund in the EU?", "--json")

    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["outcome"] == "answered" and data["route"] == "retrieval"
    assert data["text"] == "In the European Union you have 14 days from payment [1]."
    assert data["citations"][0]["doc_id"] == "refund-eu"
    assert data["model"] == "claude-haiku-5-5"
    assert data["tokens"] == {"input": 200, "output": 40}
    first, second = claude_simulator.calls("/v1/messages")
    assert {tool["name"] for tool in first["tools"]} == {
        "search_knowledge_base",
        "get_document",
        "get_ticket",
        "search_tickets",
        "create_ticket",
        "update_ticket",
    }
    observation = second["messages"][2]["content"][0]
    assert observation["type"] == "tool_result" and observation["tool_use_id"] == "toolu_1"
    assert '<source id="1" title="Refund policy (European Union)"' in observation["content"]


# --------------------------------------------------------------------------- #
# agent graph
# --------------------------------------------------------------------------- #


def test_graph_writes_the_diagram_and_check_confirms_it(project: Path) -> None:
    written = run("agent", "graph")
    again = run("agent", "graph")
    checked = run("agent", "graph", "--check")

    assert written.exit_code == 0 and "Wrote docs/agent-graph.md." in written.output
    assert "already up to date" in again.output
    assert checked.exit_code == 0 and "matches the code" in checked.output
    text = (project / "docs" / "agent-graph.md").read_text(encoding="utf-8")
    assert "```mermaid\nflowchart TD" in text
    assert "    reason -.-> retrieve" in text and "    fallback --> stop([End])" in text


def test_graph_check_fails_when_the_file_is_missing_or_stale(project: Path) -> None:
    missing = run("agent", "graph", "--check")
    run("agent", "graph")
    path = project / "docs" / "agent-graph.md"
    path.write_text(path.read_text(encoding="utf-8").replace("reason -.-> tools", ""), "utf-8")
    stale = run("agent", "graph", "--check")

    assert missing.exit_code == 1 and stale.exit_code == 1
    assert "does not match the code" in stale.output
    assert not (project / "docs" / "other.md").exists()


def test_graph_can_write_somewhere_else(project: Path) -> None:
    result = run("agent", "graph", "--output", "elsewhere/graph.md")

    assert result.exit_code == 0, result.output
    assert (project / "elsewhere" / "graph.md").is_file()
    assert not (project / "docs").exists()


# --------------------------------------------------------------------------- #


def test_commands_that_do_not_run_the_agent_do_not_load_its_libraries() -> None:
    """LangGraph and LangChain take over a second to import; `doctor` should not pay for it."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, rag_assistant.cli; "
            "print(sorted(m for m in ('langgraph', 'langchain_core', 'langchain_anthropic') "
            "if m in sys.modules))",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )

    assert done.stdout.strip() == "[]"
