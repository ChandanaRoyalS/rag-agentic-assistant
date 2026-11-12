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


def run(*args: str, input: str | None = None) -> Any:
    return runner.invoke(app, list(args), input=input)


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


def test_ask_with_no_one_to_answer_the_approval_prompt_changes_nothing(desk: Path) -> None:
    result = run("agent", "ask", "Please close TCK-1002")  # no input: the prompt gets no answer
    ticket = run("mcp", "call", "ticketing", "get_ticket", "--args", '{"ticket_id": "TCK-1002"}')

    assert result.exit_code == 0, result.output
    assert "Approval needed: update_ticket (changes existing data)" in result.output
    assert "No answer: rejected." in result.output
    assert "nothing was changed" in result.output
    assert "Tools: update_ticket (write, rejected)" in result.output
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


def test_a_write_asked_for_by_claude_waits_for_approval(
    support_desk: Path,
    monkeypatch: pytest.MonkeyPatch,
    pinecone_simulator: Any,
    claude_simulator: Any,
) -> None:
    """Claude asks for update_ticket. Nothing is sent back to it until the prompt is answered."""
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
                "name": "update_ticket",
                "input": {"ticket_id": "TCK-1007", "priority": "urgent"},
            }
        ],
        [{"type": "text", "text": "TCK-1007 is now high priority, as you changed it."}],
    ]
    typed = 'e\n{"ticket_id": "TCK-1007", "priority": "high"}\n'

    result = run("agent", "ask", "Make TCK-1007 urgent", "--json", input=typed)

    assert result.exit_code == 0, result.output
    # The test runner echoes typed input into standard output; the JSON starts at the brace.
    data = json.loads(result.stdout[result.stdout.index("{\n") :])
    assert data["text"] == "TCK-1007 is now high priority, as you changed it."
    assert data["tool_calls"][0]["approval"] == "edited"
    _, second = claude_simulator.calls("/v1/messages")
    sent_back = second["messages"][2]["content"][0]
    assert sent_back["type"] == "tool_result" and sent_back["tool_use_id"] == "toolu_1"
    assert sent_back["content"].startswith(
        "The user changed the arguments before approving. It was run with: "
        '{"ticket_id": "TCK-1007", "priority": "high"}'
    )
    shown = run("mcp", "call", "ticketing", "get_ticket", "--args", '{"ticket_id": "TCK-1007"}')
    assert json.loads(shown.stdout)["priority"] == "high"


# --------------------------------------------------------------------------- #
# The approval prompt
# --------------------------------------------------------------------------- #


def ticket(number: int) -> dict[str, Any]:
    shown = run(
        "mcp", "call", "ticketing", "get_ticket", "--args", f'{{"ticket_id": "TCK-{number}"}}'
    )
    assert shown.exit_code == 0, shown.output
    return dict(json.loads(shown.stdout))


def test_approving_at_the_prompt_runs_the_write(desk: Path) -> None:
    result = run("agent", "ask", "Set TCK-1007 to urgent", input="a\n")

    assert result.exit_code == 0, result.output
    assert "Approval needed: update_ticket (changes existing data)" in result.stderr
    assert "  ticket_id: TCK-1007" in result.stderr and "  priority: urgent" in result.stderr
    assert "Approved." in result.stderr
    assert "TCK-1007 updated (priority)" in result.stdout
    assert "Route: tool (reason > approval > tools > reason > finish)." in result.stdout
    assert "Tools: update_ticket (write, approved, ok)" in result.stdout
    assert ticket(1007)["priority"] == "urgent"


@pytest.mark.parametrize("typed", ["r\nnot urgent\n", "\n\n", "no\n\n", "N\n\n", "reject\n\n"])
def test_r_n_or_enter_at_the_prompt_rejects(desk: Path, typed: str) -> None:
    """Enter alone is a rejection: the default is no."""
    result = run("agent", "ask", "Set TCK-1007 to urgent", input=typed)

    assert result.exit_code == 0, result.output
    assert "  Rejected." in result.stderr
    assert "nothing was changed" in result.stdout
    assert "Tools: update_ticket (write, rejected)" in result.stdout
    assert ticket(1007)["priority"] == "normal"


@pytest.mark.parametrize("typed", ["not urgent", "yes please", "ok", "approve it", "1"])
def test_any_other_text_at_the_prompt_rejects_and_is_kept_as_the_reason(
    desk: Path, typed: str
) -> None:
    """Someone who types their reason straight away is not asked again, and does not lose it."""
    result = run("agent", "ask", "Set TCK-1007 to urgent", "--show-steps", input=typed + "\n")

    assert result.exit_code == 0, result.output
    assert "Rejected, with what you typed as the reason." in result.stderr
    assert "Reason (optional)" not in result.stderr
    assert f"declined: {typed}. Nothing was changed." in result.stdout
    assert ticket(1007)["priority"] == "normal"


@pytest.mark.parametrize("typed", ["a", "A", "approve", "y", "yes", " Yes "])
def test_the_answers_that_approve(desk: Path, typed: str) -> None:
    result = run("agent", "ask", "Set TCK-1007 to urgent", input=typed + "\n")

    assert result.exit_code == 0, result.output
    assert "  Approved." in result.stderr
    assert ticket(1007)["priority"] == "urgent"


def test_editing_at_the_prompt_runs_the_write_with_the_typed_arguments(desk: Path) -> None:
    typed = 'e\n{"ticket_id": "TCK-1007", "priority": "high"}\n'

    result = run("agent", "ask", "Set TCK-1007 to urgent", "--show-steps", input=typed)

    assert result.exit_code == 0, result.output
    assert '{"ticket_id": "TCK-1007", "priority": "urgent"}' in result.stderr  # what it was
    assert "Approved with your changes." in result.stderr
    assert "Tools: update_ticket (write, edited, ok)" in result.stdout
    assert '  turn 1: ticketing update_ticket {"ticket_id": "TCK-1007", "priority": "high"}' in (
        result.stdout
    )
    assert "      edited by you; ok" in result.stdout
    assert ticket(1007)["priority"] == "high"


def test_an_edit_that_is_never_valid_json_ends_as_a_rejection(desk: Path) -> None:
    result = run("agent", "ask", "Set TCK-1007 to urgent", input="e\nhigh\n[1]\n{oops\n")

    assert result.exit_code == 0, result.output
    assert result.stderr.count("That is not valid JSON") == 2
    assert "That is not a JSON object." in result.stderr
    assert "No valid arguments given: rejected." in result.stderr
    assert ticket(1007)["priority"] == "normal"


def test_the_prompt_stays_out_of_json_output(desk: Path) -> None:
    """Run as a real program with the answer piped in: standard output is the JSON alone."""
    done = subprocess.run(
        [sys.executable, "-m", "rag_assistant", "agent", "ask", "Set TCK-1007 to urgent", "--json"],
        cwd=desk,
        input="a\n",
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)
    assert data["tool_calls"][0]["approval"] == "approved"
    assert data["path"] == ["reason", "approval", "tools", "reason", "finish"]
    assert "Approval needed: update_ticket" in done.stderr
    assert "Approval needed" not in done.stdout


def test_a_new_ticket_is_shown_in_full_before_it_is_created(desk: Path) -> None:
    question = "Please open a ticket: PDF export gives a blank page. I am sam@oakfield.example"

    result = run("agent", "ask", question, input="a\n")

    assert result.exit_code == 0, result.output
    assert "Approval needed: create_ticket (adds new data)" in result.stderr
    assert "  subject: PDF export gives a blank page" in result.stderr
    assert "  requester_email: sam@oakfield.example" in result.stderr
    assert "Ticket TCK-1021 is open: PDF export gives a blank page." in result.stdout
    assert ticket(1021)["requester_email"] == "sam@oakfield.example"


# --------------------------------------------------------------------------- #
# agent chat
# --------------------------------------------------------------------------- #


def test_chat_holds_one_conversation_and_asks_before_a_write(desk: Path) -> None:
    typed = (
        "Hello!\nSet TCK-1002 to urgent\nr\nit is fine as it is\nSet TCK-1002 to urgent\na\nexit\n"
    )

    result = run("agent", "chat", input=typed)

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith("Ask a question. Type exit, or press Ctrl+D, to leave.")
    assert "Hello. I can answer questions" in result.stdout
    assert result.stderr.count("Approval needed: update_ticket") == 2
    assert result.stderr.index("Rejected.") < result.stderr.index("Approved.")
    assert result.stdout.index("nothing was changed") < result.stdout.index("TCK-1002 updated")
    assert result.stdout.count("Route: ") == 3
    assert ticket(1002)["priority"] == "urgent"


def test_chat_messages_share_one_conversation(desk: Path) -> None:
    """Passage numbers run on through a conversation: the second question's passage is [2]."""
    typed = (
        "How many days do customers in the EU have to ask for a refund?\n"
        "How many days do customers in the United States have to ask for a refund?\n"
    )

    result = run("agent", "chat", input=typed)

    assert result.exit_code == 0, result.output
    assert "within 14 days of payment [1]." in result.stdout
    assert "within 30 days of payment [2]." in result.stdout
    assert "  [2] Refund policy (United States) > Window" in result.stdout


def test_chat_ends_quietly_when_its_input_closes(desk: Path) -> None:
    result = run("agent", "chat", input="What is the status of TCK-1004?\n")

    assert result.exit_code == 0, result.output
    assert "TCK-1004 is resolved" in result.stdout
    assert "Traceback" not in result.output


def test_chat_skips_an_empty_line(desk: Path) -> None:
    result = run("agent", "chat", input="   \nHello!\nquit\n")

    assert result.exit_code == 0, result.output
    assert result.stdout.count("Route: ") == 1


# --------------------------------------------------------------------------- #
# agent demo
# --------------------------------------------------------------------------- #


def test_the_demo_shows_approve_reject_and_edit_without_any_key(
    support_desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live providers are selected and no key is set: the demo does not need them."""
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "pinecone")
    monkeypatch.setenv("RAG_VECTOR_STORE__PROVIDER", "pinecone")

    result = run("agent", "demo")

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert "Store at the start: 20 tickets; TCK-1007 has priority normal." in lines
    assert lines.count("Approval needed: create_ticket (adds new data)") == 1
    assert lines.count("Approval needed: update_ticket (changes existing data)") == 2
    waiting = [line for line in lines if line.startswith("Store while waiting: ")]
    after = [line for line in lines if line.startswith("Store now: ")]
    assert waiting == [
        "Store while waiting: 20 tickets; TCK-1007 has priority normal.",
        "Store while waiting: 21 tickets; TCK-1007 has priority normal.",
        "Store while waiting: 21 tickets; TCK-1007 has priority normal.",
    ]
    assert after == [
        "Store now: 21 tickets; TCK-1007 has priority normal.",  # approved: a ticket added
        "Store now: 21 tickets; TCK-1007 has priority normal.",  # rejected: nothing changed
        "Store now: 21 tickets; TCK-1007 has priority high.",  # edited: high, not urgent
    ]
    assert "Agent> Ticket TCK-1021 is open: PDF export gives a blank page." in lines
    assert "Agent> Understood. That was not approved, so nothing was changed." in lines


def test_the_demo_leaves_the_projects_own_tickets_alone(support_desk: Path) -> None:
    result = run("agent", "demo")

    assert result.exit_code == 0, result.output
    assert not (support_desk / "data" / "tickets").exists()
    assert "Your own tickets were not touched." in result.stdout


def test_the_demo_needs_the_seed_tickets(project: Path) -> None:
    result = run("agent", "demo")

    assert result.exit_code == 1
    assert "seed tickets were not found" in result.output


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
