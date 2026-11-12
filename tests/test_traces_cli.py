"""The `rag-assistant traces` commands, and what the agent commands say about tracing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import mcp.client.stdio  # noqa: F401  (CliRunner swaps sys.stderr; see test_agent_cli.py)
import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.tracing.fingerprint import settings_fingerprint
from rag_assistant.tracing.recorder import TraceRecorder

runner = CliRunner()

REFUND_QUESTION = "How many days do customers in the EU have to ask for a refund?"


def run(*args: str, input: str | None = None) -> Any:
    return runner.invoke(app, list(args), input=input)


@pytest.fixture
def desk(support_desk: Path) -> Path:
    assert run("ingest").exit_code == 0
    return support_desk


@pytest.fixture
def asked(desk: Path) -> Path:
    """A project where the agent has answered four different kinds of question."""
    for question in (
        "Hello",
        REFUND_QUESTION,
        "What is the status of TCK-1003?",
        "What is the status of TCK-9999?",
    ):
        assert run("agent", "ask", question).exit_code == 0
    return desk


def trace_file(project: Path) -> Path:
    return project / "data" / "traces" / "agent.jsonl"


# --------------------------------------------------------------------------- #
# Asking writes the local trace
# --------------------------------------------------------------------------- #


def test_every_question_asked_from_the_command_line_is_traced(asked: Path) -> None:
    lines = trace_file(asked).read_text(encoding="utf-8").splitlines()

    recorded = [json.loads(line) for line in lines]
    assert [item["route"] for item in recorded] == ["direct", "retrieval", "tool", "tool"]
    assert [item["question"] for item in recorded][1] == REFUND_QUESTION
    assert all(item["model"] == "rules-v1" and item["tokens_estimated"] for item in recorded)
    assert recorded[3]["tools"][0]["result"] == "error"
    assert {item["settings_fingerprint"] for item in recorded} == {
        settings_fingerprint(load_config())
    }


def test_the_offline_answer_says_nothing_about_langsmith(desk: Path) -> None:
    result = run("agent", "ask", REFUND_QUESTION)

    assert result.exit_code == 0
    assert "LangSmith" not in result.output and "Trace:" not in result.output


def test_json_output_names_the_trace_and_the_settings(desk: Path) -> None:
    result = run("agent", "ask", REFUND_QUESTION, "--json")

    data = json.loads(result.output)
    (recorded,) = (json.loads(line) for line in trace_file(desk).read_text().splitlines())
    assert data["trace_id"] == recorded["trace_id"]
    assert data["thread_id"] == recorded["thread_id"] != ""
    assert data["settings_fingerprint"] == settings_fingerprint(load_config())
    assert data["langsmith"] == ""


def test_a_chat_leaves_one_trace_per_question_in_one_thread(desk: Path) -> None:
    result = run("agent", "chat", input=f"Hello\n{REFUND_QUESTION}\n\n")

    assert result.exit_code == 0, result.output
    recorded = [json.loads(line) for line in trace_file(desk).read_text().splitlines()]
    assert [item["route"] for item in recorded] == ["direct", "retrieval"]
    assert len({item["thread_id"] for item in recorded}) == 1


def test_an_approved_change_is_traced_with_the_wait_kept_apart(desk: Path) -> None:
    result = run("agent", "ask", "Set the priority of TCK-1007 to urgent", input="a\n")

    assert result.exit_code == 0, result.output
    (recorded,) = (json.loads(line) for line in trace_file(desk).read_text().splitlines())
    assert [(e["node"], e["status"]) for e in recorded["nodes"]][:3] == [
        ("reason", "ok"),
        ("approval", "paused"),
        ("approval", "ok"),
    ]
    assert recorded["waiting_ms"] > 0
    assert recorded["tools"][0]["approval"] == "approved"


# --------------------------------------------------------------------------- #
# traces summary
# --------------------------------------------------------------------------- #


def test_summary_shows_the_four_signals(asked: Path) -> None:
    result = run("traces", "summary")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("4 questions in data/traces/agent.jsonl, ")
    assert "Routes  : tool 2, direct 1, retrieval 1" in lines
    assert "Outcomes: answered 4" in lines
    assert "Models  : rules-v1 4" in lines
    assert f"Settings: {settings_fingerprint(load_config())} 4" in lines
    # Latency: one row for the whole question and one per node that ran.
    assert "Latency in milliseconds" in lines
    rows = {line[2:17].strip(): line.split()[-5:] for line in lines if line.startswith("  ")}
    assert rows["whole question"][0] == "4"
    assert rows["route tool"][0] == "2" and rows["route retrieval"][0] == "1"
    assert rows["node reason"][0] == "7" and rows["node finish"][0] == "4"
    assert rows["node retrieve"][0] == "1" and rows["node tools"][0] == "2"
    # Tokens
    tokens = next(line for line in lines if line.startswith("Tokens  : "))
    assert "over 7 model turns" in tokens and tokens.endswith(
        "(estimated: the offline rule set has no real token counts)."
    )
    # Tool-call failures
    assert (
        "Failures: 1 tool call failed, 0 model calls failed, "
        "0 replies rejected by the answer check." in lines
    )
    tools = {line.split()[0]: line.split()[1:] for line in lines if line.startswith("  ")}
    assert tools["get_ticket"][:3] == ["2", "1", "0"]
    assert tools["search_knowledge_base"][:3] == ["1", "0", "0"]
    # Routing decisions
    assert "Routing decisions" in lines
    assert "      4  start > reason" in lines
    assert "      2  reason > tools" in lines
    assert "      1  reason > retrieve" in lines
    assert "      4  finish > end" in lines
    assert "LangSmith" not in result.output


def test_summary_columns_line_up(desk: Path) -> None:
    assert run("agent", "ask", "Set the priority of TCK-1007 to urgent", input="a\n").exit_code == 0

    lines = run("traces", "summary").output.splitlines()

    start = lines.index("Latency in milliseconds")
    table = lines[start + 1 : lines.index("", start)]
    assert any(line.startswith("  waiting for you ") for line in table)
    assert len({len(line) for line in table}) == 1


def test_summary_as_json_can_be_read_by_a_program(asked: Path) -> None:
    result = run("traces", "summary", "--json")

    data = json.loads(result.output)
    assert data["questions"] == 4
    assert data["routes"] == {"direct": 1, "retrieval": 1, "tool": 2}
    assert data["latency"]["by_node"]["reason"]["calls"] == 7
    assert data["latency"]["by_route"]["tool"]["calls"] == 2
    assert data["latency"]["question"]["max_ms"] >= data["latency"]["question"]["p50_ms"] > 0
    assert data["model_turns"] == 7 and data["tokens"]["input"] > 0
    assert data["tokens"]["questions_with_estimated_counts"] == 4
    assert data["failures"]["tool_errors"] == 1
    ticket = data["tools"]["get_ticket"]
    assert (ticket["calls"], ticket["errors"], ticket["rejected"]) == (2, 1, 0)
    assert data["langsmith"] == {"sent": 0, "failed": 0}
    assert data["routing"]["start > reason"] == 4


def test_summary_can_be_limited_to_the_most_recent_questions(asked: Path) -> None:
    result = run("traces", "summary", "--last", "2")

    lines = result.output.splitlines()
    assert lines[0].startswith("2 questions in ")
    assert "Routes  : tool 2" in lines


def test_summary_of_a_fallback_gives_the_reason(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_AGENT__MAX_RETRIES", "0")
    assert run("agent", "ask", "What is the status of TCK-9999?").exit_code == 0

    lines = run("traces", "summary").output.splitlines()

    assert "Routes  : fallback 1" in lines
    assert "Outcomes: fallback 1 (retries exhausted 1)" in lines
    assert "      1  tools > fallback" in lines


@pytest.mark.parametrize("command", [("summary",), ("show",), ("summary", "--json")])
def test_with_no_traces_the_commands_say_so(desk: Path, command: tuple[str, ...]) -> None:
    result = run("traces", *command)

    assert result.exit_code == 1
    assert "No traces yet in data/traces/agent.jsonl. Ask the agent something first." in (
        result.output
    )


def test_a_damaged_trace_file_is_named_not_a_stack_trace(asked: Path) -> None:
    with trace_file(asked).open("a", encoding="utf-8") as stream:
        stream.write("{half a line\n")

    result = run("traces", "summary")

    assert result.exit_code == 1
    assert "line 5: not valid JSON" in result.output
    assert "Traceback" not in result.output


# --------------------------------------------------------------------------- #
# traces show and traces clear
# --------------------------------------------------------------------------- #


def test_show_walks_through_the_last_question(asked: Path) -> None:
    result = run("traces", "show")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert " tool, answered, " in lines[0]
    (recorded,) = TraceRecorder(trace_file(asked)).read(last=1)
    assert lines[0].endswith(f"[{recorded['trace_id']}]")  # the ID to look up in LangSmith
    assert lines[1] == "Q: What is the status of TCK-9999?"
    assert lines[2].startswith("A: ")
    steps = [line.split()[0] for line in lines[3:] if line.startswith("  ") and " ms" in line]
    assert steps == ["reason", "tools", "get_ticket", "reason", "finish"]
    failed = next(line for line in lines if line.strip().startswith("get_ticket"))
    assert "(read) error" in failed and "There is no ticket TCK-9999." in failed
    assert lines[-1].startswith(
        f"  rules-v1, agent prompt v1, settings {settings_fingerprint(load_config())}; "
    )
    assert lines[-1].endswith("(estimated); 1 failure")


def test_show_can_go_further_back(asked: Path) -> None:
    result = run("traces", "show", "--last", "3")

    questions = [line for line in result.output.splitlines() if line.startswith("Q: ")]
    assert questions == [
        f"Q: {REFUND_QUESTION}",
        "Q: What is the status of TCK-1003?",
        "Q: What is the status of TCK-9999?",
    ]


def test_show_marks_the_pause_and_the_decision(desk: Path) -> None:
    assert run("agent", "ask", "Set the priority of TCK-1007 to urgent", input="a\n").exit_code == 0

    output = run("traces", "show").output

    assert "paused for approval" in output
    assert "update_ticket (write, approved) ok" in output
    assert " ms for approval" in output


def test_clear_asks_first_and_then_removes_the_file(asked: Path) -> None:
    kept = run("traces", "clear", input="n\n")
    assert kept.exit_code == 1 and trace_file(asked).exists()

    removed = run("traces", "clear", "--yes")

    assert removed.exit_code == 0
    assert "Deleted data/traces/agent.jsonl (4 traces)." in removed.output
    assert not trace_file(asked).exists()
    assert "There is no trace file" in run("traces", "clear", "--yes").output


def test_the_trace_file_can_live_somewhere_else(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_PATHS__TRACES", "elsewhere/runs.jsonl")

    assert run("agent", "ask", "Hello").exit_code == 0

    assert (desk / "elsewhere" / "runs.jsonl").exists() and not trace_file(desk).exists()
    assert run("traces", "summary").output.startswith("1 question in elsewhere/runs.jsonl, ")


# --------------------------------------------------------------------------- #
# LangSmith from the command line
# --------------------------------------------------------------------------- #


@pytest.fixture
def langsmith(desk: Path, monkeypatch: pytest.MonkeyPatch, langsmith_simulator: Any) -> Any:
    monkeypatch.setenv("RAG_TRACING__PROVIDER", "langsmith")
    monkeypatch.setenv("RAG_TRACING__ENDPOINT", langsmith_simulator.url)
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    return langsmith_simulator


def test_with_langsmith_on_the_answer_says_the_trace_was_sent(langsmith: Any) -> None:
    result = run("agent", "ask", REFUND_QUESTION)

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == "Trace: sent to LangSmith."
    (root,) = langsmith.named("support-agent")
    assert {"route:retrieval", "prompt:agent-v1", "model:rules-v1"} <= set(root["tags"])
    assert run("traces", "summary").output.splitlines()[-1] == "LangSmith: 1 sent, 0 not sent."


def test_json_output_reports_the_langsmith_status(langsmith: Any) -> None:
    data = json.loads(run("agent", "ask", REFUND_QUESTION, "--json").output)

    assert data["langsmith"] == "sent"


def test_a_refused_key_is_one_line_after_the_answer(langsmith: Any) -> None:
    langsmith.reject_api_key = True

    result = run("agent", "ask", REFUND_QUESTION)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("Customers in the European Union can ask for a refund")
    assert lines[-1] == (
        "Trace: not sent to LangSmith (the API key was not accepted (check LANGSMITH_API_KEY "
        "and the region endpoint)). The local trace was still written."
    )
    assert "test-langsmith-key" not in result.output
    assert "WARNING" not in result.output and "Traceback" not in result.output
    assert run("traces", "summary").output.splitlines()[-1] == "LangSmith: 0 sent, 1 not sent."


def test_a_langsmith_failure_is_not_also_logged_as_sdk_warnings(langsmith: Any, desk: Path) -> None:
    """Run as a real program: the one "Trace:" line is all that is said about it."""
    langsmith.reject_api_key = True

    done = subprocess.run(
        [sys.executable, "-m", "rag_assistant", "agent", "ask", REFUND_QUESTION],
        cwd=desk,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines()[-1].startswith("Trace: not sent to LangSmith (the API key")
    assert "langsmith" not in done.stderr and "WARNING" not in done.stderr


def test_langsmith_without_a_key_stops_before_asking(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__PROVIDER", "langsmith")

    result = run("agent", "ask", REFUND_QUESTION)

    assert result.exit_code == 1
    assert "LANGSMITH_API_KEY" in result.output
    assert not trace_file(desk).exists()


def test_doctor_reports_whether_tracing_is_ready(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "tracing" in run("doctor").output
    monkeypatch.setenv("RAG_TRACING__PROVIDER", "langsmith")

    missing = run("doctor")

    assert "LANGSMITH_API_KEY" in missing.output
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    assert run("doctor").exit_code == 0


def test_an_endpoint_that_is_not_a_url_is_refused(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__ENDPOINT", "eu")

    result = run("agent", "ask", "Hello")

    assert result.exit_code == 2
    assert "tracing" in result.output and "endpoint" in result.output


# --------------------------------------------------------------------------- #
# Cost of having it
# --------------------------------------------------------------------------- #


def test_commands_that_do_not_run_the_agent_do_not_load_langsmith(desk: Path) -> None:
    script = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from rag_assistant.cli import app\n"
        "for command in (['doctor'], ['traces', 'summary'], ['search', 'refund']):\n"
        "    CliRunner().invoke(app, command)\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('langsmith', 'langgraph')))\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, cwd=desk, check=True
    )

    assert done.stdout.strip() == "[]"
