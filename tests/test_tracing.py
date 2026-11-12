"""Tracing: the local trace that is always written, and LangSmith when it is switched on.

LangSmith is exercised through the real `langsmith`, LangChain and LangGraph
packages against a local stand-in that keeps every run it is sent.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langsmith.run_trees import RunTree
from typer.testing import CliRunner

from rag_assistant.agent.models import ScriptedAgentModel, Step, say, use
from rag_assistant.agent.runner import Agent, AgentResult, Paused, build_agent
from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.llm.base import LLMError
from rag_assistant.tracing.fingerprint import fingerprint_inputs, settings_fingerprint
from rag_assistant.tracing.langsmith import (
    SKIPPED,
    TextFreeClient,
    TracingError,
    build_langsmith,
)
from rag_assistant.tracing.recorder import (
    FORMAT_VERSION,
    NodeEvent,
    ToolEvent,
    Trace,
    TraceError,
    TraceRecorder,
    as_json,
    latency,
    summarize,
)

runner = CliRunner()

SEARCH_EU = ("search_knowledge_base", {"query": "refund days", "region": "eu"})
EU_ANSWER = "Customers in the European Union can ask for a refund within 14 days of payment [1]."
RAISE_1007 = ("update_ticket", {"ticket_id": "TCK-1007", "priority": "urgent"})


@pytest.fixture
def desk(support_desk: Path) -> Path:
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    return support_desk


def with_usage(message: AIMessage, input_tokens: int, output_tokens: int) -> AIMessage:
    message.usage_metadata = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    return message


def agent_with(steps: list[Step], **agent_settings: Any) -> Agent:
    """The agent the settings describe (recorder and LangSmith included), with a script."""
    env = dict(os.environ)
    env.update({f"RAG_AGENT__{name.upper()}": str(value) for name, value in agent_settings.items()})
    return build_agent(load_config(env=env), model=ScriptedAgentModel(steps))


def traces(project: Path) -> list[Trace]:
    return TraceRecorder(project / "data" / "traces" / "agent.jsonl").read()


# --------------------------------------------------------------------------- #
# The settings fingerprint
# --------------------------------------------------------------------------- #


def test_the_fingerprint_is_stable_and_short(project: Path) -> None:
    first = settings_fingerprint(load_config())

    assert first == settings_fingerprint(load_config())
    assert len(first) == 12 and int(first, 16) >= 0


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RAG_RETRIEVAL__TOP_K", "8"),
        ("RAG_INGESTION__CHUNK_SIZE", "300"),
        ("RAG_AGENT__MAX_RETRIES", "1"),
        ("RAG_LLM__PROMPT_VERSION", "v2"),
        ("RAG_AGENT__PROMPT_VERSION", "v2"),
        ("RAG_EMBEDDING__PROVIDER", "pinecone"),  # also changes the effective threshold
        ("RAG_RETRIEVAL__ABSTAIN_THRESHOLD", "0.5"),
    ],
)
def test_a_setting_that_changes_behaviour_changes_the_fingerprint(
    project: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    before = settings_fingerprint(load_config())
    monkeypatch.setenv(name, value)

    assert settings_fingerprint(load_config()) != before


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RAG_APP__LOG_LEVEL", "DEBUG"),
        ("RAG_PATHS__TRACES", "elsewhere/traces.jsonl"),
        ("RAG_TRACING__PROJECT", "another-project"),
        ("RAG_TRACING__SEND_CONTENT", "false"),
    ],
)
def test_a_setting_that_does_not_change_behaviour_leaves_it_alone(
    project: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    before = settings_fingerprint(load_config())
    monkeypatch.setenv(name, value)

    assert settings_fingerprint(load_config()) == before


def test_the_fingerprint_covers_defaults_that_were_filled_in(project: Path) -> None:
    effective = fingerprint_inputs(load_config())["effective"]

    assert effective == {
        "embedding_model": "hashing-v1",
        "answer_model": "extractive-v1",
        "abstain_threshold": 0.2,
    }


# --------------------------------------------------------------------------- #
# The local trace file and its summary
# --------------------------------------------------------------------------- #


def node(name: str, ms: float, status: str = "ok", **more: Any) -> NodeEvent:
    event = NodeEvent(
        node=name, ms=ms, status="ok", note="", input_tokens=0, output_tokens=0, tool_calls=0
    )
    event.update({"status": status, **more})  # type: ignore[typeddict-item]
    return event


def tool(name: str, result: str = "ok", ms: float = 10.0, server: str = "ticketing") -> ToolEvent:
    return ToolEvent(
        name=name, server=server, access="read", result=result, approval="", ms=ms, detail=""
    )


def trace(**fields: Any) -> Trace:
    base = Trace(
        version=FORMAT_VERSION,
        trace_id="t",
        thread_id="c",
        started_at="2026-11-12T08:00:00Z",
        duration_ms=100.0,
        waiting_ms=0.0,
        question="q",
        answer="a",
        outcome="answered",
        route="direct",
        fallback_reason="",
        steps=1,
        retries=0,
        model="rules-v1",
        prompt_version="v1",
        settings_fingerprint="abc",
        tokens_estimated=True,
        input_tokens=10,
        output_tokens=2,
        nodes=[node("reason", 5.0), node("finish", 0.1)],
        routing=["start", "reason", "finish", "end"],
        tools=[],
        langsmith="",
    )
    base.update(fields)  # type: ignore[typeddict-item]
    return base


def test_percentiles_use_the_nearest_rank() -> None:
    values = [float(n) for n in range(1, 21)]  # 1..20

    result = latency(values)

    assert (result.calls, result.mean, result.p50, result.p95, result.max) == (
        20,
        10.5,
        10.0,
        19.0,
        20.0,
    )
    assert latency([7.0]).p95 == 7.0
    assert latency([]).calls == 0


def test_traces_are_appended_and_read_back_in_order(tmp_path: Path) -> None:
    recorder = TraceRecorder(tmp_path / "deep" / "agent.jsonl")
    assert recorder.read() == []

    for number in range(3):
        recorder.write(trace(trace_id=f"t{number}"))

    assert [t["trace_id"] for t in recorder.read()] == ["t0", "t1", "t2"]
    assert [t["trace_id"] for t in recorder.read(last=2)] == ["t1", "t2"]
    assert recorder.clear() == 3 and not recorder.path.exists()


@pytest.mark.parametrize(
    ("line", "problem"),
    [("{not json", "line 2: not valid JSON"), ('{"version": 99}', "line 2: not a version 1")],
)
def test_a_damaged_trace_file_is_reported_with_the_line(
    tmp_path: Path, line: str, problem: str
) -> None:
    recorder = TraceRecorder(tmp_path / "agent.jsonl")
    recorder.write(trace())
    with recorder.path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")

    with pytest.raises(TraceError, match=problem):
        recorder.read()


def test_the_summary_adds_up_latency_tokens_failures_and_routing() -> None:
    items = [
        trace(),
        trace(
            route="tool",
            duration_ms=300.0,
            steps=2,
            retries=1,
            input_tokens=100,
            output_tokens=20,
            tokens_estimated=False,
            model="claude-haiku-5-5",
            nodes=[
                node("reason", 50.0, input_tokens=40, output_tokens=5),
                node("tools", 200.0, tool_calls=2),
                node("reason", 30.0),
                node("finish", 0.2),
            ],
            routing=["start", "reason", "tools", "reason", "finish", "end"],
            tools=[tool("get_ticket", "error", 150.0), tool("get_ticket", "ok", 50.0)],
        ),
        trace(
            route="fallback",
            outcome="fallback",
            fallback_reason="retries_exhausted",
            duration_ms=20.0,
            waiting_ms=4000.0,
            nodes=[
                node("reason", 1.0, note="model_error"),
                node("approval", 0.5, status="paused"),
                node("approval", 0.1),
                node("finish", 0.1, note="reply_rejected"),
                node("fallback", 0.0),
            ],
            routing=["start", "reason", "approval", "finish", "fallback", "end"],
            tools=[tool("update_ticket", "rejected", 0.1)],
            langsmith="failed: 401",
        ),
    ]

    summary = summarize(items)

    assert summary.questions == 3
    assert summary.routes == {"direct": 1, "tool": 1, "fallback": 1}
    assert summary.outcomes == {"answered": 2, "fallback": 1}
    assert summary.fallback_reasons == {"retries_exhausted": 1}
    assert summary.question_latency.max == 300.0 and summary.question_latency.calls == 3
    assert summary.waiting.calls == 1 and summary.waiting.max == 4000.0
    assert summary.nodes["reason"].calls == 4 and summary.nodes["reason"].max == 50.0
    assert summary.nodes["approval"].calls == 1  # the paused execution is not counted as work
    assert (summary.input_tokens, summary.output_tokens) == (120, 24)
    assert summary.estimated_questions == 2 and summary.model_turns == 4
    assert (summary.tool_errors, summary.model_errors, summary.rejected_replies) == (1, 1, 1)
    assert summary.tools["get_ticket"].calls == 2 and summary.tools["get_ticket"].errors == 1
    assert summary.tools["get_ticket"].latency.mean == 100.0
    assert summary.tools["update_ticket"].rejected == 1
    assert summary.transitions["start > reason"] == 3
    assert summary.transitions["reason > tools"] == 1
    assert summary.transitions["finish > fallback"] == 1
    assert (summary.langsmith_sent, summary.langsmith_failed) == (0, 1)
    data = as_json(summary)
    assert data["latency"]["by_node"]["tools"]["mean_ms"] == 200.0
    assert data["failures"] == {"tool_errors": 1, "model_errors": 1, "rejected_replies": 1}
    assert json.loads(json.dumps(data)) == data


# --------------------------------------------------------------------------- #
# What the agent records for each question
# --------------------------------------------------------------------------- #


def test_every_question_leaves_one_local_trace(desk: Path) -> None:
    agent = agent_with([with_usage(use(SEARCH_EU), 900, 30), with_usage(say(EU_ANSWER), 1500, 40)])

    result = agent.ask("How long do I have to ask for a refund?")

    (recorded,) = traces(desk)
    assert recorded["trace_id"] == result.trace_id and len(result.trace_id) == 32
    assert recorded["thread_id"] == result.thread_id
    assert recorded["question"] == "How long do I have to ask for a refund?"
    assert recorded["answer"] == EU_ANSWER
    assert (recorded["outcome"], recorded["route"]) == ("answered", "retrieval")
    assert recorded["routing"] == ["start", "reason", "retrieve", "reason", "finish", "end"]
    assert [event["node"] for event in recorded["nodes"]] == [
        "reason",
        "retrieve",
        "reason",
        "finish",
    ]
    assert all(event["status"] == "ok" and event["ms"] >= 0 for event in recorded["nodes"])
    # Tokens are recorded on the model turn that used them, and add up for the question.
    assert [(e["input_tokens"], e["output_tokens"]) for e in recorded["nodes"]] == [
        (900, 30),
        (0, 0),
        (1500, 40),
        (0, 0),
    ]
    assert (recorded["input_tokens"], recorded["output_tokens"]) == (2400, 70)
    assert recorded["tokens_estimated"] is False
    (searched,) = recorded["tools"]
    assert (searched["name"], searched["server"], searched["result"]) == (
        "search_knowledge_base",
        "knowledge-base",
        "ok",
    )
    assert searched["ms"] > 0
    assert recorded["nodes"][1]["tool_calls"] == 1
    assert recorded["duration_ms"] >= sum(e["ms"] for e in recorded["nodes"]) * 0.5
    assert recorded["settings_fingerprint"] == settings_fingerprint(load_config())
    assert recorded["model"] == "scripted" and recorded["prompt_version"] == "v1"
    assert recorded["langsmith"] == ""
    assert result.settings_fingerprint == recorded["settings_fingerprint"]


def test_failures_are_recorded_where_they_happened(desk: Path) -> None:
    agent = agent_with(
        [
            LLMError("overloaded", retryable=True),
            use(("get_ticket", {"ticket_id": "TCK-9999"})),
            say("You have 90 days [7]."),
            say("There is no ticket TCK-9999."),
        ],
        max_retries=5,
    )

    result = agent.ask("Status of TCK-9999?")

    (recorded,) = traces(desk)
    assert result.outcome == "answered" and result.text == "There is no ticket TCK-9999."
    assert result.retries == recorded["retries"] == 3
    notes = [(event["node"], event["note"]) for event in recorded["nodes"] if event["note"]]
    assert notes == [("reason", "model_error"), ("finish", "reply_rejected")]
    (failed,) = recorded["tools"]
    assert (failed["name"], failed["result"]) == ("get_ticket", "error")
    assert failed["detail"].endswith("There is no ticket TCK-9999.")
    summary = summarize([recorded])
    assert (summary.tool_errors, summary.model_errors, summary.rejected_replies) == (1, 1, 1)


def test_a_fallback_is_traced_with_its_reason(desk: Path) -> None:
    agent = agent_with([use(("get_ticket", {"ticket_id": "TCK-9999"}))], max_retries=0)

    agent.ask("Status of TCK-9999?")

    (recorded,) = traces(desk)
    assert (recorded["outcome"], recorded["route"]) == ("fallback", "fallback")
    assert recorded["fallback_reason"] == "retries_exhausted"
    assert recorded["routing"] == ["start", "reason", "tools", "fallback", "end"]


def test_a_paused_question_is_one_trace_with_its_wait_kept_apart(desk: Path) -> None:
    agent = agent_with([use(RAISE_1007), say("TCK-1007 is now urgent.")])

    began = time.perf_counter()
    waiting = agent.start("Make TCK-1007 urgent")
    assert isinstance(waiting, Paused)
    assert traces(desk) == []  # nothing is written until the question is dealt with
    time.sleep(0.2)
    result = agent.resume(waiting, {"call_1": {"action": "approve"}})
    wall_ms = (time.perf_counter() - began) * 1000

    assert isinstance(result, AgentResult)
    (recorded,) = traces(desk)
    assert [(event["node"], event["status"]) for event in recorded["nodes"]] == [
        ("reason", "ok"),
        ("approval", "paused"),
        ("approval", "ok"),
        ("tools", "ok"),
        ("reason", "ok"),
        ("finish", "ok"),
    ]
    assert recorded["waiting_ms"] >= 200
    # Work and waiting are separate, and together they are the time that passed.
    assert recorded["duration_ms"] + recorded["waiting_ms"] <= wall_ms + 1
    assert recorded["duration_ms"] > 0
    assert recorded["routing"] == [
        "start",
        "reason",
        "approval",
        "tools",
        "reason",
        "finish",
        "end",
    ]
    (write,) = recorded["tools"]
    assert (write["name"], write["access"], write["approval"]) == (
        "update_ticket",
        "write",
        "approved",
    )


def test_each_question_of_a_conversation_gets_its_own_trace(desk: Path) -> None:
    agent = agent_with([say("Hello."), use(SEARCH_EU), say(EU_ANSWER)])

    agent.ask("Hi", thread_id="chat")
    agent.ask("Refund window?", thread_id="chat")

    first, second = traces(desk)
    assert first["thread_id"] == second["thread_id"] == "chat"
    assert first["trace_id"] != second["trace_id"]
    assert (first["route"], second["route"]) == ("direct", "retrieval")
    assert len(first["nodes"]) == 2 and len(second["nodes"]) == 4


def test_an_agent_without_a_recorder_writes_nothing(desk: Path) -> None:
    config = load_config()
    from rag_assistant.agent.tools import build_toolbox

    agent = Agent(ScriptedAgentModel([say("Hello.")]), build_toolbox(config), system_prompt="s")

    result = agent.ask("Hi")

    assert result.outcome == "answered" and result.langsmith == ""
    assert not (desk / "data" / "traces").exists()


# --------------------------------------------------------------------------- #
# LangSmith, switched on by settings
# --------------------------------------------------------------------------- #


@pytest.fixture(params=["batch", "multipart"])
def langsmith(
    request: pytest.FixtureRequest,
    desk: Path,
    monkeypatch: pytest.MonkeyPatch,
    langsmith_simulator: Any,
) -> Any:
    """LangSmith switched on, once for each way the SDK can deliver runs.

    The hosted service asks for the multipart endpoint; the JSON batch endpoint is
    what the SDK falls back to. What arrives has to be the same.
    """
    langsmith_simulator.multipart = request.param == "multipart"
    monkeypatch.setenv("RAG_TRACING__PROVIDER", "langsmith")
    monkeypatch.setenv("RAG_TRACING__ENDPOINT", langsmith_simulator.url)
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    return langsmith_simulator


def metadata(run: dict[str, Any]) -> dict[str, Any]:
    return dict((run.get("extra") or {}).get("metadata") or {})


def test_settings_alone_switch_langsmith_on(langsmith: Any) -> None:
    agent = agent_with([use(SEARCH_EU), say(EU_ANSWER)])

    result = agent.ask("How long do I have to ask for a refund?")

    assert result.langsmith == "sent"
    assert langsmith.headers[-1]["x-api-key"] == "test-langsmith-key"
    (root,) = langsmith.named("support-agent")
    fingerprint = settings_fingerprint(load_config())
    assert root.get("parent_run_id") is None
    assert root["session_name"] == "rag-agentic-assistant"
    assert set(root["tags"]) == {
        "route:retrieval",
        "outcome:answered",
        "prompt:agent-v1",
        f"settings:{fingerprint}",
        "model:scripted",
    }
    details = metadata(root)
    assert details["route"] == "retrieval" and details["settings_fingerprint"] == fingerprint
    assert details["prompt_version"] == "v1" and details["thread_id"] == result.thread_id
    assert details["question_id"] == result.trace_id
    assert details["path"] == "reason > retrieve > reason > finish"
    assert root["inputs"] == {"question": "How long do I have to ask for a refund?"}
    assert root["outputs"] == {"answer": EU_ANSWER, "outcome": "answered", "route": "retrieval"}
    assert root.get("end_time") and not root.get("error")


def test_nodes_and_tool_calls_are_nested_under_the_question(langsmith: Any) -> None:
    agent_with([use(SEARCH_EU), say(EU_ANSWER)]).ask("How long do I have to ask for a refund?")

    runs = {run["id"]: run for run in langsmith.runs()}
    (root,) = langsmith.named("support-agent")
    (graph,) = langsmith.named("LangGraph")
    assert graph["parent_run_id"] == root["id"]
    nodes = [run for run in runs.values() if run.get("parent_run_id") == graph["id"]]
    assert sorted(run["name"] for run in nodes) == ["finish", "reason", "reason", "retrieve"]
    assert all(run["trace_id"] == root["id"] for run in runs.values())
    # The tool call is a run of type "tool" under the node that made it.
    (searched,) = langsmith.named("search_knowledge_base")
    (retrieve,) = langsmith.named("retrieve")
    assert searched["run_type"] == "tool" and searched["parent_run_id"] == retrieve["id"]
    assert searched["inputs"] == {"query": "refund days", "region": "eu"}
    assert searched["outputs"]["outcome"] == "ok" and not searched.get("error")
    assert metadata(searched)["server"] == "knowledge-base"
    assert all(run.get("end_time") for run in runs.values())


def test_a_failed_tool_call_is_marked_as_failed_in_langsmith(langsmith: Any) -> None:
    agent = agent_with(
        [use(("get_ticket", {"ticket_id": "TCK-9999"})), say("There is no ticket TCK-9999.")]
    )

    agent.ask("Status of TCK-9999?")

    (failed,) = langsmith.named("get_ticket")
    assert failed["run_type"] == "tool"
    assert failed["error"].endswith("There is no ticket TCK-9999.")
    (root,) = langsmith.named("support-agent")
    assert not root.get("error")  # the question itself was answered
    assert "route:tool" in root["tags"]


def test_a_fallback_is_tagged_with_its_route_and_reason(langsmith: Any) -> None:
    agent_with([use(("get_ticket", {"ticket_id": "TCK-9999"}))], max_retries=0).ask("Status?")

    (root,) = langsmith.named("support-agent")
    assert {"route:fallback", "outcome:fallback"} <= set(root["tags"])
    assert metadata(root)["fallback_reason"] == "retries_exhausted"


def test_a_pause_and_its_resume_are_two_traces_of_one_thread(langsmith: Any) -> None:
    agent = agent_with([use(RAISE_1007), say("TCK-1007 is now urgent.")])

    waiting = agent.start("Make TCK-1007 urgent")
    assert isinstance(waiting, Paused)
    first_only = langsmith.named("support-agent")
    result = agent.resume(waiting, {"call_1": {"action": "approve"}})

    assert isinstance(result, AgentResult) and result.langsmith == "sent"
    assert len(first_only) == 1 and "paused:approval" in first_only[0]["tags"]
    assert first_only[0]["outputs"] == {"waiting_for_approval": ["update_ticket"]}
    paused, resumed = langsmith.named("support-agent")
    assert "route:tool" not in paused["tags"] and "route:tool" in resumed["tags"]
    assert resumed["inputs"] == {"decisions": {"call_1": "approve"}}
    assert metadata(paused)["thread_id"] == metadata(resumed)["thread_id"] == result.thread_id
    assert metadata(paused)["question_id"] == metadata(resumed)["question_id"]
    (write,) = langsmith.named("update_ticket")
    assert metadata(write)["approval"] == "approved" and metadata(write)["access"] == "write"


def test_text_can_be_kept_out_of_what_is_sent(
    langsmith: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__SEND_CONTENT", "false")
    agent = agent_with([use(SEARCH_EU), say(EU_ANSWER)])

    result = agent.ask("How long do I have to ask for a refund?")

    assert result.langsmith == "sent" and result.text == EU_ANSWER
    sent = json.dumps([body for _, _, body in langsmith.requests])
    assert "14 days" not in sent and "refund days" not in sent
    assert "How long do I have" not in sent
    (root,) = langsmith.named("support-agent")
    assert "route:retrieval" in root["tags"]  # structure and tags still arrive
    assert len(langsmith.named("search_knowledge_base")) == 1


def test_with_text_kept_out_a_failed_tool_is_marked_without_its_message(
    langsmith: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__SEND_CONTENT", "false")
    agent = agent_with(
        [use(("get_ticket", {"ticket_id": "TCK-9999"})), say("There is no ticket TCK-9999.")]
    )

    agent.ask("Status of TCK-9999?")

    (failed,) = langsmith.named("get_ticket")
    assert failed["error"] == "error (text not sent)"  # still counted as a failure
    assert "TCK-9999" not in json.dumps([body for _, _, body in langsmith.requests])


def test_with_text_kept_out_a_pause_does_not_send_the_pending_call(
    langsmith: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LangGraph pauses by raising, and the message would carry the call's arguments."""
    monkeypatch.setenv("RAG_TRACING__SEND_CONTENT", "false")
    agent = agent_with([use(RAISE_1007), say("TCK-1007 is now urgent.")])

    waiting = agent.start("Make TCK-1007 urgent")
    assert isinstance(waiting, Paused)
    agent.resume(waiting, {"call_1": {"action": "approve"}})

    sent = json.dumps([body for _, _, body in langsmith.requests])
    assert "TCK-1007" not in sent and "urgent" not in sent
    paused, _ = langsmith.named("approval")
    assert paused["error"] == "GraphInterrupt (text not sent)"
    (write,) = langsmith.named("update_ticket")
    assert metadata(write)["approval"] == "approved" and not write.get("error")


def test_with_text_sent_a_pause_shows_as_an_interrupt_on_the_approval_node(
    langsmith: Any,
) -> None:
    agent = agent_with([use(RAISE_1007), say("TCK-1007 is now urgent.")])

    waiting = agent.start("Make TCK-1007 urgent")
    assert isinstance(waiting, Paused)

    (paused,) = langsmith.named("approval")
    assert paused["error"].startswith("GraphInterrupt(")
    (root,) = langsmith.named("support-agent")
    assert not root.get("error") and not langsmith.named("LangGraph")[0].get("error")


ASK_IN_A_NEW_PROCESS = """
from langsmith.run_trees import get_cached_client
from rag_assistant.agent.models import ScriptedAgentModel, say, use
from rag_assistant.agent.runner import build_agent
from rag_assistant.config import load_config

search = ("search_knowledge_base", {"query": "refund days", "region": "eu"})
script = [use(search), say("14 days [1].")]
result = build_agent(load_config(), model=ScriptedAgentModel(script)).ask("Refund window?")
get_cached_client().flush()  # anything LangChain queued on the environment's say-so
print(result.outcome, repr(result.langsmith))
"""

TRACE_IN_A_NEW_PROCESS = """
import langsmith as ls
from langsmith.run_trees import get_cached_client

with ls.trace("control", inputs={"n": 1}):
    pass
get_cached_client().flush()
"""


def in_a_new_process(script: str, cwd: Path) -> str:
    """LangSmith reads its environment variables once per process, so use a fresh one."""
    done = subprocess.run(
        [sys.executable, "-c", script], cwd=cwd, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_with_tracing_set_to_none_nothing_is_sent_whatever_the_environment_says(
    desk: Path, monkeypatch: pytest.MonkeyPatch, langsmith_simulator: Any
) -> None:
    """LANGSMITH_TRACING in the environment would normally switch tracing on by itself."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-langsmith-key")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", langsmith_simulator.url)

    printed = in_a_new_process(ASK_IN_A_NEW_PROCESS, desk)

    assert printed == "answered ''"
    assert langsmith_simulator.runs() == []
    assert len(traces(desk)) == 1  # the local trace is written all the same

    # The same environment does send a run that this project's settings have no say over,
    # so the silence above is the agent's doing.
    in_a_new_process(TRACE_IN_A_NEW_PROCESS, desk)
    assert [run["name"] for run in langsmith_simulator.runs()] == ["control"]


def test_langsmith_refusing_the_key_does_not_cost_the_answer(langsmith: Any, desk: Path) -> None:
    langsmith.reject_api_key = True
    agent = agent_with([use(SEARCH_EU), say(EU_ANSWER)])

    result = agent.ask("How long do I have to ask for a refund?")

    assert result.outcome == "answered" and result.text == EU_ANSWER
    assert result.langsmith.startswith("failed: the API key was not accepted")
    assert "test-langsmith-key" not in result.langsmith
    (recorded,) = traces(desk)
    assert recorded["langsmith"] == result.langsmith


def test_langsmith_being_unreachable_does_not_cost_the_answer(
    langsmith: Any, desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__ENDPOINT", "http://127.0.0.1:9")  # nothing listens here
    agent = agent_with([say("Hello."), say("Hello again.")])

    started = time.perf_counter()
    first = agent.ask("Hi", thread_id="chat")
    first_took = time.perf_counter() - started

    assert first.text == "Hello."
    assert first.langsmith == "failed: could not reach http://127.0.0.1:9"
    assert first_took < 60

    # One question pays for the SDK's retries; the rest of the session does not.
    started = time.perf_counter()
    second = agent.ask("Hi again", thread_id="chat")

    assert second.text == "Hello again."
    assert second.langsmith == f"failed: {SKIPPED}"
    assert time.perf_counter() - started < 2
    assert [t["langsmith"] for t in traces(desk)] == [first.langsmith, second.langsmith]
    assert summarize(traces(desk)).langsmith_failed == 2


def test_after_a_failure_nothing_more_is_sent_in_that_session(langsmith: Any) -> None:
    langsmith.reject_api_key = True
    agent = agent_with([say("Hello."), say("Hello again.")])
    agent.ask("Hi")
    langsmith.reject_api_key = False
    seen = len(langsmith.requests)

    result = agent.ask("Hi again")

    assert result.langsmith == f"failed: {SKIPPED}"
    assert len(langsmith.requests) == seen


def test_langsmith_selected_without_a_key_is_an_error(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__PROVIDER", "langsmith")

    with pytest.raises(TracingError, match="LANGSMITH_API_KEY is not set"):
        build_langsmith(load_config())
    assert build_langsmith(load_config(env={})) is None


def test_the_project_name_comes_from_settings(
    langsmith: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_TRACING__PROJECT", "support-desk-dev")

    agent_with([say("Hello.")]).ask("Hi")

    assert {run["session_name"] for run in langsmith.runs()} == {"support-desk-dev"}


# --------------------------------------------------------------------------- #
# The Claude model's calls inside the trace
# --------------------------------------------------------------------------- #


def test_claude_calls_are_traced_under_the_reason_node_with_their_tokens(
    langsmith: Any, desk: Path, monkeypatch: pytest.MonkeyPatch, claude_simulator: Any
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("RAG_LLM__MAX_RETRIES", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_simulator.url)
    claude_simulator.turns += [
        [
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "get_ticket",
                "input": {"ticket_id": "TCK-1003"},
            }
        ],
        [{"type": "text", "text": "TCK-1003 is pending."}],
    ]

    result = build_agent(load_config()).ask("What is the status of TCK-1003?")

    assert result.outcome == "answered" and result.langsmith == "sent"
    assert (result.input_tokens, result.output_tokens) == (200, 40)
    model_runs = [run for run in langsmith.runs() if run["run_type"] == "llm"]
    reason_ids = {run["id"] for run in langsmith.named("reason")}
    assert len(model_runs) == 2 and len(reason_ids) == 2
    assert {run["parent_run_id"] for run in model_runs} == reason_ids
    for run in model_runs:
        assert metadata(run)["ls_model_name"] == "claude-haiku-5-5"
        usage = run["outputs"]["generations"][0][0]["message"]["kwargs"]["usage_metadata"]
        assert (usage["input_tokens"], usage["output_tokens"]) == (100, 20)
    (root,) = langsmith.named("support-agent")
    assert "model:claude-haiku-5-5" in root["tags"] and "route:tool" in root["tags"]
    # The local trace has the same counts, per model turn.
    (recorded,) = traces(desk)
    assert recorded["tokens_estimated"] is False
    assert [(e["input_tokens"], e["output_tokens"]) for e in recorded["nodes"]] == [
        (100, 20),
        (0, 0),
        (100, 20),
        (0, 0),
    ]
    # Neither key travels inside the trace.
    sent = json.dumps([body for _, _, body in langsmith.requests])
    assert "test-claude-key" not in sent and "test-langsmith-key" not in sent


def test_every_run_carries_the_thread_and_the_tags_known_at_the_start(langsmith: Any) -> None:
    """LangSmith groups and charts by what is on each run, not by what is on its root."""
    result = agent_with([use(SEARCH_EU), say(EU_ANSWER)]).ask("Refund window?", thread_id="c-1")

    runs = langsmith.runs()
    assert len(runs) >= 8
    fingerprint = settings_fingerprint(load_config())
    for run in runs:
        assert metadata(run)["thread_id"] == "c-1", run["name"]
        assert metadata(run)["question_id"] == result.trace_id, run["name"]
        assert {"prompt:agent-v1", f"settings:{fingerprint}", "model:scripted"} <= set(run["tags"])
    # The route is only known when the question is finished, so only the root run has it.
    assert [run["name"] for run in runs if "route:retrieval" in run["tags"]] == ["support-agent"]


def test_each_routing_decision_is_a_run_whose_output_is_the_choice(langsmith: Any) -> None:
    agent_with([use(SEARCH_EU), say(EU_ANSWER)]).ask("Refund window?")

    def choices(name: str) -> list[Any]:
        return [run["outputs"]["output"] for run in langsmith.named(name)]

    assert choices("after_reason") == ["retrieve", "finish"]
    assert choices("after_retrieve") == ["reason"]
    assert choices("after_finish") == ["end"]


def test_the_text_free_client_covers_runs_however_they_are_recorded(langsmith: Any) -> None:
    """A run can be written in one piece, error and events included, not only updated later."""
    client = TextFreeClient(api_key="test-langsmith-key", api_url=langsmith.url)
    events = [{"name": "new_token", "time": "2026-11-12T08:00:00Z", "kwargs": {"token": "secret"}}]

    run_tree = RunTree(
        name="whole",
        run_type="tool",
        inputs={},
        ls_client=client,
        project_name="p",
        error="secret went wrong",
        events=events,
    )
    run_tree.post()  # goes through the client's create_run
    client.flush()

    (run,) = langsmith.named("whole")
    assert run["error"] == "error (text not sent)"
    assert run["events"] == [{"name": "new_token", "time": "2026-11-12T08:00:00Z"}]
    assert "secret" not in json.dumps([body for _, _, body in langsmith.requests])
