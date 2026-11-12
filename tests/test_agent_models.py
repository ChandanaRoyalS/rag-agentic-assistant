"""The models that drive the agent: the offline rule set, the script, and Claude.

Claude is exercised through the real ``langchain-anthropic`` and ``anthropic``
packages against a local stand-in for the Claude API, which rejects the same
malformed tool conversations the service does.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from typer.testing import CliRunner

from rag_assistant.agent.models import (
    CHECK_NOTE,
    ClaudeAgentModel,
    RuleBasedAgentModel,
    ScriptedAgentModel,
    agent_model_name,
    build_agent_model,
    message_text,
    say,
    use,
)
from rag_assistant.agent.runner import build_agent
from rag_assistant.agent.tools import AgentTool
from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.llm.base import LLMError

runner = CliRunner()

TOOL_NAMES = (
    "search_knowledge_base",
    "get_document",
    "get_ticket",
    "search_tickets",
    "create_ticket",
    "update_ticket",
)
TOOLS = [
    AgentTool(name, "ticketing", f"{name} tool", {"type": "object", "properties": {}}, "read")
    for name in TOOL_NAMES
]


def first_move(question: str, tools: Sequence[AgentTool] = TOOLS) -> AIMessage:
    return RuleBasedAgentModel().respond("system", [HumanMessage(content=question)], tools)


def after_result(question: str, tool: str, content: str, status: str = "success") -> str:
    conversation: list[AnyMessage] = [
        HumanMessage(content=question),
        AIMessage(
            content="", tool_calls=[{"name": tool, "args": {}, "id": "call_1", "type": "tool_call"}]
        ),
        ToolMessage(content=content, tool_call_id="call_1", name=tool, status=status),
    ]
    return message_text(RuleBasedAgentModel().respond("system", conversation, TOOLS))


# --------------------------------------------------------------------------- #
# The offline rule set
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("question", "tool", "arguments"),
    [
        (
            "How long do I have to ask for a refund?",
            "search_knowledge_base",
            {"query": "How long do I have to ask for a refund?"},
        ),
        (
            "What is the refund window in the EU?",
            "search_knowledge_base",
            {"query": "What is the refund window in the EU?", "region": "eu"},
        ),
        (
            "Refunds in the United States?",
            "search_knowledge_base",
            {"query": "Refunds in the United States?", "region": "us"},
        ),
        ("What is the status of tck-1004?", "get_ticket", {"ticket_id": "TCK-1004"}),
        (
            "Please close TCK-1002",
            "update_ticket",
            {"ticket_id": "TCK-1002", "status": "closed"},
        ),
        (
            "Set TCK-1007 to urgent",
            "update_ticket",
            {"ticket_id": "TCK-1007", "priority": "urgent"},
        ),
        (
            "Show me open tickets about refunds",
            "search_tickets",
            {"status": "open", "query": "refund"},
        ),
        (
            "Any urgent tickets from maya.okafor@northwind.example?",
            "search_tickets",
            {"priority": "urgent", "requester_email": "maya.okafor@northwind.example"},
        ),
    ],
)
def test_the_rules_pick_a_tool_from_words_in_the_question(
    question: str, tool: str, arguments: dict[str, Any]
) -> None:
    reply = first_move(question)

    assert [(call["name"], call["args"]) for call in reply.tool_calls] == [(tool, arguments)]
    assert reply.tool_calls[0]["id"] == "call_1"


def test_the_rules_open_a_ticket_only_with_an_address_to_put_it_under() -> None:
    without = first_move("Please open a ticket, export is broken")
    with_address = first_move("Please open a ticket: export is broken. I am sam@oakfield.example")

    assert without.tool_calls == []
    assert "Which email address" in message_text(without)
    (call,) = with_address.tool_calls
    assert call["name"] == "create_ticket"
    assert call["args"]["requester_email"] == "sam@oakfield.example"
    assert call["args"]["subject"] == "export is broken"
    assert call["args"]["description"].startswith("Please open a ticket")


@pytest.mark.parametrize("question", ["Hello!", "thanks", "What can you do?", "Good morning"])
def test_the_rules_reply_directly_to_a_greeting(question: str) -> None:
    reply = first_move(question)

    assert reply.tool_calls == []
    assert "knowledge base" in message_text(reply)


def test_the_rules_ask_what_to_change_when_the_question_does_not_say() -> None:
    reply = first_move("Update TCK-1004 please")

    assert reply.tool_calls == []
    assert message_text(reply).startswith("What should change on TCK-1004")


def test_the_rules_only_ask_for_tools_that_are_offered() -> None:
    reply = first_move("What is the status of TCK-1004?", [TOOLS[0]])

    assert [call["name"] for call in reply.tool_calls] == ["search_knowledge_base"]


SEARCH_RESULT = (
    '<search_result confident="{confident}" passages="2" best_score="0.5" threshold="0.2">\n'
    '<source id="3" title="Shipping times">\nStandard orders ship within two working days.\n'
    '</source>\n<source id="5" title="Refund policy" region="eu">\nWindow\n'
    "Customers in the European Union can ask for a refund within 14 days of payment.\n"
    "</source>\n</search_result>"
)


def test_the_rules_quote_a_passage_and_keep_its_run_wide_number() -> None:
    reply = after_result(
        "How many days do customers have to ask for a refund?",
        "search_knowledge_base",
        SEARCH_RESULT.format(confident="true"),
    )

    assert reply == (
        "Customers in the European Union can ask for a refund within 14 days of payment [5]."
    )


@pytest.mark.parametrize(
    "content",
    [
        SEARCH_RESULT.format(confident="false"),
        '<search_result confident="true" passages="0">\nNo passage matched.\n</search_result>',
    ],
)
def test_the_rules_decline_when_a_search_is_not_confident_or_empty(content: str) -> None:
    reply = after_result("How many days for a refund?", "search_knowledge_base", content)

    assert reply == "INSUFFICIENT_CONTEXT"


def test_the_rules_describe_a_ticket_from_its_fields() -> None:
    ticket = (
        '{"id": "TCK-1004", "status": "resolved", "priority": "normal", "assignee": null, '
        '"subject": "Codes rejected", "comments": [{"author": "a", "body": "b"}]}'
    )

    reply = after_result("Status of TCK-1004?", "get_ticket", ticket)

    assert reply == (
        "TCK-1004 is resolved, priority normal, assigned to nobody, with 1 comment. "
        "Subject: Codes rejected."
    )


def test_the_rules_list_tickets_a_search_found() -> None:
    found = (
        '{"count": 1, "total_matches": 3, "tickets": [{"id": "TCK-1002", "status": "open", '
        '"priority": "high", "subject": "Refund for renewal"}]}'
    )

    assert after_result("open tickets?", "search_tickets", found) == (
        "3 tickets match. TCK-1002 (open, high): Refund for renewal."
    )
    assert after_result("open tickets?", "search_tickets", '{"tickets": []}') == (
        "No tickets match that."
    )


def test_the_rules_pass_on_a_tool_error_and_a_rejected_write() -> None:
    error = after_result(
        "Status of TCK-9999?", "get_ticket", "There is no ticket TCK-9999.", status="error"
    )
    rejected = after_result(
        "Close TCK-1002", "update_ticket", "Not done. The user was asked and declined."
    )

    assert error == "That did not work: There is no ticket TCK-9999."
    assert rejected == "Understood. That was not approved, so nothing was changed."


def test_the_rules_have_no_second_idea_when_a_reply_is_sent_back() -> None:
    conversation: list[AnyMessage] = [
        HumanMessage(content="Refund window?"),
        AIMessage(content="You have 90 days [7]."),
        HumanMessage(content="[Automatic check] ...", name=CHECK_NOTE),
    ]

    reply = RuleBasedAgentModel().respond("system", conversation, TOOLS)

    assert message_text(reply) == "INSUFFICIENT_CONTEXT"


def test_the_rules_report_estimated_token_counts() -> None:
    reply = first_move("How long do I have to ask for a refund?")

    assert reply.usage_metadata is not None
    assert reply.usage_metadata["input_tokens"] > 0 and reply.usage_metadata["output_tokens"] > 0


# --------------------------------------------------------------------------- #
# Offline, end to end: every route with no key
# --------------------------------------------------------------------------- #


@pytest.fixture
def desk(support_desk: Path) -> Path:
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    return support_desk


@pytest.mark.parametrize(
    ("question", "outcome", "route", "expected"),
    [
        (
            "How many days do customers in the EU have to ask for a refund?",
            "answered",
            "retrieval",
            "within 14 days of payment [1].",
        ),
        ("What is the status of TCK-1004?", "answered", "tool", "TCK-1004 is resolved"),
        ("Hello!", "answered", "direct", "Hello."),
        ("What is the capital of France?", "fallback", "fallback", "I will not guess"),
        ("Please close TCK-1002", "answered", "tool", "nothing was changed"),  # nobody approves
    ],
)
def test_every_route_runs_offline_with_the_rule_set(
    desk: Path, question: str, outcome: str, route: str, expected: str
) -> None:
    agent = build_agent(load_config())

    result = agent.ask(question)

    assert agent.model_name == "rules-v1"
    assert (result.outcome, result.route) == (outcome, route)
    assert expected in result.text
    assert result.input_tokens > 0


def test_the_offline_answer_cites_the_passage_it_quotes(desk: Path) -> None:
    result = build_agent(load_config()).ask(
        "How many days do customers in the EU have to ask for a refund?"
    )

    assert [c["doc_id"] for c in result.citations] == ["refund-eu"]
    assert result.tool_calls[0]["arguments"]["region"] == "eu"


# --------------------------------------------------------------------------- #
# The script
# --------------------------------------------------------------------------- #


def test_a_script_numbers_its_tool_calls_and_fails_when_it_runs_out() -> None:
    model = ScriptedAgentModel([use(("get_ticket", {"ticket_id": "TCK-1001"})), say("Done.")])
    question: list[AnyMessage] = [HumanMessage(content="q")]

    first = model.respond("s", question, TOOLS)
    second = model.respond("s", [*question, first], TOOLS)

    assert first.tool_calls[0]["id"] == "call_1"
    assert message_text(second) == "Done."
    assert second.response_metadata["stop_reason"] == "end_turn"
    with pytest.raises(RuntimeError, match="2 steps"):
        model.respond("s", question, TOOLS)


# --------------------------------------------------------------------------- #
# Claude, through the real packages, against a local stand-in for the service
# --------------------------------------------------------------------------- #

TICKET_TOOL = AgentTool(
    "get_ticket",
    "ticketing",
    "Look up one ticket by ID.",
    {"type": "object", "properties": {"ticket_id": {"type": "string"}}, "required": ["ticket_id"]},
    "read",
)


@pytest.fixture
def claude(project: Path, monkeypatch: pytest.MonkeyPatch, claude_simulator: Any) -> Any:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("RAG_LLM__MAX_RETRIES", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_simulator.url)  # read by the SDK
    return claude_simulator


def tool_use(name: str, **arguments: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": arguments}


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def test_the_settings_select_the_model(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(build_agent_model(load_config()), RuleBasedAgentModel)
    assert agent_model_name(load_config()) == "rules-v1"

    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY is not set"):
        build_agent_model(load_config())

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    model = build_agent_model(load_config())
    assert isinstance(model, ClaudeAgentModel)
    assert model.name == agent_model_name(load_config()) == "claude-haiku-5-5"


def test_claude_is_sent_the_tools_and_no_sampling_parameters(claude: Any) -> None:
    claude.turns.append([text("Let me look."), tool_use("get_ticket", ticket_id="TCK-1001")])
    model = build_agent_model(load_config())

    reply = model.respond(
        "You are a support agent.", [HumanMessage(content="Status?")], [TICKET_TOOL]
    )

    (request,) = claude.calls("/v1/messages")
    assert sorted(request) == ["max_tokens", "messages", "model", "system", "tools"]
    assert request["model"] == "claude-haiku-5-5" and request["max_tokens"] == 2000
    assert request["system"] == "You are a support agent."
    assert request["tools"] == [
        {
            "name": "get_ticket",
            "description": "Look up one ticket by ID.",
            "input_schema": TICKET_TOOL.input_schema,
        }
    ]
    assert claude.headers[0]["authorization"] == "Bearer test-claude-key"
    assert [(call["name"], call["args"], call["id"]) for call in reply.tool_calls] == [
        ("get_ticket", {"ticket_id": "TCK-1001"}, "toolu_get_ticket")
    ]
    assert message_text(reply) == "Let me look."  # thinking is not part of the text
    assert reply.usage_metadata is not None and reply.usage_metadata["input_tokens"] == 100


def test_a_tool_result_goes_back_with_the_turn_that_asked_for_it(claude: Any) -> None:
    """The stand-in rejects, as the service does, a tool turn sent back without its
    thinking block or without a result for every call."""
    claude.turns += [
        [tool_use("get_ticket", ticket_id="TCK-1001")],
        [text("It is resolved.")],
    ]
    model = build_agent_model(load_config())
    question: list[AnyMessage] = [HumanMessage(content="Status of TCK-1001?")]

    asked = model.respond("s", question, [TICKET_TOOL])
    result = ToolMessage(
        content='{"status": "resolved"}', tool_call_id=asked.tool_calls[0]["id"], name="get_ticket"
    )
    reply = model.respond("s", [*question, asked, result], [TICKET_TOOL])

    assert message_text(reply) == "It is resolved." and reply.tool_calls == []
    turns = claude.calls("/v1/messages")[1]["messages"]
    assert [turn["role"] for turn in turns] == ["user", "assistant", "user"]
    assert [block["type"] for block in turns[1]["content"]] == ["thinking", "tool_use"]
    assert turns[2]["content"] == [
        {
            "type": "tool_result",
            "content": '{"status": "resolved"}',
            "tool_use_id": "toolu_get_ticket",
            "is_error": False,
        }
    ]


def test_a_failed_tool_result_is_marked_as_an_error_for_claude(claude: Any) -> None:
    claude.turns += [[tool_use("get_ticket", ticket_id="TCK-9999")], [text("No such ticket.")]]
    model = build_agent_model(load_config())
    question: list[AnyMessage] = [HumanMessage(content="Status of TCK-9999?")]

    asked = model.respond("s", question, [TICKET_TOOL])
    failure = ToolMessage(
        content="There is no ticket TCK-9999.",
        tool_call_id=asked.tool_calls[0]["id"],
        name="get_ticket",
        status="error",
    )
    model.respond("s", [*question, asked, failure], [TICKET_TOOL])

    sent = claude.calls("/v1/messages")[1]["messages"][2]["content"][0]
    assert sent["is_error"] is True


def test_effort_is_passed_through_when_set(claude: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_LLM__EFFORT", "low")
    claude.turns.append([text("Hello.")])

    build_agent_model(load_config()).respond("s", [HumanMessage(content="Hi")], [])

    (request,) = claude.calls("/v1/messages")
    assert request["output_config"] == {"effort": "low"}
    assert "tools" not in request


@pytest.mark.parametrize(
    ("status", "kind", "retryable", "message"),
    [
        (401, "authentication_error", False, "rejected the key"),
        (403, "permission_error", False, "rejected the key"),
        (400, "invalid_request_error", False, r"refused the request \(400\): simulated 400"),
        (429, "rate_limit_error", True, r"still failing after retries \(429\)"),
        (500, "api_error", True, r"still failing after retries \(500\)"),
        (529, "overloaded_error", True, r"still failing after retries \(529\)"),
    ],
)
def test_claude_failures_say_whether_another_attempt_could_help(
    claude: Any, status: int, kind: str, retryable: bool, message: str
) -> None:
    claude.failures.append((status, {}, kind))
    model = build_agent_model(load_config())

    with pytest.raises(LLMError, match=message) as caught:
        model.respond("s", [HumanMessage(content="Hi")], [TICKET_TOOL])

    assert caught.value.retryable is retryable
    assert "test-claude-key" not in str(caught.value)


def test_rate_limits_and_server_errors_are_retried_before_they_surface(
    claude: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__MAX_RETRIES", "2")
    claude.failures += [(500, {}, "api_error"), (429, {"retry-after": "0"}, "rate_limit_error")]
    claude.turns.append([text("Hello.")])

    reply = build_agent_model(load_config()).respond("s", [HumanMessage(content="Hi")], [])

    assert message_text(reply) == "Hello."
    assert len(claude.calls("/v1/messages")) == 3


def test_a_service_that_cannot_be_reached_is_a_retryable_failure(
    claude: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")  # nothing listens here

    with pytest.raises(LLMError, match="could not be reached") as caught:
        build_agent_model(load_config()).respond("s", [HumanMessage(content="Hi")], [])

    assert caught.value.retryable is True
