"""Approval for tools that change data: nothing is written without an explicit yes.

The model is scripted; the ticket store and the MCP servers are real. Most
tests compare the store file byte for byte before and after.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from typer.testing import CliRunner

from rag_assistant.agent.graph import AgentLimits, parse_decisions
from rag_assistant.agent.models import ScriptedAgentModel, Step, say, use
from rag_assistant.agent.prompts import load_agent_prompt
from rag_assistant.agent.runner import Agent, AgentResult, ApprovalRequest, Decisions, Paused
from rag_assistant.agent.tools import build_toolbox
from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.tickets import TicketStore

runner = CliRunner()

RAISE_1007 = ("update_ticket", {"ticket_id": "TCK-1007", "priority": "urgent"})
RAISE_1002 = ("update_ticket", {"ticket_id": "TCK-1002", "priority": "urgent"})
NEW_TICKET = (
    "create_ticket",
    {"subject": "Export is blank", "description": "d", "requester_email": "a@b.example"},
)
SEARCH_EU = ("search_knowledge_base", {"query": "refund days", "region": "eu"})


@pytest.fixture
def desk(support_desk: Path) -> Path:
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    store(support_desk).count()  # create the working store, so it can be compared
    return support_desk


def store(project: Path) -> TicketStore:
    return TicketStore(
        project / "data" / "tickets" / "tickets.json",
        seed_path=project / "data" / "fixtures" / "tickets.seed.json",
    )


def on_disk(project: Path) -> bytes:
    return (project / "data" / "tickets" / "tickets.json").read_bytes()


def make(
    steps: list[Step], *, checkpointer: Any = None, **limits: Any
) -> tuple[Agent, ScriptedAgentModel]:
    config = load_config()
    model = ScriptedAgentModel(steps)
    prompt = load_agent_prompt(config.resolve(config.settings.paths.prompts), "v1")
    agent = Agent(
        model,
        build_toolbox(config),
        system_prompt=prompt.system,
        limits=AgentLimits(**limits),
        checkpointer=checkpointer,
    )
    return agent, model


def approve_all(requests: Any) -> Decisions:
    return {request["id"]: {"action": "approve"} for request in requests}


def paused(outcome: AgentResult | Paused) -> Paused:
    assert isinstance(outcome, Paused), "the run should have stopped for approval"
    return outcome


def finished(outcome: AgentResult | Paused) -> AgentResult:
    assert isinstance(outcome, AgentResult), "the run should have finished"
    return outcome


def observations(model: ScriptedAgentModel, call: int) -> list[ToolMessage]:
    return [m for m in model.calls[call][1] if isinstance(m, ToolMessage)]


# --------------------------------------------------------------------------- #
# The pause
# --------------------------------------------------------------------------- #


def test_a_write_pauses_the_run_and_the_store_is_unchanged_until_approval(desk: Path) -> None:
    before = on_disk(desk)
    agent, model = make([use(RAISE_1007), say("TCK-1007 is now urgent.")])

    waiting = paused(agent.start("Make TCK-1007 urgent"))

    # Paused: nothing written, the model not asked again, the state saved at `approval`.
    assert on_disk(desk) == before
    assert len(model.calls) == 1
    assert agent.is_paused(waiting.thread_id)
    saved = agent.graph.get_state(agent._config(waiting.thread_id))
    assert saved.next == ("approval",)
    assert saved.values["tool_log"] == [] and saved.values["decisions"] == {}
    assert waiting.requests == (
        ApprovalRequest(
            id="call_1",
            name="update_ticket",
            server="ticketing",
            overwrites=True,
            arguments={"ticket_id": "TCK-1007", "priority": "urgent"},
        ),
    )

    result = finished(agent.resume(waiting, {"call_1": {"action": "approve"}}))

    assert store(desk).get("TCK-1007").priority == "urgent"
    assert on_disk(desk) != before
    assert not agent.is_paused(waiting.thread_id)
    assert result.outcome == "answered" and result.text == "TCK-1007 is now urgent."
    assert result.path == ("reason", "approval", "tools", "reason", "finish")
    (record,) = result.tool_calls
    assert (record["result"], record["approval"], record["access"]) == ("ok", "approved", "write")


def test_a_rejected_write_leaves_the_store_unchanged(desk: Path) -> None:
    before = on_disk(desk)
    agent, model = make([use(RAISE_1007), say("Understood, I left it as it is.")])

    waiting = paused(agent.start("Make TCK-1007 urgent"))
    result = finished(
        agent.resume(waiting, {"call_1": {"action": "reject", "reason": "it is not urgent"}})
    )

    assert on_disk(desk) == before
    (record,) = result.tool_calls
    assert (record["result"], record["approval"]) == ("rejected", "rejected")
    (observation,) = observations(model, 1)
    assert observation.status == "success"  # a rejection is not a tool failure
    assert str(observation.content) == (
        "Not done. The user was asked to approve update_ticket and declined: it is not urgent. "
        "Nothing was changed. Do not try this again unless the user asks for it."
    )
    assert result.retries == 0
    assert result.outcome == "answered" and result.text == "Understood, I left it as it is."


def test_an_edited_write_runs_with_the_persons_arguments(desk: Path) -> None:
    agent, model = make([use(RAISE_1007), say("TCK-1007 is now high priority.")])

    waiting = paused(agent.start("Make TCK-1007 urgent"))
    edited = {"ticket_id": "TCK-1007", "priority": "high", "comment": "Raised, but not urgent."}
    result = finished(agent.resume(waiting, {"call_1": {"action": "edit", "arguments": edited}}))

    ticket = store(desk).get("TCK-1007")
    assert ticket.priority == "high"  # not the "urgent" the model asked for
    assert [comment.body for comment in ticket.comments] == ["Raised, but not urgent."]
    (record,) = result.tool_calls
    assert (record["result"], record["approval"], record["arguments"]) == ("ok", "edited", edited)
    (observation,) = observations(model, 1)
    first_line, rest = str(observation.content).split("\n", 1)
    assert first_line == (
        "The user changed the arguments before approving. It was run with: " + json.dumps(edited)
    )
    assert json.loads(rest)["ticket"]["priority"] == "high"


def test_an_edit_that_changes_nothing_is_a_plain_approval(desk: Path) -> None:
    agent, _ = make([use(RAISE_1007), say("Done.")])

    waiting = paused(agent.start("Make TCK-1007 urgent"))
    same = dict(waiting.requests[0]["arguments"])
    result = finished(agent.resume(waiting, {"call_1": {"action": "edit", "arguments": same}}))

    assert result.tool_calls[0]["approval"] == "approved"
    assert store(desk).get("TCK-1007").priority == "urgent"


def test_creating_a_ticket_is_marked_as_adding_not_overwriting(desk: Path) -> None:
    agent, _ = make([use(NEW_TICKET), say("Ticket TCK-1021 is open.")])

    waiting = paused(agent.start("Open a ticket"))
    (request,) = waiting.requests
    assert (request["name"], request["overwrites"]) == ("create_ticket", False)
    assert store(desk).count() == 20

    finished(agent.resume(waiting, approve_all(waiting.requests)))

    assert store(desk).count() == 21
    assert store(desk).get("TCK-1021").subject == "Export is blank"


def test_tools_that_only_read_never_pause(desk: Path) -> None:
    agent, _ = make(
        [use(SEARCH_EU, ("get_ticket", {"ticket_id": "TCK-1002"})), say("TCK-1002 is open.")]
    )

    result = finished(agent.start("Is TCK-1002 open?"))

    assert "approval" not in result.path
    assert [call["approval"] for call in result.tool_calls] == ["", ""]


# --------------------------------------------------------------------------- #
# Only an explicit yes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"call_1": {}},
        {"call_1": {"action": "maybe"}},
        {"call_1": {"action": "APPROVE"}},
        {"call_1": {"action": "edit"}},  # an edit with no arguments
        {"call_1": {"action": "edit", "arguments": "priority=high"}},
        {"call_2": {"action": "approve"}},  # a decision for some other call
        {"call_1": "approve"},
    ],
)
def test_anything_short_of_a_clear_approval_is_a_rejection(
    desk: Path, answer: dict[str, Any]
) -> None:
    before = on_disk(desk)
    agent, _ = make([use(RAISE_1007), say("Not changed.")])

    waiting = paused(agent.start("Make TCK-1007 urgent"))
    result = finished(agent.resume(waiting, answer))

    assert on_disk(desk) == before
    assert result.tool_calls[0]["approval"] == "rejected"


@pytest.mark.parametrize("resumed_with", [None, "yes", True, ["approve"], {"decisions": "all"}])
def test_resuming_with_something_that_is_not_a_set_of_decisions_rejects(
    resumed_with: Any,
) -> None:
    call = {"id": "call_1", "name": "update_ticket", "args": {"ticket_id": "TCK-1007"}}

    decisions = parse_decisions(resumed_with, [call])

    assert decisions["call_1"]["action"] == "reject"
    assert decisions["call_1"]["arguments"] == {"ticket_id": "TCK-1007"}


def test_each_write_in_a_turn_gets_its_own_decision(desk: Path) -> None:
    agent, model = make([use(RAISE_1007, RAISE_1002), say("One changed, one not.")])

    waiting = paused(agent.start("Make both urgent"))
    assert [request["id"] for request in waiting.requests] == ["call_1", "call_2"]
    assert [request["arguments"]["ticket_id"] for request in waiting.requests] == [
        "TCK-1007",
        "TCK-1002",
    ]
    result = finished(
        agent.resume(waiting, {"call_1": {"action": "approve"}, "call_2": {"action": "reject"}})
    )

    assert store(desk).get("TCK-1007").priority == "urgent"
    assert store(desk).get("TCK-1002").priority == "high"  # as seeded
    assert [call["approval"] for call in result.tool_calls] == ["approved", "rejected"]
    assert len(observations(model, 1)) == 2


def test_an_approval_covers_one_call_and_not_the_next(desk: Path) -> None:
    """Approving the first write does not approve a second one the model asks for later."""
    agent, _ = make([use(RAISE_1007), use(RAISE_1002), say("Both are urgent now.")])

    first = paused(agent.start("Make TCK-1007 urgent, then TCK-1002"))
    second = paused(agent.resume(first, approve_all(first.requests)))

    assert store(desk).get("TCK-1007").priority == "urgent"
    assert store(desk).get("TCK-1002").priority == "high"  # still waiting
    assert [request["id"] for request in second.requests] == ["call_2"]

    result = finished(agent.resume(second, approve_all(second.requests)))

    assert store(desk).get("TCK-1002").priority == "urgent"
    assert result.path == (
        "reason",
        "approval",
        "tools",
        "reason",
        "approval",
        "tools",
        "reason",
        "finish",
    )


def test_approval_comes_before_anything_else_in_the_turn_runs(desk: Path) -> None:
    """A turn that asks for a search and a write: while it waits, not even the search has run."""
    answer = "Customers in the European Union can ask for a refund within 14 days of payment [1]."
    agent, _ = make([use(SEARCH_EU, RAISE_1002), say(answer)])

    waiting = paused(agent.start("Refund window? Also make TCK-1002 urgent"))
    saved = agent.graph.get_state(agent._config(waiting.thread_id)).values
    assert saved["tool_log"] == [] and saved["sources"] == []
    assert [request["name"] for request in waiting.requests] == ["update_ticket"]

    result = finished(agent.resume(waiting, approve_all(waiting.requests)))

    assert result.path == ("reason", "approval", "retrieve", "tools", "reason", "finish")
    assert result.route == "retrieval+tool"
    assert [(call["name"], call["approval"]) for call in result.tool_calls] == [
        ("search_knowledge_base", ""),
        ("update_ticket", "approved"),
    ]


def test_a_write_that_reaches_the_tools_without_a_decision_is_not_run(desk: Path) -> None:
    """Defence in depth. The saved state is edited so the run moves past the approval
    node with no decision recorded; the tools node still refuses the write."""
    before = on_disk(desk)
    agent, model = make([use(RAISE_1007), say("It was not changed.")])
    waiting = paused(agent.start("Make TCK-1007 urgent", thread_id="t"))
    config = agent._config("t")

    agent.graph.update_state(config, {"path": ["approval"]}, as_node="approval")
    final = agent.graph.invoke(None, config)

    assert on_disk(desk) == before
    (record,) = final["tool_log"]
    assert (record["result"], record["approval"]) == ("rejected", "rejected")
    assert "nobody gave one" in str(observations(model, 1)[0].content)
    assert waiting.requests[0]["id"] not in final["decisions"]


# --------------------------------------------------------------------------- #
# After the decision
# --------------------------------------------------------------------------- #


def test_an_approved_write_the_store_refuses_is_a_tool_error(desk: Path) -> None:
    """TCK-1008 is closed. Approval lets the call run; the store still says no."""
    before = on_disk(desk)
    agent, model = make(
        [
            use(("update_ticket", {"ticket_id": "TCK-1008", "priority": "high"})),
            say("TCK-1008 is closed and cannot be changed."),
        ]
    )

    result = agent.ask("Raise TCK-1008", approver=approve_all)

    assert on_disk(desk) == before
    (record,) = result.tool_calls
    assert (record["result"], record["approval"]) == ("error", "approved")
    assert "is closed and cannot be changed" in str(observations(model, 1)[0].content)
    assert result.retries == 1


def test_edited_arguments_are_checked_by_the_tool_like_any_others(desk: Path) -> None:
    before = on_disk(desk)
    agent, _ = make([use(RAISE_1007), say("That priority is not allowed.")])

    waiting = paused(agent.start("Make TCK-1007 urgent"))
    bad = {"ticket_id": "TCK-1007", "priority": "sky-high"}
    result = finished(agent.resume(waiting, {"call_1": {"action": "edit", "arguments": bad}}))

    assert on_disk(desk) == before
    assert (result.tool_calls[0]["result"], result.tool_calls[0]["approval"]) == ("error", "edited")
    assert result.retries == 1


def test_asking_again_while_an_approval_is_pending_is_refused(desk: Path) -> None:
    agent, _ = make([use(RAISE_1007), say("Done.")])
    waiting = paused(agent.start("Make TCK-1007 urgent", thread_id="t"))

    with pytest.raises(RuntimeError, match="waiting for an approval"):
        agent.start("Something else", thread_id="t")

    finished(agent.resume(waiting, {}))  # still resumable afterwards


def test_ask_puts_each_pause_to_the_approver(desk: Path) -> None:
    seen: list[list[str]] = []

    def approver(requests: Any) -> Decisions:
        seen.append([request["name"] for request in requests])
        return approve_all(requests)

    agent, _ = make([use(RAISE_1007), use(NEW_TICKET), say("Both done.")])

    result = agent.ask("Raise TCK-1007 and open a ticket", approver=approver)

    assert seen == [["update_ticket"], ["create_ticket"]]
    assert result.outcome == "answered"
    assert store(desk).count() == 21


# --------------------------------------------------------------------------- #
# The saved state
# --------------------------------------------------------------------------- #


def test_a_paused_run_lives_in_the_checkpointer_not_in_the_agent_object(desk: Path) -> None:
    """Pause with one agent object, resume with another that shares only the checkpointer."""
    before = on_disk(desk)
    saver = InMemorySaver()
    first, _ = make([use(RAISE_1007)], checkpointer=saver)
    waiting = paused(first.start("Make TCK-1007 urgent"))
    del first

    second, model = make([say("TCK-1007 is now urgent.")], checkpointer=saver)
    assert second.is_paused(waiting.thread_id)
    assert on_disk(desk) == before
    result = finished(second.resume(waiting, {"call_1": {"action": "approve"}}))

    assert store(desk).get("TCK-1007").priority == "urgent"
    assert result.text == "TCK-1007 is now urgent."
    # The second agent's model saw the whole saved conversation, tool result included.
    kinds = [type(message).__name__ for message in model.calls[0][1]]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage"]


def test_two_conversations_do_not_share_a_pause(desk: Path) -> None:
    agent, _ = make([use(RAISE_1007), say("Hello."), say("Done.")])

    waiting = paused(agent.start("Make TCK-1007 urgent", thread_id="a"))
    other = finished(agent.start("Hi", thread_id="b"))

    assert other.text == "Hello." and other.thread_id == "b"
    assert agent.is_paused("a") and not agent.is_paused("b")
    finished(agent.resume(waiting, {}))


# --------------------------------------------------------------------------- #
# A conversation of several questions
# --------------------------------------------------------------------------- #


def test_a_conversation_keeps_its_history_and_counts_each_question_afresh(desk: Path) -> None:
    eu_answer = (
        "Customers in the European Union can ask for a refund within 14 days of payment [1]."
    )
    agent, model = make(
        [
            use(SEARCH_EU),
            say(eu_answer),
            use(("get_ticket", {"ticket_id": "TCK-9999"})),
            say("There is no ticket TCK-9999."),
            say("As I said, 14 days in the European Union [1]."),
        ]
    )

    first = agent.ask("Refund window in the EU?", thread_id="chat")
    second = agent.ask("And the status of TCK-9999?", thread_id="chat")
    third = agent.ask("Remind me of the window?", thread_id="chat")

    # Each result describes its own question only.
    assert first.path == ("reason", "retrieve", "reason", "finish")
    assert second.path == ("reason", "tools", "reason", "finish")
    assert third.path == ("reason", "finish")
    assert [(r.steps, r.retries) for r in (first, second, third)] == [(2, 0), (2, 1), (1, 0)]
    assert [len(r.tool_calls) for r in (first, second, third)] == [1, 1, 0]
    assert (first.route, second.route, third.route) == ("retrieval", "tool", "direct")
    # The model sees the earlier turns, and a passage keeps its number across questions.
    asked = [m.content for m in model.calls[4][1] if isinstance(m, HumanMessage)]
    assert asked == [
        "Refund window in the EU?",
        "And the status of TCK-9999?",
        "Remind me of the window?",
    ]
    assert [c["doc_id"] for c in third.citations] == ["refund-eu"]
    assert all(isinstance(m, HumanMessage | AIMessage | ToolMessage) for m in model.calls[4][1])


def test_a_question_after_a_fallback_starts_clean(desk: Path) -> None:
    agent, _ = make(
        [use(("get_ticket", {"ticket_id": "TCK-9999"})), say("Hello again.")], max_retries=0
    )

    stopped = agent.ask("Status of TCK-9999?", thread_id="chat")
    after = agent.ask("Hi", thread_id="chat")

    assert stopped.outcome == "fallback" and stopped.fallback_reason == "retries_exhausted"
    assert after.outcome == "answered" and after.text == "Hello again."
    assert (after.steps, after.retries, after.fallback_reason) == (1, 0, "")


def test_a_direct_reply_after_an_earlier_retrieval_needs_no_citation(desk: Path) -> None:
    """The must-cite rule is about the current question, not the whole conversation."""
    eu_answer = (
        "Customers in the European Union can ask for a refund within 14 days of payment [1]."
    )
    agent, _ = make([use(SEARCH_EU), say(eu_answer), say("You are welcome.")])

    agent.ask("Refund window in the EU?", thread_id="chat")
    thanks = agent.ask("Thanks!", thread_id="chat")

    assert thanks.outcome == "answered" and thanks.text == "You are welcome."
    assert (thanks.route, thanks.retries) == ("direct", 0)
