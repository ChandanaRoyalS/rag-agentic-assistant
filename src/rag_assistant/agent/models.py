"""The models that can drive the agent: Claude, a scripted one, and an offline rule set.

All three do the same job: given the system prompt, the conversation so far and
the tools on offer, return the next assistant message, which either asks for
tool calls or is the final reply.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage

from rag_assistant.agent.observations import NOT_DONE_PREFIX, read_confident, read_sources
from rag_assistant.agent.tools import AgentTool
from rag_assistant.config import AppConfig
from rag_assistant.embeddings.hashing import terms
from rag_assistant.ingestion.chunking import count_tokens
from rag_assistant.llm.base import LLMError, Message
from rag_assistant.llm.factory import answer_model
from rag_assistant.llm.offline import ExtractiveModel
from rag_assistant.rag.context import INSUFFICIENT

#: ``name`` of the user-role message the answer check sends back to the model.
CHECK_NOTE = "answer_check"
_REQUEST_TIMEOUT_SECONDS = 120.0


class AgentModel(Protocol):
    name: str

    def respond(
        self, system: str, messages: Sequence[AnyMessage], tools: Sequence[AgentTool]
    ) -> AIMessage:
        """The next assistant message. Raises :class:`LLMError` when the call fails."""


def message_text(message: AnyMessage) -> str:
    """The plain text of a message, without thinking or tool-call blocks."""
    return str(message.text).strip()


# --------------------------------------------------------------------------- #
# Claude
# --------------------------------------------------------------------------- #


class ClaudeAgentModel:
    """Claude through LangChain's ``ChatAnthropic``, with the tools bound per call.

    Checked 2026-11-12 against ``langchain-anthropic`` 1.7.10: tools are sent in
    the Claude API's own format, no sampling parameter is sent unless set, and
    the thinking blocks of a turn are kept in the message and sent back with the
    tool results, as the API requires. ``chat`` retries rate limits, timeouts and
    server errors itself (``llm.max_retries``); what still fails surfaces here.
    """

    def __init__(self, chat: Any, *, model: str) -> None:
        self.name = model
        self._chat = chat

    def respond(
        self, system: str, messages: Sequence[AnyMessage], tools: Sequence[AgentTool]
    ) -> AIMessage:
        import anthropic  # imported here so the offline path never needs the package

        chat = self._chat.bind_tools([tool.for_model() for tool in tools]) if tools else self._chat
        try:
            reply = chat.invoke([SystemMessage(content=system), *messages])
        except anthropic.APIStatusError as exc:
            status = int(getattr(exc, "status_code", 0) or 0)
            if status in (401, 403):
                raise LLMError(
                    "The Claude API rejected the key. Check ANTHROPIC_API_KEY in .env."
                ) from exc
            if status == 429 or status == 408 or status >= 500:
                raise LLMError(
                    f"The Claude API is still failing after retries ({status}).", retryable=True
                ) from exc
            raise LLMError(
                f"The Claude API refused the request ({status}): {_reason(exc)}"
            ) from exc
        except anthropic.APIConnectionError as exc:  # includes timeouts
            raise LLMError("The Claude API could not be reached.", retryable=True) from exc
        if not isinstance(reply, AIMessage):
            raise LLMError("The model returned something other than an assistant message.")
        return reply


def _reason(exc: Any) -> str:
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if isinstance(error, dict) and error.get("message"):
        return str(error["message"])
    return str(getattr(exc, "message", exc))


# --------------------------------------------------------------------------- #
# Scripted: for tests and reproducible demos
# --------------------------------------------------------------------------- #

Step = AIMessage | Exception | Callable[[Sequence[AnyMessage]], AIMessage]


def say(text: str, *, stop_reason: str = "end_turn") -> AIMessage:
    """A final reply."""
    return AIMessage(content=text, response_metadata={"stop_reason": stop_reason})


def use(*calls: tuple[str, dict[str, Any]], text: str = "") -> AIMessage:
    """A turn that asks for tool calls: ``use(("get_ticket", {"ticket_id": "TCK-1001"}))``."""
    return AIMessage(
        content=text,
        tool_calls=[
            {"name": name, "args": dict(arguments), "id": "", "type": "tool_call"}
            for name, arguments in calls
        ],
    )


class ScriptedAgentModel:
    """Replays a fixed list of turns, so a run takes exactly the route a test names.

    Each step is a message to return, an exception to raise, or a function of the
    conversation so far. Running out of steps is an error: a test that makes more
    model calls than it scripted should fail.
    """

    def __init__(self, steps: Sequence[Step]) -> None:
        self.name = "scripted"
        self._steps = list(steps)
        self.calls: list[tuple[str, list[AnyMessage], list[AgentTool]]] = []

    def respond(
        self, system: str, messages: Sequence[AnyMessage], tools: Sequence[AgentTool]
    ) -> AIMessage:
        self.calls.append((system, list(messages), list(tools)))
        if len(self.calls) > len(self._steps):
            raise RuntimeError(f"The script has {len(self._steps)} steps; one more was asked for.")
        step = self._steps[len(self.calls) - 1]
        if isinstance(step, Exception):
            raise step
        reply = step(messages) if callable(step) else step
        made = sum(len(m.tool_calls) for m in messages if isinstance(m, AIMessage))
        calls = [
            {**call, "id": call["id"] or f"call_{made + index}"}
            for index, call in enumerate(reply.tool_calls, 1)
        ]
        return AIMessage(
            content=reply.content,
            tool_calls=calls,
            response_metadata=dict(reply.response_metadata),
            usage_metadata=reply.usage_metadata,
        )


# --------------------------------------------------------------------------- #
# Offline rules: a stand-in with no network and no key
# --------------------------------------------------------------------------- #

_TICKET_ID = re.compile(r"\bTCK-\d{4,9}\b", re.IGNORECASE)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_GREETING = re.compile(
    r"^\W*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b"
    r"|\b(what can you do|who are you|what are you)\b",
    re.IGNORECASE,
)
_CREATE = re.compile(r"\b(open|create|raise|file|log)\b[^.?!]*\bticket\b", re.IGNORECASE)
_CHANGE = re.compile(
    r"\b(close|resolve|reopen|update|change|set|assign|escalate|mark|comment)\b", re.IGNORECASE
)
_TICKETS = re.compile(r"\btickets?\b", re.IGNORECASE)
_STATUS_WORDS = {
    "open": "open",
    "reopen": "open",
    "pending": "pending",
    "resolved": "resolved",
    "resolve": "resolved",
    "closed": "closed",
    "close": "closed",
}
_PRIORITY_WORDS = ("urgent", "high", "normal", "low")
_REGIONS = (
    (re.compile(r"\b(EU|European Union|Europe)\b", re.IGNORECASE), "eu"),
    (re.compile(r"\b(UK|United Kingdom|Britain)\b", re.IGNORECASE), "uk"),
    (re.compile(r"\b(US|USA|United States|America)\b"), "us"),
    (re.compile(r"\b(APAC|Asia[- ]Pacific)\b", re.IGNORECASE), "apac"),
)
_SEARCH_NOISE = frozenset(
    {"ticket", "show", "list", "find", "search", "any", "all", "there", "about", "with", "have"}
    | set(_STATUS_WORDS)
    | set(_PRIORITY_WORDS)
)
ABILITIES = (
    "I can answer questions from the support knowledge base, with the sources I used, "
    "look up support tickets, and open or update a ticket once you approve it."
)


class RuleBasedAgentModel:
    """Offline stand-in for the agent's model. Same conversation, same reply, on any machine.

    It does not understand language. It picks a tool from words in the question
    (a ticket ID, the word "ticket", a greeting; otherwise it searches the
    knowledge base), and writes its reply from the tool result: a quoted
    sentence with its source number for passages, the main fields for a
    ticket. That is enough to run and demonstrate every route with no key. It
    says nothing about how well a real model chooses tools or answers.
    """

    def __init__(self) -> None:
        self.name = "rules-v1"
        self._extractive = ExtractiveModel()

    def respond(
        self, system: str, messages: Sequence[AnyMessage], tools: Sequence[AgentTool]
    ) -> AIMessage:
        asked = [
            index
            for index, message in enumerate(messages)
            if isinstance(message, HumanMessage) and message.name != CHECK_NOTE
        ]
        question = message_text(messages[asked[-1]]) if asked else ""
        since = list(messages[asked[-1] + 1 :]) if asked else []
        available = {tool.name for tool in tools}

        if since and isinstance(since[-1], HumanMessage):
            reply = say(INSUFFICIENT)  # the answer check sent the reply back; no second idea
        elif since and isinstance(since[-1], ToolMessage):
            reply = say(self._from_result(question, since[-1]))
        else:
            reply = self._first_move(question, available)

        made = sum(len(m.tool_calls) for m in messages if isinstance(m, AIMessage))
        calls = [
            {**call, "id": f"call_{made + index}"} for index, call in enumerate(reply.tool_calls, 1)
        ]
        prompt = system + "".join(message_text(m) for m in messages)
        said = message_text(reply) + "".join(json.dumps(call["args"]) for call in calls)
        return AIMessage(
            content=reply.content,
            tool_calls=calls,
            usage_metadata={
                "input_tokens": count_tokens(prompt),
                "output_tokens": count_tokens(said),
                "total_tokens": count_tokens(prompt) + count_tokens(said),
            },
        )

    # -- choosing a tool ------------------------------------------------------ #

    def _first_move(self, question: str, available: set[str]) -> AIMessage:
        ticket = _TICKET_ID.search(question)
        if ticket and _CHANGE.search(question) and "update_ticket" in available:
            changes = _changes(question)
            if not changes:
                return say(
                    f"What should change on {ticket.group().upper()}: "
                    "its status, its priority, or a comment?"
                )
            return use(("update_ticket", {"ticket_id": ticket.group().upper(), **changes}))
        if ticket and "get_ticket" in available:
            return use(("get_ticket", {"ticket_id": ticket.group().upper()}))
        if _CREATE.search(question) and "create_ticket" in available:
            email = _EMAIL.search(question)
            if not email:
                return say("I can open a ticket. Which email address should it be under?")
            subject = _subject(question)
            return use(
                (
                    "create_ticket",
                    {
                        "subject": subject,
                        "description": question.strip(),
                        "requester_email": email.group(),
                    },
                )
            )
        if _TICKETS.search(question) and "search_tickets" in available:
            return use(("search_tickets", _ticket_filters(question)))
        if _GREETING.search(question) or not question:
            return say(f"Hello. {ABILITIES} What would you like to know?")
        if "search_knowledge_base" in available:
            arguments: dict[str, Any] = {"query": " ".join(question.split())[:500]}
            region = next((code for pattern, code in _REGIONS if pattern.search(question)), None)
            if region:
                arguments["region"] = region
            return use(("search_knowledge_base", arguments))
        return say(INSUFFICIENT)

    # -- writing from a result ------------------------------------------------ #

    def _from_result(self, question: str, result: ToolMessage) -> str:
        text = str(result.content)
        if result.status == "error":
            return f"That did not work: {text.splitlines()[0] if text else 'the tool failed'}"
        if text.startswith(NOT_DONE_PREFIX):
            return "Understood. That was not approved, so nothing was changed."
        if text.startswith("The user changed the arguments"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        if result.name in ("search_knowledge_base", "get_document"):
            if read_confident(text) is False:
                return INSUFFICIENT
            sources = read_sources(text)
            if not sources:
                return INSUFFICIENT
            # The extractive model numbers sources 1..n in the order given; map back.
            numbers = list(sources)
            request = (
                "<sources>\n"
                + "\n".join(
                    f'<source id="{position}">\n{_escape(sources[number])}\n</source>'
                    for position, number in enumerate(numbers, 1)
                )
                + f"\n</sources>\n<question>\n{_escape(question)}\n</question>"
            )
            answer = self._extractive.complete("", [Message("user", request)]).text
            return re.sub(
                r"\[(\d+)\]", lambda found: f"[{numbers[int(found.group(1)) - 1]}]", answer
            )
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return text.splitlines()[0] if text else INSUFFICIENT
        if not isinstance(data, dict):
            return INSUFFICIENT
        if result.name == "get_ticket":
            return _describe_ticket(data)
        if result.name == "search_tickets":
            found = data.get("tickets", [])
            if not found:
                return "No tickets match that."
            listed = "; ".join(
                f"{item['id']} ({item['status']}, {item['priority']}): {item['subject']}"
                for item in found[:5]
            )
            total = data.get("total_matches", len(found))
            return f"{total} ticket{'s' if total != 1 else ''} match. {listed}."
        if result.name == "create_ticket" and isinstance(data.get("ticket"), dict):
            return f"Ticket {data['ticket']['id']} is open: {data['ticket']['subject']}."
        if result.name == "update_ticket" and isinstance(data.get("ticket"), dict):
            changed = ", ".join(data.get("changed", [])) or "nothing"
            return f"{data['ticket']['id']} updated ({changed}). {_describe_ticket(data['ticket'])}"
        return INSUFFICIENT


def _subject(question: str) -> str:
    """A one-line subject: what follows "open a ticket:", up to the first full stop."""
    body = question.split(":", 1)[1] if ":" in question[:80] else question
    first = re.split(r"(?<=[.!?])\s+", " ".join(_EMAIL.sub("", body).split()))[0]
    subject = first.strip(" .!?")
    return (subject if len(subject) >= 3 else " ".join(question.split()))[:120]


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _describe_ticket(ticket: dict[str, Any]) -> str:
    assignee = ticket.get("assignee") or "nobody"
    comments = ticket.get("comments")
    count = len(comments) if isinstance(comments, list) else int(comments or 0)
    return (
        f"{ticket.get('id')} is {ticket.get('status')}, priority {ticket.get('priority')}, "
        f"assigned to {assignee}, with {count} comment{'s' if count != 1 else ''}. "
        f"Subject: {ticket.get('subject')}."
    )


def _changes(question: str) -> dict[str, Any]:
    words = re.findall(r"[a-z]+", question.lower())
    changes: dict[str, Any] = {}
    for word in words:
        if word in _STATUS_WORDS and "status" not in changes:
            changes["status"] = _STATUS_WORDS[word]
        if word in _PRIORITY_WORDS and "priority" not in changes:
            changes["priority"] = word
    return changes


def _ticket_filters(question: str) -> dict[str, Any]:
    words = re.findall(r"[a-z]+", question.lower())
    filters: dict[str, Any] = {}
    for word in words:
        if word in ("open", "pending", "resolved", "closed") and "status" not in filters:
            filters["status"] = word
        if word in _PRIORITY_WORDS and "priority" not in filters:
            filters["priority"] = word
    email = _EMAIL.search(question)
    if email:
        filters["requester_email"] = email.group()
        question = question.replace(email.group(), " ")
    query = [term for term in terms(question) if term not in _SEARCH_NOISE and len(term) > 2]
    if query:
        filters["query"] = " ".join(dict.fromkeys(query))[:300]
    return filters


# --------------------------------------------------------------------------- #


def agent_model_name(config: AppConfig) -> str:
    """The model that drives the agent: the answer model, or the offline rule set."""
    return "rules-v1" if config.settings.llm.provider == "mock" else answer_model(config)


def build_agent_model(config: AppConfig) -> AgentModel:
    settings = config.settings.llm
    if settings.provider == "mock":
        return RuleBasedAgentModel()

    key = config.secrets.anthropic_api_key
    if key is None:
        raise LLMError("ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example).")
    from langchain_anthropic import ChatAnthropic  # imported here: offline never needs it

    options: dict[str, Any] = {}
    if settings.effort is not None:
        options["output_config"] = {"effort": settings.effort}
    chat = ChatAnthropic(
        model_name=answer_model(config),
        max_tokens=settings.max_output_tokens,
        max_retries=settings.max_retries,
        api_key=key,
        timeout=_REQUEST_TIMEOUT_SECONDS,
        **options,
    )
    return ClaudeAgentModel(chat, model=answer_model(config))
