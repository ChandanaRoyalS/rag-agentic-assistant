"""A small ticket store in one JSON file, for the ticketing tools to work against.

It stands in for a real help-desk system. The first time it is used it copies
the committed seed tickets into a working file; every change after that goes
to the working file only, which git ignores.

Limits, on purpose: one file, read and rewritten whole on each change. A lock
keeps calls inside one process from interleaving; two processes writing at
the same moment are not coordinated.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from rag_assistant.embeddings.hashing import terms
from rag_assistant.tickets.models import (
    TAGS_MAX,
    TICKET_ID_PATTERN,
    TRANSITIONS,
    Ticket,
    TicketSummary,
    clean_text,
)

FORMAT_VERSION = 1
FIRST_NUMBER = 1001
SEARCH_LIMIT_MAX = 50

_TICKET_ID = re.compile(TICKET_ID_PATTERN)


class TicketError(Exception):
    """A request the store cannot carry out. The message is safe to show to a caller."""


class TicketNotFoundError(TicketError):
    pass


class TicketStoreError(RuntimeError):
    """The store's own file is missing or damaged. Not the caller's fault."""


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


#: Plain wording for values that fail a pattern, in place of the regular expression.
_PATTERN_HINTS = {
    "id": "must look like TCK-1001",
    "requester_email": "must be an email address",
    "tags": "use lower-case letters, digits and hyphens, at most 40 characters each",
    "product": "use lower-case letters, digits and hyphens, at most 40 characters",
    "client_request_id": "use 8 to 80 letters, digits, dots, underscores, colons or hyphens",
}


def _describe(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        field = str(error["loc"][0]) if error["loc"] else "ticket"
        message = error["msg"]
        if error["type"] == "string_pattern_mismatch" and field in _PATTERN_HINTS:
            message = _PATTERN_HINTS[field]
        parts.append(f"{field}: {message}")
    return "; ".join(parts)


@dataclass(frozen=True)
class Created:
    ticket: Ticket
    created: bool  # False when the same client_request_id had already made this ticket


@dataclass(frozen=True)
class Updated:
    ticket: Ticket
    changed: tuple[str, ...]  # the fields that changed, in a fixed order


class TicketStore:
    def __init__(
        self,
        path: Path,
        *,
        seed_path: Path | None = None,
        clock: Callable[[], str] = utc_now,
    ) -> None:
        self._path = path
        self._seed_path = seed_path
        self._clock = clock
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    # ------------------------------------------------------------------ #
    # Reading and writing the file
    # ------------------------------------------------------------------ #

    def _parse(self, path: Path) -> list[Ticket]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TicketStoreError(f"Cannot read the ticket file {path}: {exc}") from exc
        if not isinstance(raw, dict) or raw.get("version") != FORMAT_VERSION:
            raise TicketStoreError(
                f"{path} is not a version {FORMAT_VERSION} ticket file. "
                "Run `rag-assistant tickets reset` to start again from the seed tickets."
            )
        try:
            tickets = [Ticket.model_validate(item) for item in raw.get("tickets", [])]
        except ValidationError as exc:
            raise TicketStoreError(
                f"{path} holds a ticket that is not valid: {_describe(exc)}"
            ) from exc
        ids = [ticket.id for ticket in tickets]
        if len(set(ids)) != len(ids):
            raise TicketStoreError(f"{path} holds the same ticket ID more than once.")
        return tickets

    def _seed(self) -> list[Ticket]:
        if self._seed_path is None or not self._seed_path.is_file():
            return []
        return self._parse(self._seed_path)

    def _read(self) -> list[Ticket]:
        if not self._path.is_file():
            tickets = self._seed()
            self._write(tickets)
            return tickets
        return self._parse(self._path)

    def _write(self, tickets: Sequence[Ticket]) -> None:
        """Replace the file in one step, so a crash never leaves half a file behind."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": FORMAT_VERSION,
            "tickets": [ticket.model_dump(mode="json") for ticket in tickets],
        }
        handle, name = tempfile.mkstemp(dir=self._path.parent, prefix=".tickets-", suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
            Path(name).replace(self._path)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------ #
    # Operations
    # ------------------------------------------------------------------ #

    def reset(self) -> int:
        """Throw away the working file and start again from the seed. Returns the count."""
        with self._lock:
            tickets = self._seed()
            self._write(tickets)
            return len(tickets)

    def count(self) -> int:
        with self._lock:
            return len(self._read())

    def get(self, ticket_id: str) -> Ticket:
        with self._lock:
            return self._find(self._read(), ticket_id)

    @staticmethod
    def _find(tickets: Sequence[Ticket], ticket_id: str) -> Ticket:
        wanted = ticket_id.strip().upper()
        if not _TICKET_ID.match(wanted):
            raise TicketError(f"Ticket IDs look like TCK-1001. Got: {ticket_id[:40]!r}")
        for ticket in tickets:
            if ticket.id == wanted:
                return ticket
        raise TicketNotFoundError(f"There is no ticket {wanted}.")

    def search(
        self,
        query: str | None = None,
        *,
        status: str | None = None,
        priority: str | None = None,
        product: str | None = None,
        requester_email: str | None = None,
        limit: int = 10,
    ) -> tuple[list[TicketSummary], int]:
        """Matching tickets, best first, and how many matched before the limit.

        With a query, a ticket matches when it shares at least one meaningful
        word with it; more shared words rank higher, and words in the subject
        count double. Without one, every ticket that passes the filters matches,
        most recently updated first.
        """
        if not 1 <= limit <= SEARCH_LIMIT_MAX:
            raise TicketError(f"limit must be between 1 and {SEARCH_LIMIT_MAX}.")
        with self._lock:
            tickets = self._read()
        wanted = set(terms(query)) if query and query.strip() else set()
        if query and query.strip() and not wanted:
            # Only common words such as "the" or "how": nothing to match on.
            return [], 0
        email = requester_email.strip().lower() if requester_email else None

        scored: list[tuple[int, Ticket]] = []
        for ticket in tickets:
            if status and ticket.status != status:
                continue
            if priority and ticket.priority != priority:
                continue
            if product and ticket.product != product:
                continue
            if email and ticket.requester_email.lower() != email:
                continue
            score = 0
            if wanted:
                subject = set(terms(f"{ticket.id} {ticket.subject}"))
                rest = set(terms(" ".join([ticket.description, *ticket.tags])))
                rest.update(*(terms(comment.body) for comment in ticket.comments))
                score = 2 * len(wanted & subject) + len((wanted & rest) - subject)
                if score == 0:
                    continue
            scored.append((score, ticket))
        scored.sort(key=lambda pair: pair[1].id)
        scored.sort(key=lambda pair: pair[1].updated_at, reverse=True)
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [TicketSummary.of(ticket) for _, ticket in scored[:limit]], len(scored)

    def create(
        self,
        *,
        subject: str,
        description: str,
        requester_email: str,
        product: str = "other",
        priority: str = "normal",
        tags: Sequence[str] = (),
        client_request_id: str | None = None,
    ) -> Created:
        """Add a ticket with status ``open``.

        ``client_request_id`` makes the call safe to repeat: a second call with
        the same ID returns the ticket the first one made instead of adding another.
        """
        with self._lock:
            tickets = self._read()
            if client_request_id:
                for existing in tickets:
                    if existing.client_request_id == client_request_id:
                        return Created(existing, created=False)
            number = max(
                (int(ticket.id.split("-")[1]) for ticket in tickets), default=FIRST_NUMBER - 1
            )
            now = self._clock()
            try:
                ticket = Ticket.model_validate(
                    {
                        "id": f"TCK-{max(number + 1, FIRST_NUMBER)}",
                        "subject": clean_text(subject),
                        "description": clean_text(description),
                        "priority": priority,
                        "product": product.strip().lower(),
                        "requester_email": requester_email.strip(),
                        "tags": _normalize_tags(tags),
                        "created_at": now,
                        "updated_at": now,
                        "client_request_id": client_request_id,
                    }
                )
            except ValidationError as exc:
                raise TicketError(f"The ticket was not created. {_describe(exc)}") from exc
            self._write([*tickets, ticket])
            return Created(ticket, created=True)

    def update(
        self,
        ticket_id: str,
        *,
        status: str | None = None,
        priority: str | None = None,
        assignee: str | None = None,
        add_tags: Sequence[str] = (),
        comment: str | None = None,
        author: str = "assistant",
    ) -> Updated:
        """Change a ticket. Only the fields given are touched; every change is logged.

        Raises :class:`TicketError` when nothing would change, when the status
        move is not allowed, or when the ticket is closed.
        """
        with self._lock:
            tickets = self._read()
            current = self._find(tickets, ticket_id)
            if current.status == "closed":
                raise TicketError(
                    f"{current.id} is closed and cannot be changed. Create a new ticket instead."
                )
            now = self._clock()
            data = current.model_dump()
            changed: list[str] = []
            history: list[dict[str, str | None]] = list(data["history"])

            def record(field: str, old: str | None, new: str | None) -> None:
                changed.append(field)
                history.append({"at": now, "field": field, "old": old, "new": new})

            if status is not None and status != current.status:
                allowed = TRANSITIONS[current.status]
                if status not in allowed:
                    raise TicketError(
                        f"{current.id} is {current.status}; from there it can only move to "
                        f"{' or '.join(allowed)}. Got: {status[:20]!r}"
                    )
                data["status"] = status
                record("status", current.status, status)
            if priority is not None and priority != current.priority:
                data["priority"] = priority
                record("priority", current.priority, priority)
            if assignee is not None:
                person = clean_text(assignee) or None
                if person != current.assignee:
                    data["assignee"] = person
                    record("assignee", current.assignee, person)
            new_tags = [tag for tag in _normalize_tags(add_tags) if tag not in current.tags]
            if new_tags:
                if len(current.tags) + len(new_tags) > TAGS_MAX:
                    raise TicketError(f"A ticket can have at most {TAGS_MAX} tags.")
                data["tags"] = [*current.tags, *new_tags]
                record("tags", ", ".join(current.tags) or None, ", ".join(data["tags"]))
            if comment is not None and clean_text(comment):
                data["comments"] = [
                    *data["comments"],
                    {
                        "author": clean_text(author) or "assistant",
                        "body": clean_text(comment),
                        "created_at": now,
                    },
                ]
                changed.append("comments")

            if not changed:
                raise TicketError(
                    f"Nothing to change on {current.id}: the values given match what it has."
                )
            data["history"] = history
            data["updated_at"] = now
            try:
                updated = Ticket.model_validate(data)
            except ValidationError as exc:
                raise TicketError(f"{current.id} was not changed. {_describe(exc)}") from exc
            self._write([updated if ticket.id == current.id else ticket for ticket in tickets])
            return Updated(updated, tuple(changed))


def _normalize_tags(tags: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for tag in tags:
        value = tag.strip().lower()
        if value and value not in seen:
            seen.append(value)
    return seen
