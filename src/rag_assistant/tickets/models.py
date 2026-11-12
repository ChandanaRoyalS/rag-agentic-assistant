"""Ticket data structures and the rules every ticket has to satisfy."""

from __future__ import annotations

import re
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Status = Literal["open", "pending", "resolved", "closed"]
Priority = Literal["low", "normal", "high", "urgent"]

STATUSES: tuple[str, ...] = get_args(Status)
PRIORITIES: tuple[str, ...] = get_args(Priority)

#: Which status a ticket may move to from each status. A closed ticket is final:
#: a customer who writes in again gets a new ticket that refers to the old one.
TRANSITIONS: dict[str, tuple[str, ...]] = {
    "open": ("pending", "resolved"),
    "pending": ("open", "resolved"),
    "resolved": ("open", "closed"),
    "closed": (),
}

TICKET_ID_PATTERN = r"^TCK-[0-9]{4,9}$"
EMAIL_PATTERN = r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+$"
TAG_PATTERN = r"^[a-z0-9][a-z0-9-]{0,39}$"
PRODUCT_PATTERN = r"^[a-z0-9][a-z0-9-]{0,39}$"

SUBJECT_MAX = 200
BODY_MAX = 5000
TAGS_MAX = 10

# Characters that would let ticket text draw extra lines or hide text in a terminal or a
# prompt: control characters other than newline and tab.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean_text(value: str) -> str:
    """Trim, and drop control characters. Newlines and tabs are kept."""
    return _CONTROL.sub("", value.replace("\r\n", "\n").replace("\r", "\n")).strip()


TicketId = Annotated[str, StringConstraints(pattern=TICKET_ID_PATTERN)]
Email = Annotated[str, StringConstraints(pattern=EMAIL_PATTERN, max_length=254)]
Tag = Annotated[str, StringConstraints(pattern=TAG_PATTERN)]
Product = Annotated[str, StringConstraints(pattern=PRODUCT_PATTERN)]
Subject = Annotated[str, StringConstraints(min_length=3, max_length=SUBJECT_MAX)]
Body = Annotated[str, StringConstraints(min_length=1, max_length=BODY_MAX)]
Person = Annotated[str, StringConstraints(min_length=1, max_length=80)]
RequestId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{8,80}$")]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Comment(_Model):
    author: Person
    body: Body
    created_at: str


class Change(_Model):
    """One field changing value. Kept so an update never loses what was there before."""

    at: str
    field: str
    old: str | None
    new: str | None


class Ticket(_Model):
    id: TicketId
    subject: Subject
    description: Body
    status: Status = "open"
    priority: Priority = "normal"
    product: Product = "other"
    requester_email: Email
    assignee: Person | None = None
    tags: list[Tag] = Field(default_factory=list, max_length=TAGS_MAX)
    created_at: str
    updated_at: str
    comments: list[Comment] = Field(default_factory=list)
    history: list[Change] = Field(default_factory=list)
    client_request_id: RequestId | None = None

    @field_validator("tags")
    @classmethod
    def _no_duplicate_tags(cls, tags: list[str]) -> list[str]:
        if len(set(tags)) != len(tags):
            raise ValueError("tags must not repeat")
        return tags


class TicketSummary(_Model):
    """What a search returns: enough to pick a ticket, without its full text."""

    id: str
    subject: str
    status: Status
    priority: Priority
    product: str
    requester_email: str
    assignee: str | None
    tags: list[str]
    updated_at: str
    comments: int

    @classmethod
    def of(cls, ticket: Ticket) -> TicketSummary:
        return cls(
            id=ticket.id,
            subject=ticket.subject,
            status=ticket.status,
            priority=ticket.priority,
            product=ticket.product,
            requester_email=ticket.requester_email,
            assignee=ticket.assignee,
            tags=list(ticket.tags),
            updated_at=ticket.updated_at,
            comments=len(ticket.comments),
        )
