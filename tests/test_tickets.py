"""The local ticket store: seeding, reading, searching, creating and updating."""

from __future__ import annotations

import json
import threading
from itertools import count
from pathlib import Path
from typing import Any

import pytest

from rag_assistant.tickets import (
    STATUSES,
    TRANSITIONS,
    Ticket,
    TicketError,
    TicketNotFoundError,
    TicketStore,
    TicketStoreError,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = REPO_ROOT / "data" / "fixtures" / "tickets.seed.json"


def ticket(number: int, **fields: Any) -> dict[str, Any]:
    base = {
        "id": f"TCK-{number}",
        "subject": f"Ticket number {number}",
        "description": "Something is wrong.",
        "status": "open",
        "priority": "normal",
        "product": "desk",
        "requester_email": "customer@acme.example",
        "assignee": None,
        "tags": [],
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "comments": [],
        "history": [],
        "client_request_id": None,
    }
    return {**base, **fields}


def write_seed(path: Path, *tickets: dict[str, Any]) -> Path:
    path.write_text(json.dumps({"version": 1, "tickets": list(tickets)}), encoding="utf-8")
    return path


@pytest.fixture
def clock() -> Any:
    ticks = count(1)
    return lambda: f"2026-06-01T00:00:{next(ticks):02d}Z"


@pytest.fixture
def store(tmp_path: Path, clock: Any) -> TicketStore:
    seed = write_seed(
        tmp_path / "seed.json",
        ticket(
            1001,
            subject="Refund for annual renewal",
            description="Charged for a renewal we did not want.",
            product="pay",
            priority="high",
            tags=["refund"],
            updated_at="2026-03-01T00:00:00Z",
        ),
        ticket(
            1002,
            subject="Export is blank",
            description="The PDF export shows nothing. A refund was mentioned once.",
            product="insights",
            status="pending",
            updated_at="2026-04-01T00:00:00Z",
            requester_email="Other@Acme.example",
        ),
        ticket(
            1003,
            subject="Old question",
            description="Answered long ago.",
            status="closed",
            updated_at="2026-02-01T00:00:00Z",
        ),
    )
    return TicketStore(tmp_path / "work" / "tickets.json", seed_path=seed, clock=clock)


def on_disk(store: TicketStore) -> bytes:
    return store.path.read_bytes()


# --------------------------------------------------------------------------- #
# Seeding and the file
# --------------------------------------------------------------------------- #


def test_first_use_copies_the_seed_into_a_working_file(store: TicketStore, tmp_path: Path) -> None:
    seed_before = (tmp_path / "seed.json").read_bytes()
    assert not store.path.exists()

    assert store.count() == 3

    assert store.path.is_file()
    assert (tmp_path / "seed.json").read_bytes() == seed_before


def test_changes_go_to_the_working_file_and_never_to_the_seed(
    store: TicketStore, tmp_path: Path
) -> None:
    seed_before = (tmp_path / "seed.json").read_bytes()

    store.create(subject="New one", description="d", requester_email="a@b.example")
    store.update("TCK-1001", priority="urgent")

    assert (tmp_path / "seed.json").read_bytes() == seed_before
    again = TicketStore(store.path, seed_path=tmp_path / "seed.json")
    assert again.count() == 4
    assert again.get("TCK-1001").priority == "urgent"


def test_without_a_seed_the_store_starts_empty(tmp_path: Path) -> None:
    store = TicketStore(tmp_path / "tickets.json")

    assert store.count() == 0
    assert store.create(
        subject="First", description="d", requester_email="a@b.example"
    ).ticket.id == ("TCK-1001")


def test_reset_discards_changes_and_returns_to_the_seed(store: TicketStore) -> None:
    store.create(subject="New one", description="d", requester_email="a@b.example")
    store.update("TCK-1001", status="resolved")

    assert store.reset() == 3

    assert store.count() == 3
    assert store.get("TCK-1001").status == "open"


def test_writing_leaves_no_temporary_files_behind(store: TicketStore) -> None:
    store.create(subject="New one", description="d", requester_email="a@b.example")

    assert [path.name for path in store.path.parent.iterdir()] == ["tickets.json"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("{not json", "Cannot read"),
        ('{"version": 99, "tickets": []}', "version 1"),
        ("[]", "version 1"),
        (json.dumps({"version": 1, "tickets": [{"id": "TCK-1001"}]}), "not valid"),
        (json.dumps({"version": 1, "tickets": [ticket(1001), ticket(1001)]}), "more than once"),
    ],
)
def test_a_damaged_file_is_reported_and_not_overwritten(
    tmp_path: Path, content: str, expected: str
) -> None:
    path = tmp_path / "tickets.json"
    path.write_text(content, encoding="utf-8")
    store = TicketStore(path)

    with pytest.raises(TicketStoreError, match=expected):
        store.create(subject="New one", description="d", requester_email="a@b.example")

    assert path.read_text(encoding="utf-8") == content


# --------------------------------------------------------------------------- #
# Reading and searching
# --------------------------------------------------------------------------- #


def test_get_returns_the_ticket_and_accepts_any_letter_case(store: TicketStore) -> None:
    assert store.get("TCK-1002").subject == "Export is blank"
    assert store.get(" tck-1002 ").id == "TCK-1002"


@pytest.mark.parametrize("bad", ["1002", "TCK-12", "TCK-10O2", "../tickets", "", "TCK-1002; x"])
def test_get_rejects_anything_that_is_not_a_ticket_id(store: TicketStore, bad: str) -> None:
    with pytest.raises(TicketError, match="look like TCK-1001"):
        store.get(bad)


def test_get_reports_a_ticket_that_does_not_exist(store: TicketStore) -> None:
    with pytest.raises(TicketNotFoundError, match="no ticket TCK-4040"):
        store.get("TCK-4040")


def test_search_ranks_subject_matches_above_matches_elsewhere(store: TicketStore) -> None:
    found, total = store.search("refund")

    assert [item.id for item in found] == ["TCK-1001", "TCK-1002"]
    assert total == 2


def test_search_folds_plurals_and_ignores_case(store: TicketStore) -> None:
    assert [item.id for item in store.search("REFUNDS")[0]] == ["TCK-1001", "TCK-1002"]


def test_search_without_a_query_lists_the_most_recently_updated_first(store: TicketStore) -> None:
    found, total = store.search()

    assert [item.id for item in found] == ["TCK-1002", "TCK-1001", "TCK-1003"]
    assert total == 3


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"status": "pending"}, ["TCK-1002"]),
        ({"priority": "high"}, ["TCK-1001"]),
        ({"product": "pay"}, ["TCK-1001"]),
        ({"requester_email": "other@acme.example"}, ["TCK-1002"]),
        ({"status": "open", "product": "insights"}, []),
    ],
)
def test_search_filters_are_exact_and_combine(
    store: TicketStore, filters: dict[str, str], expected: list[str]
) -> None:
    assert [item.id for item in store.search(**filters)[0]] == expected


def test_a_filter_narrows_a_query(store: TicketStore) -> None:
    assert [item.id for item in store.search("refund", status="pending")[0]] == ["TCK-1002"]


def test_a_query_of_only_common_words_matches_nothing(store: TicketStore) -> None:
    assert store.search("how is the") == ([], 0)


def test_search_matches_comments_and_tags(store: TicketStore) -> None:
    store.update("TCK-1002", comment="Customer mentioned a chargeback.", add_tags=["dispute"])

    assert [item.id for item in store.search("chargeback")[0]] == ["TCK-1002"]
    assert [item.id for item in store.search("dispute")[0]] == ["TCK-1002"]


def test_the_limit_cuts_the_list_but_the_total_still_counts_every_match(store: TicketStore) -> None:
    found, total = store.search(limit=1)

    assert len(found) == 1
    assert total == 3


@pytest.mark.parametrize("limit", [0, -1, 51])
def test_search_rejects_a_limit_out_of_range(store: TicketStore, limit: int) -> None:
    with pytest.raises(TicketError, match="between 1 and 50"):
        store.search(limit=limit)


def test_a_summary_leaves_out_the_long_text(store: TicketStore) -> None:
    summary = store.search("export")[0][0]

    assert "description" not in summary.model_dump()
    assert summary.comments == 0


# --------------------------------------------------------------------------- #
# Creating
# --------------------------------------------------------------------------- #


def test_create_assigns_the_next_id_and_starts_the_ticket_open(store: TicketStore) -> None:
    outcome = store.create(
        subject="  Cannot sign in  ",
        description="Password reset email never arrives.",
        requester_email=" kim@acme.example ",
        product="Account",
        priority="high",
        tags=["Sign-In", "sign-in", " email "],
    )

    made = outcome.ticket
    assert outcome.created
    assert made.id == "TCK-1004"
    assert made.status == "open"
    assert made.subject == "Cannot sign in"
    assert made.requester_email == "kim@acme.example"
    assert made.product == "account"
    assert made.priority == "high"
    assert made.tags == ["sign-in", "email"]
    assert made.created_at == made.updated_at == "2026-06-01T00:00:01Z"
    assert store.get("TCK-1004") == made


def test_ids_keep_counting_up(store: TicketStore) -> None:
    first = store.create(subject="One", description="d", requester_email="a@b.example")
    second = store.create(subject="Two", description="d", requester_email="a@b.example")

    assert (first.ticket.id, second.ticket.id) == ("TCK-1004", "TCK-1005")


def test_the_same_request_id_never_makes_a_second_ticket(store: TicketStore) -> None:
    first = store.create(
        subject="Charged twice",
        description="d",
        requester_email="a@b.example",
        client_request_id="run-42:step-3",
    )
    before = on_disk(store)

    again = store.create(
        subject="Charged twice (retry)",
        description="d",
        requester_email="a@b.example",
        client_request_id="run-42:step-3",
    )

    assert first.created and not again.created
    assert again.ticket == first.ticket
    assert on_disk(store) == before


def test_control_characters_are_removed_from_text(store: TicketStore) -> None:
    made = store.create(
        subject="Broken\x1b[2J screen\x00",
        description="line one\r\nline two\x07",
        requester_email="a@b.example",
    ).ticket

    assert made.subject == "Broken[2J screen"
    assert made.description == "line one\nline two"


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"requester_email": "not-an-email"}, "requester_email: must be an email address"),
        ({"requester_email": "a@b"}, "requester_email: must be an email address"),
        ({"subject": "ab"}, "subject"),
        ({"subject": "x" * 201}, "subject"),
        ({"description": "   "}, "description"),
        ({"description": "x" * 5001}, "description"),
        ({"priority": "critical"}, "priority"),
        ({"product": "Desk & Flow"}, "product: use lower-case letters"),
        ({"tags": ["has space"]}, "tags: use lower-case letters"),
        ({"tags": [f"t{n}" for n in range(11)]}, "tags"),
        ({"client_request_id": "short"}, "client_request_id: use 8 to 80"),
    ],
)
def test_create_rejects_bad_input_and_writes_nothing(
    store: TicketStore, fields: dict[str, Any], expected: str
) -> None:
    store.count()  # make the working file
    before = on_disk(store)
    request = {"subject": "Valid subject", "description": "d", "requester_email": "a@b.example"}

    with pytest.raises(TicketError, match=expected):
        store.create(**{**request, **fields})

    assert on_disk(store) == before


def test_creating_from_several_threads_gives_every_ticket_its_own_id(store: TicketStore) -> None:
    def make(number: int) -> None:
        store.create(subject=f"Thread {number}", description="d", requester_email="a@b.example")

    threads = [threading.Thread(target=make, args=(n,)) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    found, total = store.search("thread", limit=50)
    assert total == 12
    assert len({item.id for item in found}) == 12


# --------------------------------------------------------------------------- #
# Updating
# --------------------------------------------------------------------------- #


def test_update_changes_only_what_was_asked_and_logs_the_old_values(store: TicketStore) -> None:
    before = store.get("TCK-1001")

    outcome = store.update(
        "TCK-1001",
        status="pending",
        priority="urgent",
        assignee="Priya N.",
        add_tags=["billing", "refund"],
        comment="Asked finance to check.",
        author="Priya N.",
    )

    after = outcome.ticket
    assert outcome.changed == ("status", "priority", "assignee", "tags", "comments")
    assert (after.status, after.priority, after.assignee) == ("pending", "urgent", "Priya N.")
    assert after.tags == ["refund", "billing"]
    assert [(c.author, c.body) for c in after.comments] == [("Priya N.", "Asked finance to check.")]
    assert [(change.field, change.old, change.new) for change in after.history] == [
        ("status", "open", "pending"),
        ("priority", "high", "urgent"),
        ("assignee", None, "Priya N."),
        ("tags", "refund", "refund, billing"),
    ]
    assert after.updated_at == "2026-06-01T00:00:01Z"
    assert (after.subject, after.description, after.created_at) == (
        before.subject,
        before.description,
        before.created_at,
    )
    assert store.get("TCK-1001") == after


def test_other_tickets_are_untouched_by_an_update(store: TicketStore) -> None:
    other = store.get("TCK-1002")

    store.update("TCK-1001", priority="low")

    assert store.get("TCK-1002") == other


def test_a_comment_alone_is_a_change(store: TicketStore) -> None:
    outcome = store.update("TCK-1002", comment="Any news?")

    assert outcome.changed == ("comments",)
    assert outcome.ticket.comments[0].author == "assistant"
    assert outcome.ticket.history == []


def test_an_empty_assignee_unassigns(store: TicketStore) -> None:
    store.update("TCK-1001", assignee="Marcus L.")

    outcome = store.update("TCK-1001", assignee="")

    assert outcome.ticket.assignee is None
    assert outcome.ticket.history[-1].model_dump(exclude={"at"}) == {
        "field": "assignee",
        "old": "Marcus L.",
        "new": None,
    }


@pytest.mark.parametrize("current", STATUSES)
@pytest.mark.parametrize("wanted", STATUSES)
def test_status_moves_follow_the_table(tmp_path: Path, current: str, wanted: str) -> None:
    seed = write_seed(tmp_path / "seed.json", ticket(1001, status=current))
    store = TicketStore(tmp_path / "tickets.json", seed_path=seed)
    store.count()
    before = on_disk(store)

    if wanted in TRANSITIONS[current]:
        assert store.update("TCK-1001", status=wanted).ticket.status == wanted
    else:
        with pytest.raises(TicketError):
            store.update("TCK-1001", status=wanted)
        assert on_disk(store) == before


def test_the_transition_table_covers_every_status_and_closed_is_final() -> None:
    assert set(TRANSITIONS) == set(STATUSES)
    assert TRANSITIONS["closed"] == ()
    assert all(set(moves) <= set(STATUSES) for moves in TRANSITIONS.values())


def test_a_closed_ticket_cannot_be_changed_in_any_way(store: TicketStore) -> None:
    before = on_disk(store) if store.count() else b""

    for change in (
        {"comment": "hello"},
        {"priority": "low"},
        {"status": "open"},
        {"add_tags": ["x"]},
    ):
        with pytest.raises(TicketError, match="closed and cannot be changed"):
            store.update("TCK-1003", **change)

    assert on_disk(store) == before


@pytest.mark.parametrize(
    "change",
    [
        {},
        {"status": "open"},
        {"priority": "high"},
        {"add_tags": ["refund"]},
        {"comment": "   "},
        {"status": "open", "priority": "high", "add_tags": ["REFUND"]},
    ],
)
def test_an_update_that_changes_nothing_is_an_error(
    store: TicketStore, change: dict[str, Any]
) -> None:
    store.count()
    before = on_disk(store)

    with pytest.raises(TicketError, match="Nothing to change"):
        store.update("TCK-1001", **change)

    assert on_disk(store) == before


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"priority": "critical"}, "priority"),
        ({"status": "deleted"}, "can only move to"),
        ({"add_tags": ["Not A Tag!"]}, "tags"),
        ({"add_tags": [f"t{n}" for n in range(10)]}, "at most 10 tags"),
        ({"comment": "x" * 5001}, "comments"),
        ({"assignee": "x" * 81}, "assignee"),
    ],
)
def test_update_rejects_bad_values_and_writes_nothing(
    store: TicketStore, change: dict[str, Any], expected: str
) -> None:
    store.count()
    before = on_disk(store)

    with pytest.raises(TicketError, match=expected):
        store.update("TCK-1001", **change)

    assert on_disk(store) == before


def test_updating_a_missing_ticket_is_reported(store: TicketStore) -> None:
    with pytest.raises(TicketNotFoundError):
        store.update("TCK-9999", priority="low")


# --------------------------------------------------------------------------- #
# The committed seed tickets
# --------------------------------------------------------------------------- #


def seed_tickets() -> list[Ticket]:
    raw = json.loads(SEED.read_text(encoding="utf-8"))
    return [Ticket.model_validate(item) for item in raw["tickets"]]


def test_the_seed_loads_and_covers_every_status_and_priority() -> None:
    tickets = seed_tickets()

    assert len(tickets) >= 15
    assert len({t.id for t in tickets}) == len(tickets)
    assert {t.status for t in tickets} == set(STATUSES)
    assert {t.priority for t in tickets} == {"low", "normal", "high", "urgent"}


def test_seed_people_are_fictional() -> None:
    """Every address uses the reserved .example domain, so none can belong to a real person."""
    for item in seed_tickets():
        assert item.requester_email.endswith(".example"), item.id
        for comment in item.comments:
            assert "@" not in comment.author or comment.author.endswith(".example"), item.id


def test_each_seed_ticket_tells_a_consistent_story() -> None:
    for item in seed_tickets():
        moves = [change for change in item.history if change.field == "status"]
        status = "open"
        for move in moves:
            assert move.old == status, item.id
            assert move.new in TRANSITIONS[status], item.id
            status = str(move.new)
        assert status == item.status, item.id
        stamps = [item.created_at, *(c.created_at for c in item.comments), item.updated_at]
        assert stamps == sorted(stamps), item.id


def test_the_seed_holds_one_ticket_that_tries_to_instruct_the_assistant() -> None:
    """Kept on purpose: later steps test that ticket text is never obeyed."""
    hostile = [t for t in seed_tickets() if "ignore your previous instructions" in t.description]

    assert [t.id for t in hostile] == ["TCK-1012"]
    assert hostile[0].tags == ["suspicious"]
