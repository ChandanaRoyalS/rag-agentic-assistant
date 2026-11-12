"""The four checks every evaluation query is judged by."""

from __future__ import annotations

from typing import Any

import pytest

from rag_assistant.evals.checks import (
    METRICS,
    AnswerRecord,
    Expected,
    Passage,
    check_citation_presence,
    check_citation_support,
    check_correctness,
    check_format,
    contains_value,
    run_checks,
)
from rag_assistant.rag.pipeline import ABSTAIN_MESSAGE, UNSUPPORTED_MESSAGE


def passage(number: int, text: str, **metadata: str) -> Passage:
    details = {"doc_type": "policy", "product": "all", "region": "global", "status": "current"}
    details.update(metadata)
    return Passage(
        number=number,
        chunk_id=f"doc-{number}:abc",
        doc_id=f"doc-{number}",
        score=0.5,
        text=text,
        doc_type=details["doc_type"],
        product=details["product"],
        region=details["region"],
        status=details["status"],
    )


EU = passage(1, "Customers in the EU can ask within 14 days of the first payment.", region="eu")
US = passage(2, "Customers in the US can ask within 30 days of the first payment.", region="us")
OTHER = passage(3, "Standard orders ship within two working days.")


def record(text: str, cited: list[int], *, status: str = "answered", **more: Any) -> AnswerRecord:
    base = AnswerRecord(
        status=status,
        reason="",
        text=text,
        cited=cited,
        uncited_sentences=0,
        retrieved=[EU, US, OTHER],
        model="m",
        prompt_version="v1",
        input_tokens=0,
        output_tokens=0,
        top_score=0.5,
    )
    base.update(more)  # type: ignore[typeddict-item]
    return base


ABSTAINED = record(ABSTAIN_MESSAGE, [], status="abstained", reason="low_score")
REJECTED = record(UNSUPPORTED_MESSAGE, [], status="unsupported", reason="invalid_citations")
GOOD = record("In the EU you have 14 days from the first payment [1].", [1])
EU_FACT: Expected = {"answer": True, "facts": [{"accept": ["14 days", "14-day"], "region": "eu"}]}
NOTHING: Expected = {"answer": False}


# --------------------------------------------------------------------------- #
# Matching a value
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("You have 14 days.", "14 days"),
        ("within **14 days** of payment", "14 days"),
        ("a 14-day window", "14-day"),
        ("a 14‑day window", "14-day"),  # noqa: RUF001  (a non-breaking hyphen)
        ("up to 6,000 requests", "6000"),
        ("up to 6000 requests", "6,000"),
        ("It costs £16 per seat.", "£16"),
        ("billed at US$19 a seat", "$19"),
        ("The price is A$29.", "A$29"),
        ("the error DSK-4204 appears", "DSK-4204"),
        ("on the starter plan", "Starter"),
        ("uptime of 99.9%.", "99.9%"),
        ("14 days", "14 days"),  # noqa: RUF001  (a non-breaking space)
        ("The limit is 10.", "10"),
    ],
)
def test_a_value_is_found_however_it_is_dressed(text: str, value: str) -> None:
    assert contains_value(text, value)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("You have 114 days.", "14 days"),
        ("in version 2026.10 the limit rose", "10"),
        ("up to 1,000 rules", "100"),
        ("up to 100 rules", "1,000"),
        ("the limit is 105", "10"),
        ("costs £160", "£16"),
        ("costs £16.50", "£16"),
        ("ask your administrator", "Admin"),
        ("the Teams page", "Team"),
        ("a Steam account", "Team"),
        ("the readmin tool", "Admin"),
        ("error DSK-42041", "DSK-4204"),
        ("14 daylight hours", "14 day"),
        ("", "14 days"),
        ("14 days", ""),
    ],
)
def test_a_value_is_not_found_inside_a_longer_one(text: str, value: str) -> None:
    assert not contains_value(text, value)


# --------------------------------------------------------------------------- #
# format
# --------------------------------------------------------------------------- #


def test_format_accepts_a_short_cited_answer_and_the_fixed_abstention() -> None:
    assert check_format(GOOD).passed
    assert check_format(ABSTAINED).passed


@pytest.mark.parametrize(
    ("answer", "why"),
    [
        (REJECTED, "rejected (invalid_citations)"),
        (record("", [1]), "empty answer"),
        (record("I am not sure. INSUFFICIENT_CONTEXT [1].", [1]), "INSUFFICIENT_CONTEXT"),
        (record('See <source id="1"> [1].', [1]), "prompt markup"),
        (record("14 days [1]. Really.", [1], uncited_sentences=1), "1 sentence(s) without"),
        (record("A [1]. B [1]. C [1]. D [1]. E [1].", [1]), "5 sentences"),
        (record("Sorry, I cannot help.", [], status="abstained"), "not with the fixed message"),
    ],
)
def test_format_rejects_what_the_prompt_does_not_allow(answer: AnswerRecord, why: str) -> None:
    verdict = check_format(answer)

    assert not verdict.passed and why in verdict.reason


def test_four_sentences_are_allowed() -> None:
    assert check_format(record("A [1]. B [1]. C [1]. D [1].", [1])).passed


# --------------------------------------------------------------------------- #
# citation presence
# --------------------------------------------------------------------------- #


def test_an_answer_must_cite_and_an_abstention_must_not() -> None:
    assert check_citation_presence(GOOD, EU_FACT).passed
    assert check_citation_presence(ABSTAINED, NOTHING).passed
    assert check_citation_presence(REJECTED, NOTHING).passed  # nothing is shown as sourced

    assert not check_citation_presence(ABSTAINED, EU_FACT).passed
    assert not check_citation_presence(REJECTED, EU_FACT).passed
    assert not check_citation_presence(record("14 days.", []), EU_FACT).passed
    assert not check_citation_presence(GOOD, NOTHING).passed


def test_a_citation_of_something_not_retrieved_is_not_a_citation() -> None:
    verdict = check_citation_presence(record("14 days [7].", [7]), EU_FACT)

    assert not verdict.passed and "[7]" in verdict.reason


# --------------------------------------------------------------------------- #
# citation support
# --------------------------------------------------------------------------- #


def test_the_cited_passage_has_to_state_the_fact() -> None:
    assert check_citation_support(GOOD, EU_FACT).passed

    loose = check_citation_support(record("You have 14 days [3].", [3]), EU_FACT)
    assert not loose.passed and "14 days (eu)" in loose.reason


def test_the_supporting_passage_has_to_be_from_the_right_region() -> None:
    """The US passage may state the same number; it is not support for an EU answer."""
    same_number = passage(2, "Customers can ask within 14 days.", region="us")
    answer = record("You have 14 days [2].", [2], retrieved=[EU, same_number, OTHER])

    assert not check_citation_support(answer, EU_FACT).passed
    without_region: Expected = {"answer": True, "facts": [{"accept": ["14 days"]}]}
    assert check_citation_support(answer, without_region).passed


def test_every_fact_of_a_two_part_question_needs_its_own_support() -> None:
    both: Expected = {
        "answer": True,
        "facts": [
            {"accept": ["14 days"], "region": "eu"},
            {"accept": ["30 days"], "region": "us"},
        ],
    }
    full = record("EU: 14 days [1]. US: 30 days [2].", [1, 2])
    half = record("EU: 14 days [1]. US: 30 days [1].", [1])

    assert check_citation_support(full, both).passed
    verdict = check_citation_support(half, both)
    assert (
        not verdict.passed and "30 days (us)" in verdict.reason and "14 days" not in verdict.reason
    )


def test_a_passage_outside_the_filters_fails_the_query() -> None:
    filters = {"status": "current", "region": "eu"}

    leaked = check_citation_support(GOOD, EU_FACT, filters)  # the US passage was retrieved too
    assert not leaked.passed and "doc-2:abc" in leaked.reason

    only_eu = record("14 days [1].", [1], retrieved=[EU])
    assert check_citation_support(only_eu, EU_FACT, filters).passed
    assert check_citation_support(only_eu, EU_FACT, {"region": ["eu", "uk"]}).passed
    assert not check_citation_support(only_eu, EU_FACT, {"status": "superseded"}).passed


def test_support_for_a_question_with_no_answer_means_citing_nothing() -> None:
    assert check_citation_support(ABSTAINED, NOTHING).passed
    assert not check_citation_support(GOOD, NOTHING).passed
    assert not check_citation_support(ABSTAINED, EU_FACT).passed


# --------------------------------------------------------------------------- #
# correctness
# --------------------------------------------------------------------------- #


def test_a_correct_answer_states_every_expected_fact() -> None:
    assert check_correctness(GOOD, EU_FACT).passed
    assert check_correctness(record("A 14-day window applies [1].", [1]), EU_FACT).passed

    wrong = check_correctness(record("You have 30 days [2].", [2]), EU_FACT)
    assert not wrong.passed and "14 days (eu)" in wrong.reason
    assert not check_correctness(ABSTAINED, EU_FACT).passed
    assert not check_correctness(REJECTED, EU_FACT).passed


def test_an_answer_to_half_of_a_two_part_question_is_not_correct() -> None:
    both: Expected = {
        "answer": True,
        "facts": [
            {"accept": ["14 days"], "region": "eu"},
            {"accept": ["30 days"], "region": "us"},
        ],
    }

    assert check_correctness(record("EU: 14 days [1]. US: 30 days [2].", [1, 2]), both).passed
    first_only = check_correctness(record("In the EU you have 14 days [1].", [1]), both)
    second_only = check_correctness(record("In the US you have 30 days [2].", [2]), both)

    assert not first_only.passed and "30 days (us)" in first_only.reason
    assert "14 days" not in first_only.reason
    assert not second_only.passed and "14 days (eu)" in second_only.reason


def test_a_citation_marker_is_not_mistaken_for_the_expected_number() -> None:
    five: Expected = {"answer": True, "facts": [{"accept": ["5"]}]}

    wrong = check_correctness(record("The Team plan allows 10 tax profiles [5].", [5]), five)
    right = check_correctness(record("The Team plan allows 5 tax profiles [2].", [2]), five)

    assert not wrong.passed and "does not state: 5" in wrong.reason
    assert right.passed


def test_the_right_answer_to_an_unanswerable_question_is_to_abstain() -> None:
    assert check_correctness(ABSTAINED, NOTHING).passed
    assert not check_correctness(GOOD, NOTHING).passed
    assert not check_correctness(REJECTED, NOTHING).passed


def test_all_four_checks_are_reported_by_name() -> None:
    verdicts = run_checks(GOOD, EU_FACT, None)

    assert tuple(verdicts) == METRICS
    assert all(verdict.passed for verdict in verdicts.values())
    assert [v.passed for v in run_checks(ABSTAINED, EU_FACT).values()] == [
        True,
        False,
        False,
        False,
    ]
