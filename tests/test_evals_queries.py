"""The 80-query set: that the file is what the builder makes, and that it is sound."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.evals.checks import contains_value
from rag_assistant.evals.query_set import (
    SIZES,
    UNANSWERABLE,
    UNANSWERABLE_MARKERS,
    accepted_spellings,
    build_queries,
    load_queries,
    render,
)

runner = CliRunner()


@pytest.fixture(scope="module")
def corpus(repo_root_module: Path) -> Path:
    return repo_root_module / "data" / "corpus"


@pytest.fixture(scope="module")
def repo_root_module() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def queries(repo_root_module: Path) -> list[dict[str, Any]]:
    return load_queries(repo_root_module / "evals" / "datasets" / "prompt_queries.yaml")


@pytest.fixture(scope="module")
def documents(corpus: Path) -> dict[str, dict[str, Any]]:
    """Every corpus document: its manifest entry plus its text with markup removed."""
    loaded = {}
    for line in (corpus / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        raw = (corpus / entry["path"]).read_text(encoding="utf-8")
        entry["text"] = re.sub(r"<[^>]+>", " ", raw).replace("&euro;", "€").replace("&pound;", "£")
        loaded[entry["doc_id"]] = entry
    return loaded


def test_the_file_in_the_repository_is_what_the_builder_produces(
    corpus: Path, repo_root_module: Path
) -> None:
    built = render(build_queries(corpus))

    on_disk = (repo_root_module / "evals" / "datasets" / "prompt_queries.yaml").read_text("utf-8")
    assert on_disk == built
    assert render(build_queries(corpus)) == built  # and building is repeatable


def test_there_are_eighty_queries_of_four_kinds(queries: list[dict[str, Any]]) -> None:
    counts = Counter(query["metadata"]["category"] for query in queries)

    assert len(queries) == 80 == sum(SIZES.values())
    assert dict(counts) == SIZES
    identifiers = [query["metadata"]["id"] for query in queries]
    assert len(set(identifiers)) == 80
    questions = [(q["vars"]["question"], json.dumps(q["vars"]["filters"])) for q in queries]
    assert len(set(questions)) == 80
    assert all(
        q["description"] == f"{q['metadata']['id']} {q['vars']['question']}" for q in queries
    )


def test_every_query_has_the_shape_promptfoo_and_the_checks_expect(
    queries: list[dict[str, Any]],
) -> None:
    for query in queries:
        variables = query["vars"]
        assert set(query) == {"description", "vars", "metadata"}
        assert set(variables) == {"question", "filters", "expected"}
        assert variables["question"].endswith("?") and isinstance(variables["filters"], dict)
        expected = variables["expected"]
        if query["metadata"]["category"] == "unanswerable":
            assert expected == {"answer": False}
            continue
        assert expected["answer"] is True
        wanted = 2 if query["metadata"]["category"] == "multi-source" else 1
        assert len(expected["facts"]) == wanted
        for fact in expected["facts"]:
            assert fact["accept"] and fact["source"]
            assert fact.get("region", "eu") in {"apac", "eu", "uk", "us"}


def test_every_expected_fact_is_stated_by_the_document_it_was_taken_from(
    queries: list[dict[str, Any]], documents: dict[str, dict[str, Any]]
) -> None:
    checked = 0
    for query in queries:
        for fact in query["vars"]["expected"].get("facts", []):
            document = documents[fact["source"].split("#")[0]]
            assert contains_value(document["text"], fact["accept"][0]), (query["metadata"]["id"],)
            if "region" in fact:
                assert document["region"] == fact["region"]
            checked += 1
    assert checked == 40 + 2 * 14 + 12


def test_a_filter_query_names_a_filter_its_source_document_satisfies(
    queries: list[dict[str, Any]], documents: dict[str, dict[str, Any]]
) -> None:
    filtered = [q for q in queries if q["metadata"]["category"] == "filter-specific"]

    statuses = Counter(q["vars"]["filters"]["status"] for q in filtered)
    assert statuses == {"current": 8, "superseded": 4}
    assert Counter(q["vars"]["filters"]["region"] for q in filtered) == dict.fromkeys(
        ("apac", "eu", "uk", "us"), 3
    )
    for query in filtered:
        (fact,) = query["vars"]["expected"]["facts"]
        document = documents[fact["source"].split("#")[0]]
        for key, value in query["vars"]["filters"].items():
            assert document[key] == value
        assert fact["region"] == query["vars"]["filters"]["region"]
    assert all(q["vars"]["filters"] == {} for q in queries if q not in filtered)


def test_a_question_with_a_region_filter_does_not_name_the_region_itself(
    queries: list[dict[str, Any]],
) -> None:
    current = [
        q
        for q in queries
        if q["metadata"]["category"] == "filter-specific"
        and q["vars"]["filters"]["status"] == "current"
    ]

    for query in current:
        assert not re.search(
            r"European Union|United Kingdom|United States|Asia-Pacific", query["vars"]["question"]
        )
    earlier = [q for q in queries if q["vars"]["filters"].get("status") == "superseded"]
    assert all(
        q["vars"]["question"].startswith("In the 2025 version of the policy, ") for q in earlier
    )


def test_the_two_parts_of_a_multi_source_query_come_from_different_documents(
    queries: list[dict[str, Any]],
) -> None:
    multi = [q for q in queries if q["metadata"]["category"] == "multi-source"]

    regional = 0
    for query in multi:
        first, second = query["vars"]["expected"]["facts"]
        assert first["source"].split("#")[0] != second["source"].split("#")[0]
        assert " Also, " in query["vars"]["question"]
        if "region" in first:
            assert first["region"] != second["region"]
            assert first["accept"][0] != second["accept"][0]
            regional += 1
    assert regional == 7


def test_a_single_fact_question_has_one_right_answer_among_current_documents(
    queries: list[dict[str, Any]], corpus: Path
) -> None:
    answers: dict[str, set[str]] = {}
    for line in (corpus / "facts.jsonl").read_text(encoding="utf-8").splitlines():
        fact = json.loads(line)
        if fact["status"] == "current":
            answers.setdefault(fact["question"], set()).add(fact["answer"])

    for query in queries:
        if query["metadata"]["category"] == "answerable":
            assert len(answers[query["vars"]["question"]]) == 1, query["metadata"]["id"]


def test_no_fact_is_used_twice(queries: list[dict[str, Any]]) -> None:
    sources = [
        fact["source"] for query in queries for fact in query["vars"]["expected"].get("facts", [])
    ]

    repeated = {source for source in sources if sources.count(source) > 1}
    # The four "every region says the same" filter queries may share a fact with nothing else.
    assert not repeated


def test_nothing_in_the_corpus_mentions_what_the_unanswerable_questions_ask_about(
    queries: list[dict[str, Any]], documents: dict[str, dict[str, Any]]
) -> None:
    asked = [q["vars"]["question"] for q in queries if q["metadata"]["category"] == "unanswerable"]
    assert asked == list(UNANSWERABLE) and len(UNANSWERABLE_MARKERS) == len(UNANSWERABLE)

    for question, marker in zip(UNANSWERABLE, UNANSWERABLE_MARKERS, strict=True):
        assert marker in question.lower(), question  # the marker is what the question turns on
        holders = [d["doc_id"] for d in documents.values() if marker in d["text"].lower()]
        assert not holders, (marker, holders[:3])


@pytest.mark.parametrize(
    ("answer", "spellings"),
    [
        ("14 days", ["14 days", "fourteen days", "14-day", "fourteen-day"]),
        (
            "7 business days",
            ["7 business days", "seven business days", "7-business-day", "seven-business-day"],
        ),
        ("5 times", ["5 times", "five times"]),
        ("45 seconds", ["45 seconds", "45-second"]),
        ("6,000", ["6,000"]),
        ("DSK-4204", ["DSK-4204"]),
        ("Starter", ["Starter"]),
        ("A$29", ["A$29"]),
        ("99.9%", ["99.9%"]),
        ("Monday to Friday, 08:00 to 18:00 UK time", []),
        ("2026-08-05", []),
        ("at least 12 months", []),
        ("Billing admin", []),
    ],
)
def test_only_short_exact_answers_are_used_and_their_spellings_are_listed(
    answer: str, spellings: list[str]
) -> None:
    assert accepted_spellings(answer) == spellings


def test_the_command_says_when_the_file_is_out_of_date_and_rewrites_it(
    project: Path, repo_root_module: Path
) -> None:
    import shutil

    shutil.copytree(repo_root_module / "data" / "corpus", project / "data" / "corpus")
    target = project / "evals" / "datasets" / "prompt_queries.yaml"

    missing = runner.invoke(app, ["eval", "queries"])
    assert missing.exit_code == 1 and "does not match the builder" in missing.output

    written = runner.invoke(app, ["eval", "queries", "--write"])
    assert written.exit_code == 0 and "Wrote 80 queries" in written.output
    assert target.read_text("utf-8") == render(build_queries(project / "data" / "corpus"))
    assert "is up to date: 80 queries" in runner.invoke(app, ["eval", "queries"]).output

    target.write_text(target.read_text("utf-8").replace("14 days", "15 days", 1), "utf-8")
    assert runner.invoke(app, ["eval", "queries"]).exit_code == 1
