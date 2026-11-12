"""The 150 question-answer pairs: that the file is what the builder makes, and that it is sound."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.evals.checks import contains_value
from rag_assistant.evals.qa_set import (
    SIZES,
    TOTAL,
    QAPair,
    build_qa_set,
    document_texts,
    load_qa_set,
    reference_sentence,
    render,
)
from rag_assistant.evals.query_set import load_queries

runner = CliRunner()
REPO = Path(__file__).resolve().parents[1]
QA_FILE = REPO / "evals" / "datasets" / "ragas_qa.jsonl"
PROMPT_QUERIES = REPO / "evals" / "datasets" / "prompt_queries.yaml"


@pytest.fixture(scope="module")
def pairs() -> list[QAPair]:
    return load_qa_set(QA_FILE)


@pytest.fixture(scope="module")
def facts() -> list[dict[str, str]]:
    lines = (REPO / "data" / "corpus" / "facts.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture(scope="module")
def texts() -> dict[str, str]:
    return document_texts(REPO / "data" / "corpus", REPO)


def test_the_file_in_the_repository_is_what_the_builder_produces() -> None:
    built = build_qa_set(REPO / "data" / "corpus", REPO, PROMPT_QUERIES)

    assert QA_FILE.read_text(encoding="utf-8") == render(built)


def test_there_are_150_pairs_spread_over_the_kinds_of_document(pairs: list[QAPair]) -> None:
    assert len(pairs) == TOTAL == 150
    assert dict(Counter(pair["doc_type"] for pair in pairs)) == SIZES
    assert [pair["id"] for pair in pairs] == [f"qa-{number:03d}" for number in range(1, 151)]
    assert len({pair["product"] for pair in pairs}) >= 6
    assert {pair["region"] for pair in pairs} == {"global", "apac", "eu", "uk", "us"}


def test_every_pair_has_every_field_filled_in(pairs: list[QAPair]) -> None:
    fields = set(QAPair.__annotations__)
    for pair in pairs:
        assert set(pair) == fields, pair["id"]
        assert all(isinstance(pair[key], str) and pair[key] for key in fields), pair["id"]  # type: ignore[literal-required]
        assert pair["question"].endswith("?"), pair["id"]


def test_each_reference_is_a_sentence_of_the_document_and_states_the_answer(
    pairs: list[QAPair], texts: dict[str, str]
) -> None:
    for pair in pairs:
        assert pair["reference"] in texts[pair["doc_id"]], pair["id"]
        assert contains_value(pair["reference"], pair["reference_value"]), pair["id"]
        assert len(pair["reference"]) <= 300, pair["id"]


def test_each_pair_is_a_fact_of_a_current_document(
    pairs: list[QAPair], facts: list[dict[str, str]]
) -> None:
    by_id = {fact["fact_id"]: fact for fact in facts}
    for pair in pairs:
        fact = by_id[pair["fact_id"]]
        assert fact["status"] == "current", pair["id"]
        assert (fact["question"], fact["answer"], fact["doc_id"]) == (
            pair["question"],
            pair["reference_value"],
            pair["doc_id"],
        )


def test_every_question_has_exactly_one_document_that_answers_it(
    pairs: list[QAPair], facts: list[dict[str, str]]
) -> None:
    asked = Counter(fact["question"] for fact in facts if fact["status"] == "current")

    assert all(asked[pair["question"]] == 1 for pair in pairs)
    assert len({pair["question"] for pair in pairs}) == len(pairs)
    assert len({pair["fact_id"] for pair in pairs}) == len(pairs)


def test_no_fact_is_shared_with_the_prompt_evaluation(pairs: list[QAPair]) -> None:
    """The prompts were written against those 80 queries; these 150 are separate."""
    in_prompt_set = {
        fact["source"]
        for test in load_queries(PROMPT_QUERIES)
        for fact in test["vars"]["expected"].get("facts", [])
    }

    assert len(in_prompt_set) == 80
    assert not in_prompt_set & {pair["fact_id"] for pair in pairs}
    prompt_questions = {test["vars"]["question"] for test in load_queries(PROMPT_QUERIES)}
    assert not prompt_questions & {pair["question"] for pair in pairs}


def test_the_reference_is_the_sentence_closest_to_the_question() -> None:
    document = (
        "Canned replies are included in the Starter plan and higher.\n"
        "The limit depends on your plan: 20 on Starter, 100 on Team.\n"
        "- A workspace can hold 14 days of history."
    )

    assert (
        reference_sentence(
            document, "What is the lowest plan that includes canned replies?", "Starter"
        )
        == "Canned replies are included in the Starter plan and higher."
    )
    assert (
        reference_sentence(document, "How many days of history can a workspace hold?", "14 days")
        == "A workspace can hold 14 days of history."
    )
    assert reference_sentence(document, "What is the price?", "$19") == ""
    assert reference_sentence(document, "Which plan?", "Start") == ""  # not inside a longer word


def test_too_few_facts_of_a_kind_is_an_error_not_a_smaller_set(tmp_path: Path) -> None:
    corpus = tmp_path / "data" / "corpus"
    (corpus / "docs").mkdir(parents=True)
    (corpus / "docs" / "a.md").write_text("# A\n\nThe limit is 5 items.\n", encoding="utf-8")
    row = {"doc_id": "a", "path": "docs/a.md", "doc_type": "how-to", "product": "p",
           "region": "global", "status": "current", "version": "1"}  # fmt: skip
    (corpus / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    fact = {"fact_id": "a#1", "doc_id": "a", "doc_type": "how-to", "product": "p",
            "region": "global", "status": "current", "section": "A",
            "question": "What is the limit?", "answer": "5"}  # fmt: skip
    (corpus / "facts.jsonl").write_text(json.dumps(fact) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="yields 1 usable how-to facts; 32 are needed"):
        build_qa_set(corpus, tmp_path, tmp_path / "none.yaml")


def test_a_damaged_question_file_is_reported_with_the_line(tmp_path: Path) -> None:
    path = tmp_path / "qa.jsonl"
    path.write_text('{"id": "qa-001"}\n{oops\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2: not valid JSON"):
        load_qa_set(path)


def test_the_command_says_when_the_file_is_out_of_date_and_rewrites_it(
    project: Path, repo_root: Path
) -> None:
    import shutil

    shutil.copytree(repo_root / "data" / "corpus", project / "data" / "corpus")
    (project / "evals" / "datasets").mkdir(parents=True)
    shutil.copy(PROMPT_QUERIES, project / "evals" / "datasets" / "prompt_queries.yaml")
    target = project / "evals" / "datasets" / "ragas_qa.jsonl"

    missing = runner.invoke(app, ["eval", "qa"])
    assert missing.exit_code == 1 and "does not match the builder" in missing.output

    written = runner.invoke(app, ["eval", "qa", "--write"])
    assert written.exit_code == 0, written.output
    assert "Wrote 150 question-answer pairs to evals/datasets/ragas_qa.jsonl" in written.output
    assert target.read_text(encoding="utf-8") == QA_FILE.read_text(encoding="utf-8")

    fine = runner.invoke(app, ["eval", "qa"])
    assert fine.exit_code == 0 and "is up to date: 150 pairs (32 how-to, " in fine.output

    target.write_text(target.read_text(encoding="utf-8").replace("qa-001", "qa-999"), "utf-8")
    assert runner.invoke(app, ["eval", "qa"]).exit_code == 1
