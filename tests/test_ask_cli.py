"""`rag-assistant ask`, end to end: offline, and live against local stand-ins.

The live tests use the real Claude and Pinecone SDKs, pointed at the simulators
through the environment variables those SDKs read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.rag import ABSTAIN_MESSAGE, UNSUPPORTED_MESSAGE

runner = CliRunner()
QUESTION = "Within how many days can customers ask for a refund?"
DOCUMENTS = {
    "refund-eu": (
        "eu",
        "current",
        "# Refund policy (European Union)\n\n## Window\n\n"
        "Customers in the European Union can ask for a refund within 14 days of payment.\n",
    ),
    "refund-us": (
        "us",
        "current",
        "# Refund policy (United States)\n\n## Window\n\n"
        "Customers in the United States can ask for a refund within 30 days of payment.\n",
    ),
    "refund-eu-2025": (
        "eu",
        "superseded",
        "# Refund policy (European Union), 2025 version\n\n## Window\n\n"
        "Customers in the European Union could ask for a refund within 7 days of payment.\n",
    ),
    "shipping": (
        "global",
        "current",
        "# Shipping times\n\n## Standard\n\nStandard orders ship within two working days.\n",
    ),
}


@pytest.fixture
def docs(project: Path, repo_root: Path) -> Path:
    """A small knowledge base with regions and one superseded version, plus the real prompt."""
    corpus = project / "data" / "corpus"
    (corpus / "docs").mkdir(parents=True)
    rows = []
    for doc_id, (region, status, text) in DOCUMENTS.items():
        (corpus / "docs" / f"{doc_id}.md").write_text(text, encoding="utf-8")
        rows.append(
            {
                "doc_id": doc_id,
                "path": f"docs/{doc_id}.md",
                "doc_type": "policy",
                "region": region,
                "status": status,
            }
        )
    (corpus / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (project / "prompts").mkdir()
    prompt = (repo_root / "prompts" / "answer.v1.yaml").read_text(encoding="utf-8")
    (project / "prompts" / "answer.v1.yaml").write_text(prompt, encoding="utf-8")
    return corpus


def run(*args: str) -> Any:
    return runner.invoke(app, list(args))


@pytest.fixture
def indexed(docs: Path) -> Path:
    assert run("ingest").exit_code == 0
    return docs


# --------------------------------------------------------------------------- #
# Offline
# --------------------------------------------------------------------------- #


def test_ask_prints_the_answer_its_sources_and_how_it_was_produced(indexed: Path) -> None:
    result = run("ask", QUESTION, "--filter", "region=eu")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == "Filters: region=eu, status=current"
    assert lines[1] == (
        "Customers in the European Union can ask for a refund within 14 days of payment [1]."
    )
    assert "Sources" in lines
    assert "  [1] Refund policy (European Union) > Window" in lines
    source_line = lines[lines.index("  [1] Refund policy (European Union) > Window") + 1]
    assert "data/corpus/docs/refund-eu.md" in source_line
    assert "(refund-eu:" in source_line and "score 0." in source_line
    assert "Retrieved 1 chunks; best score 0." in lines[-1]
    assert "(threshold 0.20)" in lines[-1]
    assert "Model: extractive-v1, prompt v1," in lines[-1]
    assert "input and" in lines[-1] and "output tokens." in lines[-1]


def test_ask_filters_change_the_answer(indexed: Path) -> None:
    european = run("ask", QUESTION, "--filter", "region=eu")
    american = run("ask", QUESTION, "--filter", "region=us")

    assert "within 14 days" in european.output and "30 days" not in european.output
    assert "within 30 days" in american.output and "14 days" not in american.output


def test_ask_leaves_superseded_versions_out_unless_all_versions_is_given(indexed: Path) -> None:
    default = run("ask", QUESTION, "--filter", "region=eu", "--show-context")
    everything = run("ask", QUESTION, "--filter", "region=eu", "--all-versions", "--show-context")

    assert "2025 version" not in default.output
    assert "status=superseded" not in default.output
    assert everything.output.splitlines()[0] == "Filters: region=eu"
    assert "Refund policy (European Union), 2025 version > Window" in everything.output
    assert "status=superseded" in everything.output


def test_ask_top_k_limits_what_is_retrieved(indexed: Path) -> None:
    one = run("ask", QUESTION, "--top-k", "1", "--show-context")
    three = run("ask", QUESTION, "--top-k", "3", "--show-context")

    assert "Retrieved 1 chunks" in one.output
    assert "Retrieved 3 chunks" in three.output
    assert one.output.count("status=current]") == 1
    assert three.output.count("status=current]") == 3


def test_ask_abstains_on_an_unrelated_question_without_calling_the_model(indexed: Path) -> None:
    result = run("ask", "What is the capital of France?")

    assert result.exit_code == 0, result.output
    assert ABSTAIN_MESSAGE in result.output
    assert "Abstained." in result.output
    assert "No model call was made." in result.output
    assert "Model:" not in result.output
    assert "Sources" not in result.output


def test_ask_threshold_option_moves_the_abstention_boundary(indexed: Path) -> None:
    strict = run("ask", QUESTION, "--threshold", "0.99")
    lenient = run("ask", QUESTION, "--threshold", "0.0")

    assert "Abstained." in strict.output
    assert "below the threshold of 0.99" in strict.output
    assert "Abstained." not in lenient.output
    assert "(threshold 0.00)" in lenient.output


def test_ask_threshold_also_comes_from_settings(
    indexed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL__ABSTAIN_THRESHOLD", "0.95")

    assert "below the threshold of 0.95" in run("ask", QUESTION).output


def test_ask_abstains_when_the_documents_do_not_contain_the_answer(indexed: Path) -> None:
    result = run("ask", "Is gift wrapping available?", "--threshold", "0.0")

    assert result.exit_code == 0, result.output
    assert ABSTAIN_MESSAGE in result.output
    assert "do not contain the answer" in result.output
    assert "Model: extractive-v1" in result.output  # the model was called, and declined


def test_ask_json_output_is_the_whole_result(indexed: Path) -> None:
    result = run("ask", QUESTION, "--filter", "region=us", "--json")

    assert result.exit_code == 0, result.output
    record = json.loads(result.output)
    assert record["status"] == "answered"
    assert record["question"] == QUESTION
    assert "within 30 days" in record["text"]
    [citation] = record["citations"]
    assert citation["marker"] == 1
    assert citation["chunk_id"].startswith("refund-us:")
    assert citation["source"] == "data/corpus/docs/refund-us.md"
    assert citation["chunk_id"] == record["retrieved"][0]["chunk_id"]
    assert (record["model"], record["prompt_version"]) == ("extractive-v1", "v1")


@pytest.mark.parametrize(
    "arguments, code, message",
    [
        (["ask", QUESTION, "--filter", "colour=blue"], 2, "Cannot filter on 'colour'"),
        (["ask", QUESTION, "--filter", "region"], 2, "Filters look like field=value"),
        (["ask", "   "], 2, "question is empty"),
        (["ask", QUESTION, "--threshold", "1.5"], 2, "abstain_threshold"),
        (["ask", QUESTION, "--top-k", "0"], 2, "top_k"),
    ],
)
def test_ask_rejects_bad_input_with_a_message(
    indexed: Path, arguments: list[str], code: int, message: str
) -> None:
    result = run(*arguments)

    assert result.exit_code == code
    assert message in result.output
    assert "Traceback" not in result.output


def test_ask_names_a_missing_prompt_version(indexed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_LLM__PROMPT_VERSION", "v7")

    result = run("ask", QUESTION)

    assert result.exit_code == 2
    assert "No answer prompt 'v7'" in result.output


def test_ask_before_ingest_abstains_and_says_nothing_matched(docs: Path) -> None:
    result = run("ask", QUESTION)

    assert result.exit_code == 0
    assert "No chunks matched the filters" in result.output


# --------------------------------------------------------------------------- #
# Live: Claude for answers, Pinecone for embeddings and the index
# --------------------------------------------------------------------------- #


@pytest.fixture
def live(
    docs: Path, monkeypatch: pytest.MonkeyPatch, claude_simulator: Any, pinecone_simulator: Any
) -> tuple[Any, Any]:
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "pinecone")
    monkeypatch.setenv("RAG_VECTOR_STORE__PROVIDER", "pinecone")
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    monkeypatch.setenv("PINECONE_CONTROLLER_HOST", pinecone_simulator.url)  # read by the SDK
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_simulator.url)  # read by the SDK
    monkeypatch.setenv("RAG_RETRIEVAL__ABSTAIN_THRESHOLD", "0.2")  # the stand-in's score scale
    assert run("ingest").exit_code == 0
    return claude_simulator, pinecone_simulator


def test_live_ask_answers_through_claude_with_checked_citations(live: tuple[Any, Any]) -> None:
    claude_simulator, _ = live

    result = run("ask", QUESTION, "--filter", "region=eu")

    assert result.exit_code == 0, result.output
    assert "can ask for a refund within 14 days of payment [1]." in result.output
    assert "  [1] Refund policy (European Union) > Window" in result.output
    assert "Model: claude-haiku-5-5, prompt v1," in result.output
    [(method, path, body)] = claude_simulator.requests
    assert (method, path) == ("POST", "/v1/messages")
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 2000
    assert "INSUFFICIENT_CONTEXT" in body["system"]
    assert len(body["messages"]) == 5
    assert "within 14 days of payment" in body["messages"][-1]["content"]
    assert not {"temperature", "top_p", "top_k"} & set(body)


def test_live_ask_does_not_call_claude_when_retrieval_is_too_weak(live: tuple[Any, Any]) -> None:
    claude_simulator, _ = live

    result = run("ask", "What is the capital of France?")

    assert result.exit_code == 0, result.output
    assert ABSTAIN_MESSAGE in result.output
    assert claude_simulator.requests == []


def test_live_ask_rejects_a_reply_that_cites_something_not_retrieved(
    live: tuple[Any, Any],
) -> None:
    claude_simulator, _ = live
    claude_simulator.replies = [("Refunds are available for 90 days [7].", "end_turn")]

    result = run("ask", QUESTION, "--filter", "region=eu")

    assert result.exit_code == 1
    lines = result.output.splitlines()
    assert lines[1] == UNSUPPORTED_MESSAGE  # shown instead of the model's text
    assert "No sourced answer." in result.output
    assert "it cites [7], which were not among the sources" in result.output
    assert "Rejected reply: Refunds are available for 90 days [7]." in result.output
    assert "Sources" not in lines


def test_live_ask_treats_insufficient_context_from_claude_as_an_abstention(
    live: tuple[Any, Any],
) -> None:
    claude_simulator, _ = live
    claude_simulator.replies = [("INSUFFICIENT_CONTEXT", "end_turn")]

    result = run("ask", QUESTION)

    assert result.exit_code == 0, result.output
    assert ABSTAIN_MESSAGE in result.output
    assert "do not contain the answer" in result.output


def test_live_ask_retries_an_overloaded_service_and_then_answers(live: tuple[Any, Any]) -> None:
    claude_simulator, _ = live
    claude_simulator.failures = [(529, {"retry-after": "0"}, "overloaded_error")]

    result = run("ask", QUESTION, "--filter", "region=us")

    assert result.exit_code == 0, result.output
    assert "within 30 days of payment [1]." in result.output
    assert len(claude_simulator.requests) == 2


def test_live_ask_reports_a_rejected_key_without_showing_it(live: tuple[Any, Any]) -> None:
    claude_simulator, _ = live
    claude_simulator.failures = [(401, {}, "authentication_error")]

    result = run("ask", QUESTION)

    assert result.exit_code == 1
    assert "The Claude API rejected the key" in result.output
    assert "test-claude-key" not in result.output
    assert "Traceback" not in result.output


def test_ask_with_claude_selected_but_no_key_stops_before_any_request(
    docs: Path, monkeypatch: pytest.MonkeyPatch, claude_simulator: Any
) -> None:
    assert run("ingest").exit_code == 0
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_simulator.url)

    result = run("ask", QUESTION)

    assert result.exit_code == 1
    assert "add ANTHROPIC_API_KEY to .env" in result.output
    assert claude_simulator.requests == []
