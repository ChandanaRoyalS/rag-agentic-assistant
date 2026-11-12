"""`rag-assistant ingest` and `rag-assistant search`, end to end.

The offline path uses the defaults. The live path uses the real OpenAI and
Pinecone SDKs, pointed at local stand-ins through the environment variables
those SDKs read, so the commands run exactly the code a real run would.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app

runner = CliRunner()
RETURNS = (
    "# Returns\n\n## Window\n\nReturn items within 30 days of delivery.\n\n"
    "## Method\n\nUse the prepaid label in the box.\n"
)


@pytest.fixture
def docs(project: Path) -> Path:
    corpus = project / "data" / "corpus"
    corpus.mkdir(parents=True)
    (corpus / "returns.md").write_text(RETURNS, encoding="utf-8")
    (corpus / "hours.txt").write_text(
        "Hours\n=====\n\nOpen 9 to 5 on weekdays.\n", encoding="utf-8"
    )
    (corpus / "billing.md").write_text(
        "# Billing\n\nInvoices are sent on the first day of each month.\n", encoding="utf-8"
    )
    return corpus


def run(*args: str) -> Any:
    return runner.invoke(app, list(args))


def index_file(project: Path) -> Path:
    return project / "data" / "index" / "support-kb" / "default.jsonl"


# --------------------------------------------------------------------------- #
# Offline
# --------------------------------------------------------------------------- #


def test_ingest_builds_the_index_and_reports_what_it_did(docs: Path, project: Path) -> None:
    result = run("ingest")

    assert result.exit_code == 0, result.output
    assert "Embeddings  : mock (hashing-v1, 512 values per vector)" in result.output
    assert "Vector store: local (data/index/support-kb/default.jsonl), cosine similarity" in (
        result.output
    )
    assert "new       : 3 chunks to embed and add" in result.output
    assert "unchanged : 0 chunks" in result.output
    assert "offline, no requests" in result.output
    assert "Embedded 3 chunks offline." in result.output
    assert "Wrote 3 chunks, deleted 0." in result.output
    assert "Index now holds 3 chunks; the corpus has 3." in result.output
    assert index_file(project).is_file()
    assert (project / "data" / "processed" / "chunks.jsonl").is_file()


def test_ingest_again_embeds_nothing_and_leaves_the_index_file_untouched(
    docs: Path, project: Path
) -> None:
    assert run("ingest").exit_code == 0
    before = (index_file(project).stat().st_mtime_ns, index_file(project).read_bytes())

    result = run("ingest")

    assert result.exit_code == 0, result.output
    assert "new       : 0 chunks" in result.output
    assert "unchanged : 3 chunks left as they are" in result.output
    assert "to embed  : 0 chunks, about 0 tokens" in result.output
    assert "Index is up to date: nothing embedded, nothing written." in result.output
    assert (index_file(project).stat().st_mtime_ns, index_file(project).read_bytes()) == before


def test_ingest_dry_run_shows_the_plan_and_token_count_and_writes_nothing(
    docs: Path, project: Path
) -> None:
    result = run("ingest", "--dry-run")

    assert result.exit_code == 0, result.output
    assert "new       : 3 chunks to embed and add" in result.output
    assert "to embed  : 3 chunks, about 4" in result.output  # forty-odd estimated tokens
    assert "tokens (estimated)" in result.output
    assert "Dry run: nothing was embedded, written or deleted." in result.output
    assert not (project / "data" / "index").exists()
    assert not (project / "data" / "processed").exists()


def test_ingest_after_an_edit_a_removal_and_an_addition(docs: Path, project: Path) -> None:
    assert run("ingest").exit_code == 0
    (docs / "returns.md").write_text(RETURNS.replace("30 days", "60 days"), encoding="utf-8")
    (docs / "hours.txt").unlink()
    (docs / "faq.md").write_text("# FAQ\n\nYes, gift wrapping is free.\n", encoding="utf-8")

    plan = run("ingest", "--dry-run")
    result = run("ingest")

    for output in (plan.output, result.output):
        assert "new       : 2 chunks to embed and add" in output  # edited returns, new FAQ
        assert "unchanged : 1 chunks left as they are" in output  # billing
        assert "removed   : 2 chunks to delete from the index" in output  # old returns, hours
    assert "Wrote 2 chunks, deleted 2." in result.output
    assert "Index now holds 3 chunks; the corpus has 3." in result.output
    found = run("search", "return items within days of delivery", "--top-k", "3")
    assert "60 days" in found.output
    assert "30 days" not in found.output
    assert "hours" not in found.output


def test_changing_the_vector_length_needs_a_rebuild(
    docs: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run("ingest").exit_code == 0
    monkeypatch.setenv("RAG_EMBEDDING__DIMENSIONS", "64")

    refused = run("ingest")
    dry = run("ingest", "--rebuild", "--dry-run")
    rebuilt = run("ingest", "--rebuild")

    assert refused.exit_code == 1
    assert "holds vectors of length 512" in refused.output
    assert "--rebuild" in refused.output
    assert "Traceback" not in refused.output
    assert dry.exit_code == 0, dry.output
    assert "rebuild   : every chunk now in this namespace is deleted first" in dry.output
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "new       : 3 chunks to embed and add" in rebuilt.output
    assert "Index now holds 3 chunks; the corpus has 3." in rebuilt.output
    assert run("search", "invoices").exit_code == 0


def test_rebuild_dry_run_deletes_nothing(docs: Path, project: Path) -> None:
    assert run("ingest").exit_code == 0
    before = index_file(project).read_bytes()

    result = run("ingest", "--rebuild", "--dry-run")

    assert result.exit_code == 0, result.output
    assert index_file(project).read_bytes() == before


def test_ingest_with_a_live_provider_but_no_key_stops_before_doing_anything(
    docs: Path, project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", "openai")
    monkeypatch.setenv("RAG_VECTOR_STORE__PROVIDER", "pinecone")

    result = run("ingest")

    assert result.exit_code == 1
    assert "add OPENAI_API_KEY, PINECONE_API_KEY to .env" in result.output
    assert not (project / "data" / "index").exists()


def test_ingest_stops_cleanly_when_there_is_nothing_to_ingest(project: Path) -> None:
    (project / "data" / "corpus").mkdir(parents=True)

    result = run("ingest")

    assert result.exit_code == 1
    assert "No chunks were produced" in result.output
    assert not (project / "data" / "index").exists()


def test_search_lists_the_closest_chunks_with_scores_and_labels(docs: Path) -> None:
    assert run("ingest").exit_code == 0

    result = run("search", "when are invoices sent", "--top-k", "2")

    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[0] == "Filters: status=current"
    lines = result.output.splitlines()[1:]
    assert lines[0].startswith("1. 0.")
    assert "billing:" in lines[0]
    assert "[doc_type=document region=global status=current]" in lines[0]
    assert lines[1].strip() == "Billing"
    assert "Invoices are sent on the first day of each month." in lines[2]
    assert sum(1 for line in lines if line[:2] in {"1.", "2.", "3."}) == 2


def test_search_filters_by_metadata(docs: Path) -> None:
    assert run("ingest").exit_code == 0

    only = run("search", "when are invoices sent", "--filter", "doc_id=returns,hours")
    none = run("search", "when are invoices sent", "--filter", "region=eu")

    assert only.exit_code == 0, only.output
    assert "Filters: doc_id=returns,hours, status=current" in only.output
    assert "billing:" not in only.output
    assert none.exit_code == 1
    assert "No chunks found" in none.output


def test_search_uses_retrieval_settings_when_no_options_are_given(
    docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run("ingest").exit_code == 0
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "1")
    monkeypatch.setenv("RAG_RETRIEVAL__FILTERS", '{"doc_id": "hours"}')

    result = run("search", "invoices")

    assert result.exit_code == 0, result.output
    assert "Filters: doc_id=hours" in result.output
    assert "hours:" in next(line for line in result.output.splitlines() if line[:1].isdigit())


@pytest.mark.parametrize(
    "option, problem",
    [
        ("colour=blue", "Cannot filter on 'colour'"),
        ("region", "Filters look like field=value"),
        ("=eu", "Filters look like field=value"),
    ],
)
def test_search_rejects_filters_it_cannot_apply(docs: Path, option: str, problem: str) -> None:
    assert run("ingest").exit_code == 0

    result = run("search", "anything", "--filter", option)

    assert result.exit_code == 2
    assert problem in result.output


def test_search_before_ingest_says_what_to_do(docs: Path) -> None:
    result = run("search", "anything")

    assert result.exit_code == 1
    assert "run `rag-assistant ingest` first" in result.output


# --------------------------------------------------------------------------- #
# Live providers, with the real SDKs talking to local stand-ins
# --------------------------------------------------------------------------- #


class Live:
    """A live configuration under test: Pinecone for the index, and one embedding provider."""

    def __init__(self, provider: str, openai_simulator: Any, pinecone_simulator: Any) -> None:
        self.provider = provider
        self.openai = openai_simulator
        self.pinecone = pinecone_simulator

    @property
    def embedding_line(self) -> str:
        if self.provider == "pinecone":
            return "Embeddings  : pinecone (llama-text-embed-v2, 1024 values per vector)"
        return "Embeddings  : openai (text-embedding-3-small, 1536 values per vector)"

    def embedding_requests(self) -> int:
        if self.provider == "pinecone":
            return len(self.pinecone.calls("/embed"))
        return len(self.openai.calls("/embeddings"))

    def fail_next_embedding(self, status: int, code: str = "", **headers: str) -> None:
        if self.provider == "pinecone":
            self.pinecone.embed_failures = [(status, headers)]
        else:
            self.openai.failures = [(status, headers, code)]


@pytest.fixture(params=["pinecone", "openai"])
def live(
    request: pytest.FixtureRequest,
    docs: Path,
    monkeypatch: pytest.MonkeyPatch,
    openai_simulator: Any,
    pinecone_simulator: Any,
) -> Live:
    monkeypatch.setenv("RAG_EMBEDDING__PROVIDER", request.param)
    monkeypatch.setenv("RAG_VECTOR_STORE__PROVIDER", "pinecone")
    monkeypatch.setenv("PINECONE_API_KEY", "test-pinecone-key")
    monkeypatch.setenv("PINECONE_CONTROLLER_HOST", pinecone_simulator.url)  # read by Pinecone's SDK
    if request.param == "openai":
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
        monkeypatch.setenv("OPENAI_BASE_URL", openai_simulator.base_url)  # read by OpenAI's SDK
    return Live(request.param, openai_simulator, pinecone_simulator)


def test_live_doctor_asks_only_for_the_keys_the_selected_providers_need(live: Live) -> None:
    result = run("doctor")

    assert result.exit_code == 0, result.output
    assert "PINECONE_API_KEY found" in result.output
    assert ("OPENAI_API_KEY" in result.output) == (live.provider == "openai")


def test_live_dry_run_sends_no_text_and_creates_no_index(live: Live) -> None:
    result = run("ingest", "--dry-run")

    assert result.exit_code == 0, result.output
    assert live.embedding_line in result.output
    assert "Vector store: pinecone (index support-kb, namespace default)" in result.output
    assert "to embed  : 3 chunks" in result.output
    assert "in 1 requests" in result.output
    assert live.embedding_requests() == 0
    assert live.pinecone.indexes == {}
    assert all(method == "GET" for method, _, _ in live.pinecone.requests)


def test_live_ingest_then_rerun_then_search(live: Live) -> None:
    first = run("ingest")

    assert first.exit_code == 0, first.output
    assert "Embedded 3 chunks in 1 requests; the provider counted" in first.output
    assert "the estimate was 1.00 times that" in first.output  # the stand-ins count the same way
    assert "Index now holds 3 chunks; the corpus has 3." in first.output
    assert live.embedding_requests() == 1
    assert len(live.pinecone.documents["default"]) == 3
    [index] = live.pinecone.calls("/indexes")
    expected = 1024 if live.provider == "pinecone" else 1536
    assert index["schema"]["fields"]["embedding"]["dimension"] == expected
    seen = len(live.pinecone.requests)

    second = run("ingest")

    assert second.exit_code == 0, second.output
    assert "Index is up to date: nothing embedded, nothing written." in second.output
    assert "to embed  : 0 chunks, about 0 tokens (estimated), no requests" in second.output
    assert "offline" not in second.output
    assert live.embedding_requests() == 1  # zero embedding calls
    later = [path for _, path, _ in live.pinecone.requests[seen:]]
    assert not any(path.endswith(("/upsert", "/delete", "/indexes")) for path in later)  # no writes

    found = run("search", "when are invoices sent", "--top-k", "1")

    assert found.exit_code == 0, found.output
    assert "billing:" in found.output
    assert live.embedding_requests() == 2  # only the query was embedded
    if live.provider == "pinecone":
        assert live.pinecone.calls("/embed")[-1]["parameters"]["input_type"] == "query"


def test_live_ingest_reports_a_rejected_key_without_a_traceback(live: Live) -> None:
    live.pinecone.reject_api_key = True

    result = run("ingest")

    assert result.exit_code == 1
    assert "Pinecone rejected the API key" in result.output
    assert "test-pinecone-key" not in result.output
    assert "Traceback" not in result.output
    assert live.embedding_requests() == 0  # nothing was sent for embedding


def test_live_ingest_reports_an_embedding_failure_and_stores_nothing(live: Live) -> None:
    live.fail_next_embedding(400 if live.provider == "pinecone" else 429, "insufficient_quota")

    result = run("ingest")

    assert result.exit_code == 1
    expected = "refused the embedding request" if live.provider == "pinecone" else "quota"
    assert expected in result.output
    assert "Traceback" not in result.output
    assert live.pinecone.documents.get("default", {}) == {}


def test_live_ingest_retries_a_rate_limit_itself_and_reports_the_retry(live: Live) -> None:
    """The SDKs' own retries are off, so every attempt is counted and shown."""
    live.fail_next_embedding(429, "rate_limit_exceeded", **{"retry-after": "0"})

    result = run("ingest")

    assert result.exit_code == 0, result.output
    assert "Embedded 3 chunks in 2 requests" in result.output
    assert "; 1 retries." in result.output
    assert live.embedding_requests() == 2
    assert len(live.pinecone.documents["default"]) == 3
