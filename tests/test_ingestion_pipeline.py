"""The ingestion pipeline end to end: the sample corpus, your own folders, and the CLI."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.ingestion import IngestResult, ManifestError, build_chunks, write_outputs
from rag_assistant.ingestion.chunking import TOKENIZER, count_tokens
from rag_assistant.ingestion.cleaning import normalize_text

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS = REPO_ROOT / "data" / "corpus"
# Characters that cleaning replaces or removes, built from code points so none hides here.
NORMALIZED_AWAY = "".join(
    chr(code) for code in (0x00A0, 0x00AD, 0x200B, 0x2018, 0x2019, 0x201C, 0x201D, 0xFEFF)
)


def _rows(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _ingest(size: int, overlap: int) -> IngestResult:
    return build_chunks(CORPUS, root=REPO_ROOT, chunk_size=size, chunk_overlap=overlap)


@pytest.fixture(scope="module")
def default_run() -> IngestResult:
    settings = load_config(root=REPO_ROOT, env={}, read_dotenv=False).settings.ingestion
    return _ingest(settings.chunk_size, settings.chunk_overlap)


@pytest.fixture(scope="module")
def small_run() -> IngestResult:
    return _ingest(60, 15)


# --------------------------------------------------------------------------- #
# The sample corpus
# --------------------------------------------------------------------------- #


def test_every_corpus_document_is_ingested_and_nothing_is_skipped(
    default_run: IngestResult,
) -> None:
    manifest = _rows(CORPUS / "manifest.jsonl")
    report = default_run.report

    assert report["documents"] == len(manifest) >= 400
    assert report["skipped"] == []
    assert report["documents_by_type"] == dict(
        sorted(Counter(r["doc_type"] for r in manifest).items())
    )
    assert {c.doc_id for c in default_run.chunks} == {r["doc_id"] for r in manifest}
    assert report["chunks"] == len(default_run.chunks)


@pytest.mark.parametrize("run", ["default_run", "small_run"])
def test_corpus_chunks_are_labeled_unique_and_within_the_limit(
    run: str, request: pytest.FixtureRequest
) -> None:
    result: IngestResult = request.getfixturevalue(run)
    manifest = {r["doc_id"]: r for r in _rows(CORPUS / "manifest.jsonl")}
    limit = result.report["settings"]["chunk_size"]  # type: ignore[index]

    assert len({c.chunk_id for c in result.chunks}) == len(result.chunks)
    position: Counter[str] = Counter()
    for chunk in result.chunks:
        row = manifest[chunk.doc_id]
        assert chunk.source == f"data/corpus/{row['path']}"
        assert (REPO_ROOT / chunk.source).is_file()
        for field in ("title", "doc_type", "product", "region", "status", "version", "updated"):
            assert getattr(chunk, field) == row[field], (chunk.chunk_id, field)
        assert chunk.section == (chunk.sections[0] if chunk.sections else "")
        assert chunk.chunk_index == position[chunk.doc_id]
        position[chunk.doc_id] += 1
        assert 0 < chunk.token_count == count_tokens(chunk.text) <= limit
        assert chunk.text == chunk.text.strip()
        if chunk.parts > 1:  # part of one long section: it holds that section only
            assert len(chunk.sections) <= 1, chunk.chunk_id


@pytest.mark.parametrize("run", ["default_run", "small_run"])
def test_corpus_chunks_contain_no_markup_or_page_furniture(
    run: str, request: pytest.FixtureRequest
) -> None:
    result: IngestResult = request.getfixturevalue(run)
    noise = re.compile(
        r"</?[a-z][a-z0-9]*[\s>/]"  # HTML tags
        r"|&[a-z]+;|&#\d+;"  # HTML entities
        r"|\*\*|__|^#{1,6} |^\|.*\|$|\]\(http"  # Markdown syntax
        r"|^---$|^={3,}$|^-{3,}$"  # rules, front matter fences, underlines
        r"|^(doc_id|doc_type|title|last_reviewed): "  # front matter keys
        r"|Was this (article|page) helpful|All rights reserved|We use cookies"
        r"|Last updated|Page \d+ of \d+|HELP CENTER|Exported from|End of document"
        r"|window\.|function\s*\(|\{\s*[a-z-]+\s*:"  # script and style bodies
        + f"|[{NORMALIZED_AWAY}]"
        + r"|[ \t]{2,}|\t",
        re.MULTILINE,
    )

    for chunk in result.chunks:
        found = noise.search(chunk.text) or noise.search(chunk.title)
        assert found is None, (chunk.chunk_id, found.group(0))
        assert chunk.text == "\n".join(normalize_text(line) for line in chunk.text.split("\n")), (
            chunk.chunk_id
        )


@pytest.mark.parametrize("run", ["default_run", "small_run"])
def test_every_ground_truth_fact_survives_in_a_chunk_of_its_section(
    run: str, request: pytest.FixtureRequest
) -> None:
    """Cleaning and chunking must not lose or relocate the facts the evaluations rely on."""
    result: IngestResult = request.getfixturevalue(run)
    by_document: dict[str, list[tuple[set[str], str]]] = {}
    for chunk in result.chunks:
        by_document.setdefault(chunk.doc_id, []).append(
            ({name.lower() for name in chunk.sections}, chunk.text)
        )
    facts = _rows(CORPUS / "facts.jsonl")
    assert len(facts) >= 600

    missing = [
        fact["fact_id"]
        for fact in facts
        if not any(
            fact["section"].lower() in sections and normalize_text(fact["answer"]) in text
            for sections, text in by_document[fact["doc_id"]]
        )
    ]
    assert missing == []


def test_smaller_chunks_split_sections_and_larger_chunks_do_not(
    default_run: IngestResult, small_run: IngestResult
) -> None:
    assert small_run.report["chunks"] > default_run.report["chunks"]  # type: ignore[operator]
    assert small_run.report["sections_split_into_several_chunks"] > 0  # type: ignore[operator]
    assert small_run.report["sections"] == default_run.report["sections"]


def test_rerunning_on_unchanged_input_writes_identical_bytes(
    default_run: IngestResult, tmp_path: Path
) -> None:
    again = _ingest(
        default_run.report["settings"]["chunk_size"],  # type: ignore[index]
        default_run.report["settings"]["chunk_overlap"],  # type: ignore[index]
    )
    first = write_outputs(default_run, tmp_path / "a")
    second = write_outputs(again, tmp_path / "b")

    assert [c.chunk_id for c in again.chunks] == [c.chunk_id for c in default_run.chunks]
    for one, two in zip(first, second, strict=True):
        assert one.read_bytes() == two.read_bytes()
    lines = first[0].read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(default_run.chunks)
    assert json.loads(lines[0]) == default_run.chunks[0].to_json()


def test_the_report_describes_the_run(default_run: IngestResult) -> None:
    report = default_run.report
    tokens: dict[str, object] = report["tokens_per_chunk"]  # type: ignore[assignment]

    assert report["source"] == "data/corpus"
    assert report["settings"] == {"chunk_size": 400, "chunk_overlap": 60, "tokenizer": TOKENIZER}
    assert report["documents_by_format"] == {"html": 114, "md": 221, "txt": 77}
    assert sum(report["chunks_by_type"].values()) == report["chunks"]  # type: ignore[attr-defined]
    assert tokens["total"] == sum(c.token_count for c in default_run.chunks)
    assert tokens["min"] <= tokens["median"] <= tokens["p95"] <= tokens["max"]  # type: ignore[operator]
    assert sum(tokens["histogram"].values()) == report["chunks"]  # type: ignore[attr-defined]
    assert report["boilerplate_blocks_removed"] > 0  # type: ignore[operator]
    json.dumps(report)  # serializable as is


# --------------------------------------------------------------------------- #
# A folder of your own documents (no manifest)
# --------------------------------------------------------------------------- #


@pytest.fixture
def own_docs(tmp_path: Path) -> Path:
    folder = tmp_path / "private"
    (folder / "Team Handbook").mkdir(parents=True)
    (folder / ".obsidian").mkdir()
    files = {
        "Team Handbook/Leave Policy.md": (
            "# Leave policy\n\n## Annual leave\n\nStaff get 25 days.\n"
        ),
        "returns.html": "<h1>Returns</h1><h2>Window</h2><p>Return items within 30 days.</p>",
        "notes.txt": "Shipping notes\n==============\n\nOrders ship in 2 days.\n",
        "notes.md": "Untitled jottings without a heading.\n",
        "blank.md": "\n\n",
        "only-furniture.txt": "Last updated: 2026-01-01\n\nPage 1 of 1\n",
        "slides.pdf": "%PDF-1.7",
        "README": "no extension",
        ".hidden.md": "# Hidden\n\nNot ingested.\n",
        ".obsidian/workspace.md": "# Tool state\n\nNot ingested.\n",
    }
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    (folder / "latin1.txt").write_bytes("Café menu\n".encode("latin-1"))
    return folder


def test_a_plain_folder_is_ingested_with_ids_and_titles_from_the_files(own_docs: Path) -> None:
    result = build_chunks(own_docs, root=own_docs.parent, chunk_size=400, chunk_overlap=60)

    found = {c.doc_id: c for c in result.chunks}
    assert sorted(found) == ["notes", "notes-txt", "returns", "team-handbook-leave-policy"]
    leave = found["team-handbook-leave-policy"]
    assert leave.title == "Leave policy"
    assert leave.source == "private/Team Handbook/Leave Policy.md"
    assert leave.sections == ["Annual leave"]
    assert leave.text == "Annual leave\nStaff get 25 days."
    assert (leave.doc_type, leave.product, leave.region, leave.status) == (
        "document",
        "",
        "global",
        "current",
    )
    assert found["returns"].title == "Returns"
    assert found["notes-txt"].title == "Shipping notes"
    assert found["notes"].title == "notes"  # no heading in the file: the file name
    assert found["notes"].sections == []


def test_files_that_cannot_be_ingested_are_reported_with_a_reason(own_docs: Path) -> None:
    result = build_chunks(own_docs, root=own_docs.parent, chunk_size=400, chunk_overlap=60)

    skipped = {item["source"]: item["reason"] for item in result.report["skipped"]}  # type: ignore[attr-defined]
    assert skipped == {
        "private/README": "unsupported file type (none)",
        "private/slides.pdf": "unsupported file type .pdf",
        "private/latin1.txt": "not valid UTF-8 text",
        "private/blank.md": "no content left after cleaning",
        "private/only-furniture.txt": "no content left after cleaning",
    }
    assert result.report["documents"] == 4
    assert not any("hidden" in c.source or "obsidian" in c.source for c in result.chunks)


def test_a_source_outside_the_project_is_recorded_by_absolute_path(
    own_docs: Path, tmp_path: Path
) -> None:
    elsewhere = tmp_path / "project"
    elsewhere.mkdir()

    result = build_chunks(own_docs, root=elsewhere, chunk_size=400, chunk_overlap=60)

    assert all(Path(c.source).is_absolute() for c in result.chunks)


def test_manifest_entries_that_cannot_be_read_are_skipped_with_a_reason(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("# A\n\nKept.\n", encoding="utf-8")
    (tmp_path / "docs" / "c.pdf").write_text("%PDF", encoding="utf-8")
    (tmp_path / "docs" / "unlisted.md").write_text(
        "# U\n\nNot in the manifest.\n", encoding="utf-8"
    )
    rows = [
        {"doc_id": "a", "title": "Title from the manifest", "doc_type": "faq", "path": "docs/a.md"},
        {"doc_id": "b", "title": "B", "path": "docs/b.md"},
        {"doc_id": "c", "title": "C", "path": "docs/c.pdf"},
    ]
    (tmp_path / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    result = build_chunks(tmp_path, root=tmp_path, chunk_size=400, chunk_overlap=60)

    [chunk] = result.chunks
    assert (chunk.doc_id, chunk.title, chunk.doc_type) == ("a", "Title from the manifest", "faq")
    assert result.report["skipped"] == [
        {"source": "docs/b.md", "reason": "listed in the manifest but the file is missing"},
        {"source": "docs/c.pdf", "reason": "unsupported file type .pdf"},
    ]


@pytest.mark.parametrize(
    "manifest, problem",
    [
        ('{"doc_id": "a", "path": "a.md"}\n{not json}\n', "line 2: not valid JSON"),
        ('{"doc_id": "a"}\n', 'line 1: needs "doc_id" and "path" as text'),
        ('{"doc_id": 7, "path": "a.md"}\n', 'line 1: needs "doc_id" and "path" as text'),
        ('["a", "a.md"]\n', 'line 1: needs "doc_id" and "path" as text'),
        (
            '{"doc_id": "a", "path": "a.md"}\n\n{"doc_id": "a", "path": "b.md"}\n',
            'line 3: doc_id "a" is listed twice',
        ),
    ],
)
def test_a_malformed_manifest_is_rejected_with_the_line_number(
    tmp_path: Path, manifest: str, problem: str
) -> None:
    (tmp_path / "a.md").write_text("# A\n\nText.\n", encoding="utf-8")
    (tmp_path / "manifest.jsonl").write_text(manifest, encoding="utf-8")

    with pytest.raises(ManifestError) as error:
        build_chunks(tmp_path, root=tmp_path, chunk_size=400, chunk_overlap=60)

    assert str(error.value) == f"manifest.jsonl, {problem}"


def test_configured_boilerplate_patterns_reach_the_loaders(own_docs: Path) -> None:
    kwargs = {"root": own_docs.parent, "chunk_size": 400, "chunk_overlap": 60}

    plain = build_chunks(own_docs, **kwargs)  # type: ignore[arg-type]
    filtered = build_chunks(own_docs, boilerplate_patterns=(r"^Staff get \d+ days",), **kwargs)  # type: ignore[arg-type]

    assert any("Staff get 25 days." in c.text for c in plain.chunks)
    assert not any("Staff get 25 days." in c.text for c in filtered.chunks)


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #


@pytest.fixture
def project_with_docs(project: Path) -> Path:
    corpus = project / "data" / "corpus"
    corpus.mkdir(parents=True)
    body = "\n\n".join(
        f"Paragraph {n} explains step {n} of the returns process." for n in range(1, 9)
    )
    (corpus / "returns.md").write_text(f"# Returns\n\n## Process\n\n{body}\n", encoding="utf-8")
    (corpus / "hours.txt").write_text("Hours\n=====\n\nOpen 9 to 5.\n", encoding="utf-8")
    (corpus / "logo.png").write_bytes(b"\x89PNG")
    return project


def test_chunk_command_writes_the_chunks_and_the_report(project_with_docs: Path) -> None:
    result = runner.invoke(app, ["chunk"])

    assert result.exit_code == 0, result.output
    assert "Documents: 2" in result.output
    assert "Skipped  : 1" in result.output
    assert "data/corpus/logo.png: unsupported file type .png" in result.output
    assert (
        "Wrote data/processed/chunks.jsonl and data/processed/chunk_report.json." in result.output
    )
    chunks = _rows(project_with_docs / "data" / "processed" / "chunks.jsonl")
    report = json.loads(
        (project_with_docs / "data" / "processed" / "chunk_report.json").read_text(encoding="utf-8")
    )
    assert [c["doc_id"] for c in chunks] == ["hours", "returns"]
    assert report["chunks"] == 2
    assert report["skipped"] == [
        {"source": "data/corpus/logo.png", "reason": "unsupported file type .png"}
    ]


def test_chunk_command_is_safe_to_run_again(project_with_docs: Path) -> None:
    out = project_with_docs / "data" / "processed" / "chunks.jsonl"

    assert runner.invoke(app, ["chunk"]).exit_code == 0
    first = out.read_bytes()
    assert runner.invoke(app, ["chunk"]).exit_code == 0

    assert out.read_bytes() == first


def test_chunk_size_and_overlap_can_be_set_on_the_command_line(project_with_docs: Path) -> None:
    result = runner.invoke(app, ["chunk", "--chunk-size", "50", "--chunk-overlap", "10"])

    assert result.exit_code == 0, result.output
    assert "chunk_size=50, chunk_overlap=10" in result.output
    chunks = _rows(project_with_docs / "data" / "processed" / "chunks.jsonl")
    returns = [c for c in chunks if c["doc_id"] == "returns"]
    assert len(returns) > 2
    assert all(int(c["token_count"]) <= 50 for c in chunks)
    assert all(c["text"].startswith("Process\n") for c in returns)


def test_chunk_settings_come_from_the_environment_too(
    project_with_docs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_INGESTION__CHUNK_SIZE", "50")
    monkeypatch.setenv("RAG_INGESTION__CHUNK_OVERLAP", "0")
    monkeypatch.setenv("RAG_INGESTION__BOILERPLATE_PATTERNS", '["^Open 9 to 5"]')

    result = runner.invoke(app, ["chunk", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "chunk_size=50, chunk_overlap=0" in result.output
    assert "Documents: 1" in result.output
    assert "data/corpus/hours.txt: no content left after cleaning" in result.output


def test_chunk_dry_run_writes_nothing(project_with_docs: Path) -> None:
    result = runner.invoke(app, ["chunk", "--dry-run"])

    assert result.exit_code == 0, result.output
    assert "Dry run: nothing written." in result.output
    assert not (project_with_docs / "data" / "processed").exists()


def test_chunk_command_reads_another_folder_with_source(project_with_docs: Path) -> None:
    private = project_with_docs / "data" / "private"
    private.mkdir()
    (private / "policy.md").write_text("# Policy\n\nBe kind.\n", encoding="utf-8")

    result = runner.invoke(app, ["chunk", "--source", "data/private"])

    assert result.exit_code == 0, result.output
    assert "Source   : data/private" in result.output
    [chunk] = _rows(project_with_docs / "data" / "processed" / "chunks.jsonl")
    assert chunk["source"] == "data/private/policy.md"


def test_chunk_command_rejects_bad_input_with_a_message(project_with_docs: Path) -> None:
    missing = runner.invoke(app, ["chunk", "--source", "no/such/folder"])
    overlap = runner.invoke(app, ["chunk", "--chunk-size", "50", "--chunk-overlap", "50"])

    assert missing.exit_code == 2
    assert "Not a folder" in missing.output
    assert overlap.exit_code == 2
    assert "chunk_overlap must be smaller than chunk_size" in overlap.output
    assert "Traceback" not in missing.output + overlap.output


def test_chunk_command_reports_a_malformed_manifest_without_a_traceback(
    project_with_docs: Path,
) -> None:
    (project_with_docs / "data" / "corpus" / "manifest.jsonl").write_text(
        "oops\n", encoding="utf-8"
    )

    result = runner.invoke(app, ["chunk"])

    assert result.exit_code == 2
    assert "data/corpus/manifest.jsonl, line 1: not valid JSON" in result.output
    assert "Traceback" not in result.output


def test_chunk_command_fails_when_a_folder_has_nothing_to_ingest(project: Path) -> None:
    (project / "data" / "corpus").mkdir(parents=True)
    (project / "data" / "corpus" / "scan.pdf").write_text("%PDF", encoding="utf-8")

    result = runner.invoke(app, ["chunk"])

    assert result.exit_code == 1
    assert "No chunks were produced" in result.output
    assert not (project / "data" / "processed").exists()
