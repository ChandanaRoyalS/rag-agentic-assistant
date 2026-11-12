"""The synthetic corpus: size, determinism, variety, safety, and usable ground truth."""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.corpus import DEFAULT_SEED, CorpusFile, build_corpus, diff_corpus, write_corpus

DOC_TYPES = {"policy", "how-to", "faq", "troubleshooting", "release-note", "reference"}
REGIONS = {"us", "eu", "uk", "apac"}
NBSP = chr(0xA0)
CURLY_APOSTROPHE = chr(0x2019)
PHONE = re.compile(r"(?:\+\d{1,3} )?\(?\d{3}\)?[ -]\d{3}[ -]\d{4}")


@pytest.fixture(scope="module")
def files() -> list[CorpusFile]:
    return build_corpus()


@pytest.fixture(scope="module")
def documents(files: list[CorpusFile]) -> dict[str, str]:
    return {f.path: f.content.decode("utf-8") for f in files if f.path.startswith("docs/")}


def _jsonl(files: list[CorpusFile], name: str) -> list[dict[str, str]]:
    content = next(f.content for f in files if f.path == name)
    return [json.loads(line) for line in content.decode("utf-8").splitlines()]


@pytest.fixture(scope="module")
def manifest(files: list[CorpusFile]) -> list[dict[str, str]]:
    return _jsonl(files, "manifest.jsonl")


@pytest.fixture(scope="module")
def facts(files: list[CorpusFile]) -> list[dict[str, str]]:
    return _jsonl(files, "facts.jsonl")


def readable(text: str, fmt: str) -> str:
    """Rough text extraction, only for these tests. Real cleaning is the ingestion step."""
    if fmt == "html":
        text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = text.replace(NBSP, " ").replace(CURLY_APOSTROPHE, "'").replace("**", "")
    return re.sub(r"\s+", " ", text)


# --- size and determinism ----------------------------------------------------


def test_corpus_has_more_than_400_documents_of_six_types(manifest: list[dict[str, str]]) -> None:
    by_type = Counter(row["doc_type"] for row in manifest)

    assert len(manifest) >= 400
    assert set(by_type) == DOC_TYPES
    assert min(by_type.values()) >= 30


def test_the_same_seed_gives_identical_bytes(files: list[CorpusFile]) -> None:
    assert build_corpus(DEFAULT_SEED) == files


def test_a_different_seed_changes_layout_but_not_the_documents_or_facts(
    files: list[CorpusFile],
) -> None:
    other = build_corpus(DEFAULT_SEED + 1)

    def ids(corpus: list[CorpusFile]) -> set[str]:
        return {Path(f.path).stem for f in corpus if f.path.startswith("docs/")}

    assert other != files
    assert ids(other) == ids(files)
    assert _jsonl(other, "facts.jsonl") == _jsonl(files, "facts.jsonl")


def test_committed_corpus_is_exactly_what_the_generator_produces(
    repo_root: Path, files: list[CorpusFile]
) -> None:
    """Fails if a corpus file was edited by hand, or the generator changed without regenerating."""
    assert diff_corpus(repo_root / "data" / "corpus", files) == []


# --- manifest ----------------------------------------------------------------


def test_manifest_describes_every_document(
    manifest: list[dict[str, str]], documents: dict[str, str]
) -> None:
    required = {"doc_id", "title", "doc_type", "product", "region", "status", "format", "path"}

    assert {row["path"] for row in manifest} == set(documents)
    assert len({row["doc_id"] for row in manifest}) == len(manifest)
    for row in manifest:
        assert required <= row.keys()
        assert all(row[key] for key in required)
        assert row["path"] == f"docs/{row['doc_type']}/{row['doc_id']}.{row['format']}"
        digest = hashlib.sha256(documents[row["path"]].encode("utf-8")).hexdigest()
        assert row["sha256"] == digest


# --- variety that later steps rely on ----------------------------------------


def test_three_formats_are_each_well_represented(manifest: list[dict[str, str]]) -> None:
    share = {fmt: n / len(manifest) for fmt, n in Counter(r["format"] for r in manifest).items()}

    assert set(share) == {"md", "html", "txt"}
    assert min(share.values()) >= 0.15


def test_formats_carry_the_noise_that_cleaning_must_remove(documents: dict[str, str]) -> None:
    html_docs = [t for p, t in documents.items() if p.endswith(".html")]
    md_docs = [t for p, t in documents.items() if p.endswith(".md")]
    txt_docs = [t for p, t in documents.items() if p.endswith(".txt")]

    assert all("<script>" in t and "cookie-banner" in t and "<footer>" in t for t in html_docs)
    assert any("&nbsp;" in t for t in html_docs)
    assert any(t.startswith("---\ntitle:") for t in md_docs)  # front matter
    assert any(re.search(r"^=+$", t, re.MULTILINE) for t in md_docs)  # Setext headings
    assert any(NBSP in t or CURLY_APOSTROPHE in t for t in md_docs)  # word-processor typography
    assert all(max(len(line) for line in t.splitlines()) <= 120 for t in txt_docs)  # hard-wrapped
    assert any("Page 1 of 1" in t for t in txt_docs)


def test_policies_exist_for_every_region_with_different_terms(
    manifest: list[dict[str, str]], facts: list[dict[str, str]]
) -> None:
    current_policies = [
        r for r in manifest if r["doc_type"] == "policy" and r["status"] == "current"
    ]
    refund_windows = {
        f["region"]: f["answer"]
        for f in facts
        if f["doc_id"].startswith("policy-refund-")
        and f["status"] == "current"
        and "request a refund" in f["question"]
    }

    assert {r["region"] for r in current_policies} == REGIONS
    assert set(refund_windows) == REGIONS
    assert len(set(refund_windows.values())) >= 3  # the regions really differ


def test_superseded_versions_point_at_a_current_document_and_contradict_it(
    manifest: list[dict[str, str]], facts: list[dict[str, str]]
) -> None:
    by_id = {row["doc_id"]: row for row in manifest}
    superseded = [row for row in manifest if row["status"] == "superseded"]
    answers: dict[str, dict[str, str]] = defaultdict(dict)
    for fact in facts:
        answers[fact["doc_id"]][fact["question"]] = fact["answer"]

    assert len(superseded) >= 10
    contradictions = 0
    for old in superseded:
        new = by_id[old["superseded_by"]]
        assert new["status"] == "current"
        assert (new["doc_type"], new["region"]) == (old["doc_type"], old["region"])
        shared = answers[old["doc_id"]].keys() & answers[new["doc_id"]].keys()
        assert shared, f"{old['doc_id']} shares no question with its replacement"
        contradictions += sum(
            answers[old["doc_id"]][q] != answers[new["doc_id"]][q] for q in shared
        )
    assert contradictions >= 10  # the same question, a different answer in the old version


# --- safety ------------------------------------------------------------------


def test_contact_details_cannot_reach_a_real_person_or_company(documents: dict[str, str]) -> None:
    emails: set[str] = set()
    hosts: set[str] = set()
    phones: set[str] = set()
    for text in documents.values():
        emails.update(re.findall(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", text))
        hosts.update(re.findall(r"https?://([\w.-]+)", text))
        phones.update(PHONE.findall(text))

    assert emails and hosts and phones
    assert all(e.rstrip(".").endswith("@calderwick.example") for e in emails)
    assert all(h.rstrip(".").endswith(".example") for h in hosts)
    # 555-01xx numbers are reserved for fiction.
    assert all(re.fullmatch(r"\+1 \(555\) 010-01\d\d", p) for p in phones), phones


# --- ground truth ------------------------------------------------------------


def test_every_fact_is_stated_in_its_document_under_the_named_section(
    manifest: list[dict[str, str]], facts: list[dict[str, str]], documents: dict[str, str]
) -> None:
    rows = {row["doc_id"]: row for row in manifest}
    texts = {
        doc_id: readable(documents[row["path"]], row["format"]) for doc_id, row in rows.items()
    }

    assert len(facts) >= 400
    assert len({f["fact_id"] for f in facts}) == len(facts)
    assert {f["doc_type"] for f in facts} == DOC_TYPES
    for fact in facts:
        text = texts[fact["doc_id"]]
        assert fact["answer"] in text, f"{fact['fact_id']}: answer not found in document"
        assert fact["section"].casefold() in text.casefold(), f"{fact['fact_id']}: no section"


# --- writing and checking ----------------------------------------------------


def test_write_then_diff_round_trip_and_stale_files_are_removed(
    tmp_path: Path, files: list[CorpusFile]
) -> None:
    root = tmp_path / "corpus"
    write_corpus(root, files)
    assert diff_corpus(root, files) == []

    victim = root / files[0].path
    victim.write_bytes(b"edited by hand")
    (root / files[1].path).unlink()
    (root / "docs" / "faq" / "left-over.md").write_text("old", encoding="utf-8")
    assert diff_corpus(root, files) == [
        f"missing: {files[1].path}",
        "unexpected: docs/faq/left-over.md",
        f"changed: {files[0].path}",
    ]

    write_corpus(root, files)
    assert diff_corpus(root, files) == []


def test_cli_generates_and_check_detects_drift(project: Path) -> None:
    runner = CliRunner()

    generated = runner.invoke(app, ["corpus", "generate"])
    assert generated.exit_code == 0
    assert (project / "data" / "corpus" / "manifest.jsonl").is_file()
    assert runner.invoke(app, ["corpus", "generate", "--check"]).exit_code == 0

    (project / "data" / "corpus" / "facts.jsonl").write_text("", encoding="utf-8")
    drifted = runner.invoke(app, ["corpus", "generate", "--check"])
    assert drifted.exit_code == 1
    assert "changed: facts.jsonl" in drifted.output
