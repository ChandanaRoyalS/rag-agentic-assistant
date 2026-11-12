"""Shared fixtures. Every test runs offline and never reads the developer's real config."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_assistant.config import ENV_PREFIX, SECRET_ENV_VARS
from simulators import (
    ClaudeSimulator,
    LangSmithSimulator,
    OpenAISimulator,
    PineconeSimulator,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An isolated project directory as the working directory, with a clean environment.

    Used by tests that go through the CLI, which reads the real process
    environment and working directory. Every ``RAG_*`` variable and API key is
    removed, and an empty settings file marks the directory as the project root
    so the search for one never walks up into a real checkout.
    """
    for name in list(os.environ):
        if name.upper().startswith(ENV_PREFIX) or name in SECRET_ENV_VARS.values():
            monkeypatch.delenv(name)
    root = tmp_path.resolve()
    (root / "config").mkdir()
    (root / "config" / "settings.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.chdir(root)
    return root


def _no_proxy_for_loopback(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.lower() in {"http_proxy", "https_proxy", "all_proxy"}:
            monkeypatch.delenv(name)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")


@pytest.fixture
def loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """For tests that open a connection to this machine: never route it through a proxy."""
    _no_proxy_for_loopback(monkeypatch)


@pytest.fixture
def pinecone_simulator(monkeypatch: pytest.MonkeyPatch) -> Iterator[PineconeSimulator]:
    """A local stand-in for the Pinecone service, reached by the real SDK over loopback."""
    _no_proxy_for_loopback(monkeypatch)
    simulator = PineconeSimulator()
    yield simulator
    simulator.close()


@pytest.fixture
def openai_simulator(monkeypatch: pytest.MonkeyPatch) -> Iterator[OpenAISimulator]:
    """A local stand-in for the OpenAI embeddings endpoint, reached by the real SDK."""
    _no_proxy_for_loopback(monkeypatch)
    simulator = OpenAISimulator()
    yield simulator
    simulator.close()


@pytest.fixture
def claude_simulator(monkeypatch: pytest.MonkeyPatch) -> Iterator[ClaudeSimulator]:
    """A local stand-in for the Claude API's Messages endpoint, reached by the real SDK."""
    _no_proxy_for_loopback(monkeypatch)
    simulator = ClaudeSimulator()
    yield simulator
    simulator.close()


@pytest.fixture
def langsmith_simulator(monkeypatch: pytest.MonkeyPatch) -> Iterator[LangSmithSimulator]:
    """A local stand-in for the LangSmith API, reached by the real SDK over loopback."""
    _no_proxy_for_loopback(monkeypatch)
    simulator = LangSmithSimulator()
    yield simulator
    simulator.close()


#: A four-document knowledge base, small enough to reason about in a test.
SAMPLE_DOCUMENTS = {
    "refund-eu": (
        "eu",
        "current",
        "# Refund policy (European Union)\n\n"
        "This policy applies to customers in the European Union.\n\n"
        "## Window\n\n"
        "Customers in the European Union can ask for a refund within 14 days of payment.\n\n"
        "## How to ask\n\n1. Open Billing.\n2. Choose Request refund.\n",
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


def write_sample_corpus(project: Path) -> None:
    corpus = project / "data" / "corpus"
    (corpus / "docs").mkdir(parents=True)
    rows = []
    for doc_id, (region, status, text) in SAMPLE_DOCUMENTS.items():
        (corpus / "docs" / f"{doc_id}.md").write_text(text, encoding="utf-8")
        rows.append(
            {
                "doc_id": doc_id,
                "path": f"docs/{doc_id}.md",
                "doc_type": "policy",
                "product": "pay",
                "region": region,
                "status": status,
                "version": "1",
            }
        )
    (corpus / "manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


@pytest.fixture
def support_desk(project: Path, repo_root: Path) -> Path:
    """A project the agent can run in: the sample documents, the seed tickets, the prompts.

    The documents are written but not ingested; tests that search call ``ingest`` first.
    """
    write_sample_corpus(project)
    (project / "data" / "fixtures").mkdir(parents=True, exist_ok=True)
    shutil.copy(
        repo_root / "data" / "fixtures" / "tickets.seed.json",
        project / "data" / "fixtures" / "tickets.seed.json",
    )
    shutil.copytree(repo_root / "prompts", project / "prompts")
    return project
