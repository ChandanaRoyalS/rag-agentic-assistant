"""Shared fixtures. Every test runs offline and never reads the developer's real config."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from rag_assistant.config import ENV_PREFIX, SECRET_ENV_VARS
from simulators import ClaudeSimulator, OpenAISimulator, PineconeSimulator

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
