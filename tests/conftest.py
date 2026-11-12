"""Shared fixtures. Every test runs offline and never reads the developer's real config."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag_assistant.config import ENV_PREFIX, SECRET_ENV_VARS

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
