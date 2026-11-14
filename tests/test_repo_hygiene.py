"""Guards on the repository itself: no secrets, safe ignores, and the agreed layout."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from rag_assistant.config import PLACEHOLDER_PREFIX, SECRET_ENV_VARS

# Shapes of real credentials for the services this project uses. The lookbehind
# keeps ordinary words that merely contain "sk-" (e.g. "task-...") from matching.
KEY_SHAPES = [
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}"),  # OpenAI
    re.compile(r"(?<![A-Za-z0-9])pcsk_[A-Za-z0-9_]{20,}"),  # Pinecone
    re.compile(r"(?<![A-Za-z0-9])lsv2_(?:pt|sk|tr)_[A-Za-z0-9_]{20,}"),  # LangSmith
]

SKIPPED_DIRS = {
    ".git",
    ".venv",
    ".venv-ragas",
    ".venv-redteam",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
}
# Git-ignored locations a developer may legitimately fill with real material.
SKIPPED_PATHS = {Path(".env"), Path("data/private")}


def repo_text_files(root: Path) -> Iterator[tuple[Path, str]]:
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if SKIPPED_DIRS.intersection(relative.parts) or relative.name.endswith(".egg-info"):
            continue
        if any(relative == skipped or skipped in relative.parents for skipped in SKIPPED_PATHS):
            continue
        if not path.is_file() or path.stat().st_size > 2_000_000:
            continue
        try:
            yield relative, path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue


def test_no_file_contains_a_key_shaped_string(repo_root: Path) -> None:
    offenders = [
        str(relative)
        for relative, text in repo_text_files(repo_root)
        if any(shape.search(text) for shape in KEY_SHAPES)
    ]

    assert offenders == [], f"possible credentials committed in: {offenders}"


def test_env_example_lists_every_key_with_placeholder_values_only(repo_root: Path) -> None:
    assignments: dict[str, str] = {}
    for line in (repo_root / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, _, value = line.partition("=")
            assignments[name.strip()] = value.strip()

    assert set(assignments) == set(SECRET_ENV_VARS.values())
    assert all(value.startswith(PLACEHOLDER_PREFIX) for value in assignments.values())


def test_secrets_and_private_documents_are_git_ignored(repo_root: Path) -> None:
    ignored = {
        line.strip()
        for line in (repo_root / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }

    assert {".env", ".env.*", "!.env.example", "data/private/"} <= ignored
    # The working ticket store holds whatever was typed while trying the tools.
    assert "data/tickets/" in ignored
    # The local trace holds the questions asked and the answers given.
    assert "data/traces/" in ignored


def test_code_configuration_data_and_evaluation_assets_are_separate(repo_root: Path) -> None:
    for directory in ("src/rag_assistant", "config", "data", "evals/datasets", "evals/results"):
        assert (repo_root / directory).is_dir(), f"missing {directory}/"
