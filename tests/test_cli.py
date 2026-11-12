"""The command-line interface, exercised end to end in an isolated project directory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rag_assistant import __version__
from rag_assistant.cli import app

runner = CliRunner()


def test_help_lists_the_commands(project: Path) -> None:
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "doctor" in result.output
    assert "config" in result.output
    assert "corpus" in result.output
    assert "chunk" in result.output


def test_version(project: Path) -> None:
    result = runner.invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == f"rag-assistant {__version__}"


def test_config_show_reports_settings_sources_and_key_presence(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    result = runner.invoke(app, ["config", "show", "--json"])

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["settings"]["retrieval"]["top_k"] == 8
    assert report["sources"]["settings_file"] == str(project / "config" / "settings.yaml")
    assert report["sources"]["env_file"] is None
    assert report["api_keys_present"] == {
        "ANTHROPIC_API_KEY": False,
        "OPENAI_API_KEY": True,
        "PINECONE_API_KEY": False,
        "LANGSMITH_API_KEY": False,
    }
    assert "test-openai-key" not in result.output


def test_config_show_defaults_to_yaml(project: Path) -> None:
    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    report = yaml.safe_load(result.stdout)
    assert report["settings"]["llm"]["provider"] == "mock"
    assert report["settings"]["llm"]["prompt_version"] == "v1"
    assert report["settings"]["retrieval"]["filters"] == {"status": "current"}


def test_commands_work_from_a_subdirectory_of_the_project(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project / "config" / "settings.yaml").write_text("retrieval:\n  top_k: 9\n", encoding="utf-8")
    (project / "evals").mkdir()
    monkeypatch.chdir(project / "evals")

    result = runner.invoke(app, ["config", "show", "--json"])

    assert json.loads(result.stdout)["settings"]["retrieval"]["top_k"] == 9


def test_invalid_configuration_exits_2_with_a_message_not_a_traceback(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "0")

    result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 2
    assert "retrieval.top_k" in result.output
    assert "Traceback" not in result.output


def test_doctor_passes_offline_with_no_credentials(project: Path) -> None:
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "no credentials are needed" in result.output


def test_doctor_fails_and_names_the_missing_key(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY missing" in result.output
    assert "add ANTHROPIC_API_KEY to .env" in result.output


def test_doctor_treats_an_unedited_example_file_as_no_key(
    project: Path, monkeypatch: pytest.MonkeyPatch, repo_root: Path
) -> None:
    example = (repo_root / ".env.example").read_text(encoding="utf-8")
    (project / ".env").write_text(example + "\nRAG_LLM__PROVIDER=anthropic\n", encoding="utf-8")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "ANTHROPIC_API_KEY missing" in result.output


def test_doctor_passes_with_the_key_present_and_never_prints_it(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "ANTHROPIC_API_KEY found" in result.output
    assert "presence only" in result.output
    assert "test-claude-key" not in result.output


def test_service_sdk_request_logs_are_hidden_unless_debugging(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import logging

    assert runner.invoke(app, ["doctor"]).exit_code == 0
    assert logging.getLogger("pinecone").level == logging.WARNING
    assert logging.getLogger("httpx").level == logging.WARNING

    monkeypatch.setenv("RAG_APP__LOG_LEVEL", "DEBUG")
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    assert logging.getLogger("pinecone").level == logging.NOTSET
