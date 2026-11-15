"""Every command the documentation tells a reader to run exists.

The README and docs/requirements.md name `rag-assistant` commands and options, and `make`
targets, as the way to reproduce each result. These tests walk the CLI's own command tree
and the Makefile, so a renamed command or option fails here instead of in a reader's shell.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import Any

import pytest
import typer

from rag_assistant.cli import app

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "docs/requirements.md", "evals/README.md", "docs/redteam.md"]

_FENCE = re.compile(r"^```([a-z]*)\n(.*?)^```", re.MULTILINE | re.DOTALL)
_SPAN = re.compile(r"`([^`\n]+)`")
_COMMAND = re.compile(r"(?:^|[\s/])rag-assistant(?=\s|$)(.*)")
_MAKE = re.compile(r"(?:^|\s)make\s+([a-z][a-z-]*)")


def _code_texts(text: str) -> list[str]:
    """Lines of fenced code blocks (diagrams aside), and inline code spans outside them."""
    texts: list[str] = []
    for language, block in _FENCE.findall(text):
        if language != "mermaid":
            texts.extend(block.splitlines())
    texts.extend(_SPAN.findall(_FENCE.sub("", text)))
    return texts


def _invocations(name: str) -> list[tuple[str, list[str]]]:
    found: list[tuple[str, list[str]]] = []
    for line in _code_texts((ROOT / name).read_text(encoding="utf-8")):
        match = _COMMAND.search(line)
        if not match:
            continue
        rest = match.group(1).split("  #")[0]
        try:
            tokens = shlex.split(rest)
        except ValueError:
            tokens = rest.split()
        found.append((line.strip(), tokens))
    return found


def _is_group(command: Any) -> bool:
    # Duck-typed: recent Typer releases bring their own copy of Click's classes.
    return isinstance(getattr(command, "commands", None), dict)


def _resolve(tokens: list[str]) -> tuple[Any, list[str]]:
    """Descend through command groups as far as the tokens name subcommands."""
    command: Any = typer.main.get_command(app)
    path: list[str] = []
    for token in tokens:
        if not _is_group(command) or token not in command.commands:
            break
        command = command.commands[token]
        path.append(token)
    return command, path


def _options(command: Any) -> set[str]:
    names: set[str] = {"--help"}
    for param in command.params:
        names.update(param.opts)
        names.update(param.secondary_opts)
    return names


ALL = [(doc, line, tokens) for doc in DOCS for line, tokens in _invocations(doc)]


def test_the_documentation_names_commands() -> None:
    assert len(ALL) > 50
    assert {doc for doc, _, _ in ALL} == set(DOCS)


@pytest.mark.parametrize(("doc", "line", "tokens"), ALL, ids=[f"{d}: {li}" for d, li, _ in ALL])
def test_documented_command_exists(doc: str, line: str, tokens: list[str]) -> None:
    command, path = _resolve(tokens)
    rest = tokens[len(path) :]
    if _is_group(command):
        unknown = [token for token in rest if not token.startswith("-")]
        assert not unknown, f"{doc}: `{line}`: {unknown[0]} is not a command of it"
    allowed = _options(command)
    for token in rest:
        if token.startswith("--"):
            option = token.split("=")[0]
            assert option in allowed, f"{doc}: `{line}` uses {option}, not an option of it"


def test_documented_make_targets_exist() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = set(re.findall(r"^([a-z][a-z-]*):", makefile, re.MULTILINE))
    for doc in DOCS:
        for line in _code_texts((ROOT / doc).read_text(encoding="utf-8")):
            for target in _MAKE.findall(line):
                assert target in targets, f"{doc}: `{line.strip()}` names make target {target}"


def test_the_checker_catches_a_wrong_command() -> None:
    command, path = _resolve(["eval", "redteam", "--suite", "fixed"])
    assert path == ["eval", "redteam"]
    assert "--suite" in _options(command)
    assert "--sweep" not in _options(command)
    command, path = _resolve(["eval", "nonsense"])
    assert path == ["eval"] and _is_group(command)
    with pytest.raises(AssertionError, match="nonsense is not a command"):
        test_documented_command_exists("x", "rag-assistant eval nonsense", ["eval", "nonsense"])
    with pytest.raises(AssertionError, match="--sweep, not an option"):
        test_documented_command_exists(
            "x", "rag-assistant eval ragas --sweep", ["eval", "ragas", "--sweep"]
        )
