"""Command-line entry point: ``rag-assistant`` or ``python -m rag_assistant``."""

from __future__ import annotations

import json
import logging
from typing import Annotated

import typer
import yaml

from rag_assistant import __version__
from rag_assistant.config import AppConfig, ConfigError, load_config
from rag_assistant.corpus import DEFAULT_SEED, build_corpus, diff_corpus, write_corpus
from rag_assistant.readiness import check_services

app = typer.Typer(
    help="RAG-powered agentic support assistant.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
config_app = typer.Typer(help="Inspect configuration.", no_args_is_help=True)
app.add_typer(config_app, name="config")
corpus_app = typer.Typer(help="Synthetic sample knowledge base.", no_args_is_help=True)
app.add_typer(corpus_app, name="corpus")


def _print_version(requested: bool) -> None:
    if requested:
        typer.echo(f"rag-assistant {__version__}")
        raise typer.Exit


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version", callback=_print_version, is_eager=True, help="Show the version and exit."
        ),
    ] = False,
) -> None:
    """RAG-powered agentic support assistant."""


def _load() -> AppConfig:
    """Load configuration for a command; a bad config is a clean exit 2, not a traceback."""
    try:
        config = load_config()
    except ConfigError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    logging.basicConfig(
        level=config.settings.app.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return config


@config_app.command("show")
def config_show(
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON instead of YAML.")] = False,
) -> None:
    """Print the settings in effect and where they came from.

    API keys are reported only as present or absent; their values are never printed.
    """
    config = _load()
    report = {
        "sources": {
            "project_root": str(config.root),
            "settings_file": str(config.config_file) if config.config_file else None,
            "env_file": str(config.env_file) if config.env_file else None,
        },
        "settings": config.settings.snapshot(),
        "api_keys_present": config.secrets.presence(),
    }
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        typer.echo(yaml.safe_dump(report, sort_keys=False).rstrip())


@app.command()
def doctor() -> None:
    """Show which providers are selected and whether their API keys are present.

    Reads configuration only and makes no network calls, so keys are checked for
    presence, not validity. Exits 1 if a selected provider is missing its key.
    """
    config = _load()
    checks = check_services(config)

    typer.echo(f"Project root : {config.root}")
    typer.echo(f"Settings file: {config.config_file or 'none (built-in defaults)'}")
    typer.echo(f".env file    : {config.env_file or 'none'}")
    typer.echo("")

    component_width = max(len("COMPONENT"), *(len(c.component) for c in checks))
    provider_width = max(len("PROVIDER"), *(len(c.provider) for c in checks))
    typer.echo(f"{'COMPONENT':<{component_width}}  {'PROVIDER':<{provider_width}}  STATUS")
    for check in checks:
        row = f"{check.component:<{component_width}}  {check.provider:<{provider_width}}  "
        typer.echo(row, nl=False)
        typer.secho(check.status, fg=typer.colors.GREEN if check.ready else typer.colors.RED)
    typer.echo("")

    not_ready = [c for c in checks if not c.ready]
    if not_ready:
        missing = ", ".join(sorted({c.requires for c in not_ready if c.requires}))
        typer.secho(
            f"Not ready: add {missing} to .env (see .env.example), "
            "or switch that provider back to its offline option.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    if all(c.requires is None for c in checks):
        typer.echo("Ready. Every provider is offline, so no credentials are needed.")
    else:
        typer.echo("Ready. Keys were checked for presence only, not validated with the service.")


@corpus_app.command("generate")
def corpus_generate(
    seed: Annotated[
        int, typer.Option(help="Seed for format and layout choices. Same seed, same bytes.")
    ] = DEFAULT_SEED,
    check: Annotated[
        bool,
        typer.Option("--check", help="Change nothing; exit 1 if the files on disk differ."),
    ] = False,
) -> None:
    """Write the synthetic corpus to the configured corpus directory.

    The corpus describes a fictional company. Generation is deterministic, so
    running this again reproduces the committed files exactly.
    """
    config = _load()
    root = config.resolve(config.settings.paths.corpus)
    files = build_corpus(seed)
    documents = sum(1 for f in files if f.path.startswith("docs/"))

    if check:
        problems = diff_corpus(root, files)
        if problems:
            for problem in problems[:20]:
                typer.echo(problem, err=True)
            typer.secho(
                f"{len(problems)} difference(s) between {root} and the generator.",
                fg=typer.colors.RED,
                err=True,
            )
            raise typer.Exit(code=1)
        typer.echo(f"Up to date: {documents} documents in {root} match the generator.")
        return

    write_corpus(root, files)
    typer.echo(f"Wrote {documents} documents, a manifest and a facts file to {root}.")
