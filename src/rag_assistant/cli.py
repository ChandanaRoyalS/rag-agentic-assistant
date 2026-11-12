"""Command-line entry point: ``rag-assistant`` or ``python -m rag_assistant``."""

from __future__ import annotations

import json
import logging
from typing import Annotated

import typer
import yaml

from rag_assistant import __version__
from rag_assistant.config import AppConfig, ConfigError, load_config
from rag_assistant.readiness import check_services

app = typer.Typer(
    help="RAG-powered agentic support assistant.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
config_app = typer.Typer(help="Inspect configuration.", no_args_is_help=True)
app.add_typer(config_app, name="config")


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
