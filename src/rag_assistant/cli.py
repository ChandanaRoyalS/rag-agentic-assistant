"""Command-line entry point: ``rag-assistant`` or ``python -m rag_assistant``."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any

import typer
import yaml

from rag_assistant import __version__
from rag_assistant.config import DEFAULT_CONFIG_FILE, AppConfig, ConfigError, load_config
from rag_assistant.corpus import DEFAULT_SEED, build_corpus, diff_corpus, write_corpus
from rag_assistant.embeddings import Embedder, EmbeddingError, build_embedder
from rag_assistant.guardrails import build_guardrails
from rag_assistant.ingestion import IngestResult, ManifestError, build_chunks, write_outputs
from rag_assistant.ingestion.sync import apply_sync, plan_sync, planned_requests
from rag_assistant.llm import LLMError, build_chat_model
from rag_assistant.mcp_servers import SERVERS
from rag_assistant.rag import Answer, PromptError, RagPipeline, Retriever, load_prompt
from rag_assistant.readiness import check_services
from rag_assistant.tickets import TicketStore, TicketStoreError
from rag_assistant.vectorstores import (
    FilterError,
    PineconeVectorStore,
    VectorStore,
    VectorStoreError,
    build_vector_store,
    local_index_path,
)

if TYPE_CHECKING:
    from rag_assistant.agent.runner import Agent, AgentResult, ApprovalRequest, Decisions
    from rag_assistant.mcp_servers.client import ServerInfo, ToolOutcome
    from rag_assistant.tracing.recorder import Latency, Trace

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
mcp_app = typer.Typer(
    help="The assistant's tools as Model Context Protocol servers.", no_args_is_help=True
)
app.add_typer(mcp_app, name="mcp")
tickets_app = typer.Typer(help="The local ticket store.", no_args_is_help=True)
app.add_typer(tickets_app, name="tickets")
agent_app = typer.Typer(
    help="The support agent: reasons, uses the MCP tools, and stops safely.", no_args_is_help=True
)
app.add_typer(agent_app, name="agent")
traces_app = typer.Typer(
    help="The local trace of agent runs: latency, tokens, tool failures, routing.",
    no_args_is_help=True,
)
app.add_typer(traces_app, name="traces")
eval_app = typer.Typer(
    help="Evaluations: prompts (Promptfoo), retrieval and answers (RAGAS), guardrails, red team.",
    no_args_is_help=True,
)
app.add_typer(eval_app, name="eval")


_CHATTY_LOGGERS = ("pinecone", "openai", "httpx", "httpx2", "httpcore", "httpcore2", "mcp")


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


def _load(overrides: dict[str, Any] | None = None, *, root: Path | None = None) -> AppConfig:
    """Load configuration for a command; a bad config is a clean exit 2, not a traceback.

    ``overrides`` carries command-line options, which win over files and environment.
    ``root`` names the project folder; by default it is found from the working directory.
    """
    try:
        config = load_config(root=root, overrides=overrides)
    except ConfigError as exc:
        typer.secho(str(exc), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    logging.basicConfig(
        level=config.settings.app.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # The service SDKs log every request at INFO. Show that only when debugging.
    quiet = logging.NOTSET if config.settings.app.log_level == "DEBUG" else logging.WARNING
    for name in _CHATTY_LOGGERS:
        logging.getLogger(name).setLevel(quiet)
    # A LangSmith failure is reported once, in the answer's "Trace:" line, not as SDK warnings.
    reported = logging.NOTSET if config.settings.app.log_level == "DEBUG" else logging.CRITICAL
    logging.getLogger("langsmith").setLevel(reported)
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


def _display(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _fail(message: str, code: int) -> typer.Exit:
    typer.secho(message, fg=typer.colors.RED, err=True)
    return typer.Exit(code=code)


SourceOption = Annotated[
    Path | None,
    typer.Option(
        help="Folder of documents to read. Defaults to the configured corpus folder.",
        show_default=False,
    ),
]
ChunkSizeOption = Annotated[
    int | None,
    typer.Option(help="Most tokens in one chunk. Overrides the setting.", show_default=False),
]
ChunkOverlapOption = Annotated[
    int | None,
    typer.Option(
        help="Tokens repeated between parts of a split section. Overrides the setting.",
        show_default=False,
    ),
]


def _load_for_chunking(chunk_size: int | None, chunk_overlap: int | None) -> AppConfig:
    ingestion: dict[str, Any] = {}
    if chunk_size is not None:
        ingestion["chunk_size"] = chunk_size
    if chunk_overlap is not None:
        ingestion["chunk_overlap"] = chunk_overlap
    return _load({"ingestion": ingestion} if ingestion else None)


def _chunk_source(config: AppConfig, source: Path | None) -> tuple[Path, IngestResult]:
    """Load, clean and chunk the source folder, printing the summary."""
    settings = config.settings.ingestion
    source_dir = config.resolve(source if source is not None else config.settings.paths.corpus)
    if not source_dir.is_dir():
        raise _fail(f"Not a folder: {source_dir}", 2)
    try:
        result = build_chunks(
            source_dir,
            root=config.root,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            boilerplate_patterns=settings.boilerplate_patterns,
        )
    except ManifestError as exc:
        raise _fail(str(exc), 2) from exc
    report: dict[str, Any] = result.report
    tokens = report["tokens_per_chunk"]

    typer.echo(f"Source   : {_display(source_dir, config.root)}")
    typer.echo(
        f"Settings : chunk_size={settings.chunk_size}, chunk_overlap={settings.chunk_overlap} "
        f"(tokens are estimated: {report['settings']['tokenizer']})"
    )
    typer.echo(f"Documents: {report['documents']}")
    typer.echo(
        f"Chunks   : {report['chunks']} from {report['sections']} sections "
        f"({report['sections_split_into_several_chunks']} sections split for length)"
    )
    if result.chunks:
        typer.echo(
            f"Tokens   : min {tokens['min']}, median {tokens['median']}, "
            f"p95 {tokens['p95']}, max {tokens['max']} per chunk"
        )
    typer.echo(f"Removed  : {report['boilerplate_blocks_removed']} boilerplate lines or blocks")
    skipped = report["skipped"]
    typer.echo(f"Skipped  : {len(skipped)}")
    for item in skipped[:20]:
        typer.echo(f"  - {item['source']}: {item['reason']}")
    if len(skipped) > 20:
        typer.echo(f"  ... and {len(skipped) - 20} more, listed in the report")

    if not result.chunks:
        raise _fail(
            "No chunks were produced. Supported files are .md, .markdown, .html, .htm and .txt.",
            1,
        )
    return source_dir, result


def _write_chunks(config: AppConfig, result: IngestResult) -> None:
    out_dir = config.resolve(config.settings.paths.processed)
    chunks_path, report_path = write_outputs(result, out_dir)
    typer.echo(
        f"Wrote {_display(chunks_path, config.root)} and {_display(report_path, config.root)}."
    )


@app.command()
def chunk(
    source: SourceOption = None,
    chunk_size: ChunkSizeOption = None,
    chunk_overlap: ChunkOverlapOption = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the summary but write no files.")
    ] = False,
) -> None:
    """Load, clean and chunk the documents; write chunks.jsonl and chunk_report.json.

    Works offline and makes no network calls. Running it again on unchanged
    documents writes the same bytes.
    """
    config = _load_for_chunking(chunk_size, chunk_overlap)
    _, result = _chunk_source(config, source)
    if dry_run:
        typer.echo("Dry run: nothing written.")
        return
    _write_chunks(config, result)


def _require_keys(config: AppConfig, components: tuple[str, ...]) -> None:
    missing = sorted(
        {
            check.requires or ""
            for check in check_services(config)
            if check.component in components and not check.ready
        }
    )
    if missing:
        raise _fail(
            f"Not ready: add {', '.join(missing)} to .env (see .env.example), "
            "or switch that provider back to its offline option.",
            1,
        )


def _open_index(config: AppConfig) -> tuple[Embedder, VectorStore]:
    """The configured embedder and vector store, or a clean exit if a key is missing."""
    _require_keys(config, ("embeddings", "vector store"))
    try:
        embedder = build_embedder(config)
        store = build_vector_store(config, dimension=embedder.dimension)
    except (EmbeddingError, VectorStoreError) as exc:
        raise _fail(str(exc), 1) from exc
    return embedder, store


def _describe_providers(config: AppConfig, embedder: Embedder) -> None:
    """Say which embedder and index are in use. Reads settings only, never the index."""
    settings = config.settings
    if settings.vector_store.provider == "local":
        location = _display(local_index_path(config), config.root)
    else:
        store = settings.vector_store
        location = f"index {store.index_name}, namespace {store.namespace}"
    typer.echo(
        f"Embeddings  : {settings.embedding.provider} "
        f"({embedder.name}, {embedder.dimension} values per vector)"
    )
    typer.echo(f"Vector store: {settings.vector_store.provider} ({location}), cosine similarity")


@app.command()
def ingest(
    source: SourceOption = None,
    chunk_size: ChunkSizeOption = None,
    chunk_overlap: ChunkOverlapOption = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Show what would be embedded, written and deleted. Sends and writes nothing.",
        ),
    ] = False,
    rebuild: Annotated[
        bool,
        typer.Option(
            "--rebuild",
            help="Empty this index namespace first, then ingest everything again.",
        ),
    ] = False,
) -> None:
    """Chunk the documents, embed what changed, and bring the vector index up to date.

    Safe to run again: unchanged chunks are neither embedded nor written, changed
    chunks are replaced, and chunks that no longer exist are removed from the index.
    """
    config = _load_for_chunking(chunk_size, chunk_overlap)
    _, chunked = _chunk_source(config, source)
    embedder, store = _open_index(config)
    typer.echo("")
    try:
        if rebuild and not dry_run:
            store.clear()
        _describe_providers(config, embedder)
        stored = {} if rebuild else store.fingerprints()
        plan = plan_sync(chunked.chunks, stored, embedder)
        to_embed = len(plan.to_embed)
        requests = planned_requests(plan, embedder)

        typer.echo("Plan")
        if rebuild:
            typer.echo("  rebuild   : every chunk now in this namespace is deleted first")
        typer.echo(f"  new       : {len(plan.new)} chunks to embed and add")
        typer.echo(f"  changed   : {len(plan.changed)} chunks to embed again and replace")
        typer.echo(f"  unchanged : {plan.unchanged} chunks left as they are")
        typer.echo(f"  removed   : {len(plan.removed)} chunks to delete from the index")
        if requests:
            where = f"in {requests} requests"
        elif config.settings.embedding.provider == "mock":
            where = "offline, no requests"
        else:
            where = "no requests"
        typer.echo(
            f"  to embed  : {to_embed} chunks, about {plan.tokens_estimated:,} tokens "
            f"(estimated), {where}"
        )
        if dry_run:
            typer.echo("Dry run: nothing was embedded, written or deleted.")
            return

        _write_chunks(config, chunked)
        if plan.is_noop:
            typer.echo("Index is up to date: nothing embedded, nothing written.")
        else:
            result = apply_sync(plan, store, embedder)
            usage = embedder.usage
            line = f"Embedded {result.embedded} chunks"
            line += f" in {usage.requests} requests" if usage.requests else " offline"
            if usage.tokens:
                ratio = plan.tokens_estimated / usage.tokens
                line += (
                    f"; the provider counted {usage.tokens:,} tokens "
                    f"(the estimate was {ratio:.2f} times that)"
                )
            if usage.retries:
                line += f"; {usage.retries} retries"
            typer.echo(line + ".")
            typer.echo(f"Wrote {result.written} chunks, deleted {result.deleted}.")

        expected = len(chunked.chunks)
        count = (
            store.wait_for_count(expected)
            if isinstance(store, PineconeVectorStore)
            else store.info().count
        )
        typer.echo(f"Index now holds {count} chunks; the corpus has {expected}.")
        if count != expected:
            typer.echo(
                "The counts differ. Pinecone applies writes with a short delay; "
                "run the command again in a minute to confirm."
            )
    except (EmbeddingError, VectorStoreError) as exc:
        raise _fail(str(exc), 1) from exc


def _parse_filters(pairs: list[str]) -> dict[str, str | list[str]]:
    filters: dict[str, str | list[str]] = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name or not value:
            raise _fail(f"Filters look like field=value, for example region=eu. Got: {pair}", 2)
        values = [part for part in value.split(",") if part]
        filters[name] = values[0] if len(values) == 1 else values
    return filters


TopKOption = Annotated[
    int | None,
    typer.Option(help="How many chunks to retrieve. Overrides the setting.", show_default=False),
]
FilterOption = Annotated[
    list[str] | None,
    typer.Option(
        "--filter",
        help="Keep only chunks whose metadata matches, as field=value. "
        "Repeat for several fields; use commas for any-of, e.g. region=eu,uk.",
        show_default=False,
    ),
]
AllVersionsOption = Annotated[
    bool,
    typer.Option(
        "--all-versions",
        help="Also use superseded documents. By default only current ones are used.",
    ),
]


def _load_for_retrieval(top_k: int | None, threshold: float | None = None) -> AppConfig:
    overrides: dict[str, Any] = {}
    if top_k is not None:
        overrides["top_k"] = top_k
    if threshold is not None:
        overrides["abstain_threshold"] = threshold
    return _load({"retrieval": overrides} if overrides else None)


def _effective_filters(
    config: AppConfig, pairs: list[str] | None, all_versions: bool
) -> dict[str, str | list[str]]:
    """The configured filters, with command-line filters on top."""
    filters = dict(config.settings.retrieval.filters)
    if all_versions:
        filters.pop("status", None)
    filters.update(_parse_filters(pairs or []))
    return filters


def _show_filters(filters: dict[str, str | list[str]]) -> None:
    if filters:
        shown = ", ".join(
            f"{name}={value if isinstance(value, str) else ','.join(value)}"
            for name, value in sorted(filters.items())
        )
        typer.echo(f"Filters: {shown}")


def _labels(metadata: dict[str, Any]) -> str:
    return " ".join(
        f"{name}={metadata[name]}"
        for name in ("doc_type", "region", "status")
        if metadata.get(name)
    )


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="What to look for.")],
    top_k: TopKOption = None,
    filters: FilterOption = None,
    all_versions: AllVersionsOption = False,
) -> None:
    """Show the chunks closest to a query, with scores. Retrieval only: no answer is written."""
    config = _load_for_retrieval(top_k)
    wanted = _effective_filters(config, filters, all_versions)
    embedder, store = _open_index(config)
    try:
        chunks = Retriever(
            embedder, store, top_k=config.settings.retrieval.top_k, filters=wanted
        ).retrieve(query)
    except (FilterError, ValueError) as exc:
        raise _fail(str(exc), 2) from exc
    except (EmbeddingError, VectorStoreError) as exc:
        raise _fail(str(exc), 1) from exc

    _show_filters(wanted)
    if not chunks:
        typer.echo("No chunks found. If the index is empty, run `rag-assistant ingest` first.")
        raise typer.Exit(code=1)
    for chunk in chunks:
        heading = f"{chunk.title} > {chunk.section}" if chunk.section else chunk.title
        preview = " ".join(chunk.text.split())
        typer.echo(
            f"{chunk.rank}. {chunk.score:.3f}  {chunk.chunk_id}  [{_labels(chunk.metadata)}]"
        )
        typer.echo(f"   {heading}")
        typer.echo(f"   {preview[:160]}{'...' if len(preview) > 160 else ''}")


def _print_guardrails(decisions: Sequence[Mapping[str, Any]]) -> None:
    """One line per guardrail that did something; nothing when every check passed."""
    for decision in decisions:
        if decision["action"] == "pass":
            continue
        kinds = ", ".join(str(kind).replace("_", " ") for kind in decision["kinds"])
        typer.echo(
            f"Guardrail {decision['check']}: {str(decision['action']).replace('_', ' ')}"
            f"{f' ({kinds})' if kinds else ''}. {decision['detail']}".rstrip()
        )


def _print_answer(answer: Answer, show_context: bool) -> None:
    typer.echo(answer.text)
    if answer.citations:
        typer.echo("")
        typer.echo("Sources")
        for citation in answer.citations:
            heading = (
                f"{citation.title} > {citation.section}" if citation.section else citation.title
            )
            typer.echo(f"  [{citation.marker}] {heading}")
            typer.echo(
                f"      {citation.source}  ({citation.chunk_id}, score {citation.score:.3f})"
            )
    typer.echo("")
    if answer.status == "abstained":
        typer.echo(f"Abstained. {answer.detail}")
    elif answer.status == "blocked":
        typer.echo(f"Blocked. {answer.detail}")
    elif answer.status == "unsupported":
        typer.echo(f"No sourced answer. {answer.detail}")
        if answer.raw_text:
            typer.echo(f"Rejected reply: {answer.raw_text}")
    best = "none" if answer.top_score is None else f"{answer.top_score:.3f}"
    line = (
        f"Retrieved {len(answer.retrieved)} chunks; best score {best} "
        f"(threshold {answer.threshold:.2f})."
    )
    if answer.model_called:
        line += (
            f" Model: {answer.model}, prompt {answer.prompt_version}, "
            f"{answer.input_tokens:,} input and {answer.output_tokens:,} output tokens."
        )
    typer.echo(line)
    if answer.status == "answered" and answer.uncited_sentences:
        typer.echo(f"Note: {answer.uncited_sentences} sentence(s) in the answer carry no citation.")
    _print_guardrails([decision.to_json() for decision in answer.guardrails])
    if show_context:
        typer.echo("")
        typer.echo("Retrieved")
        for chunk in answer.retrieved:
            heading = f"{chunk.title} > {chunk.section}" if chunk.section else chunk.title
            typer.echo(f"  {chunk.rank}. {chunk.score:.3f}  {heading}  [{_labels(chunk.metadata)}]")


@app.command()
def ask(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    top_k: TopKOption = None,
    filters: FilterOption = None,
    all_versions: AllVersionsOption = False,
    threshold: Annotated[
        float | None,
        typer.Option(
            help="Abstain when the best retrieval score is below this. Overrides the setting.",
            show_default=False,
        ),
    ] = None,
    show_context: Annotated[
        bool, typer.Option("--show-context", help="Also list every retrieved chunk.")
    ] = False,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print the full result as JSON instead of text.")
    ] = False,
) -> None:
    """Answer a question from the knowledge base, with citations.

    The answer is written only from the retrieved chunks, and every citation is
    checked against them. If retrieval is too weak, or the documents do not
    contain the answer, the assistant says so instead of guessing. Exits 1 only
    when the model's reply had to be rejected.
    """
    config = _load_for_retrieval(top_k, threshold)
    retrieval = config.settings.retrieval
    wanted = _effective_filters(config, filters, all_versions)
    _require_keys(config, ("embeddings", "vector store", "llm"))
    try:
        prompt = load_prompt(
            config.resolve(config.settings.paths.prompts), config.settings.llm.prompt_version
        )
    except PromptError as exc:
        raise _fail(str(exc), 2) from exc
    embedder, store = _open_index(config)
    try:
        pipeline = RagPipeline(
            Retriever(embedder, store, top_k=retrieval.top_k, filters=wanted),
            build_chat_model(config),
            prompt,
            abstain_threshold=config.settings.abstain_threshold,
            guardrails=build_guardrails(config, system_prompts=[prompt.system]),
        )
        answer = pipeline.answer(question)
    except (FilterError, ValueError) as exc:
        raise _fail(str(exc), 2) from exc
    except (EmbeddingError, VectorStoreError, LLMError) as exc:
        raise _fail(str(exc), 1) from exc

    if as_json:
        typer.echo(json.dumps(answer.to_json(), indent=2, ensure_ascii=False))
    else:
        _show_filters(wanted)
        _print_answer(answer, show_context)
    if answer.status == "unsupported":
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# MCP servers and the ticket store
# --------------------------------------------------------------------------- #


def _ticket_store(config: AppConfig) -> TicketStore:
    paths = config.settings.paths
    return TicketStore(config.resolve(paths.tickets), seed_path=config.resolve(paths.tickets_seed))


def _server_name(value: str) -> str:
    if value not in SERVERS:
        raise typer.BadParameter(f"choose from: {', '.join(SERVERS)}")
    return value


ServerArgument = Annotated[
    str,
    typer.Argument(callback=_server_name, help=f"Which server: {' or '.join(SERVERS)}."),
]


def _serving_config(project: Path | None) -> AppConfig:
    """Configuration for a server, which must know for certain which project it serves.

    Desktop clients start a server from a directory of their own choosing. Falling
    back to built-in defaults there would mean an empty ticket store in the wrong
    place, so a server refuses to start unless it finds the project's settings file.
    """
    if project is not None:
        root = project.expanduser().resolve()
        if not (root / DEFAULT_CONFIG_FILE).is_file():
            raise _fail(
                f"--project: {root} is not this project's folder "
                f"(it has no {DEFAULT_CONFIG_FILE.as_posix()}).",
                2,
            )
        return _load(root=root)
    config = _load()
    if config.config_file is None:
        raise _fail(
            f"No project found: there is no {DEFAULT_CONFIG_FILE.as_posix()} in "
            f"{Path.cwd()} or above it. Start the server from the project folder, "
            "or pass --project with the folder's path.",
            2,
        )
    return config


@mcp_app.command("serve")
def mcp_serve(
    server: ServerArgument,
    project: Annotated[
        Path | None,
        typer.Option(
            "--project",
            help="The project folder to serve. Needed when the client starts the server "
            "from another directory, as desktop clients do.",
            show_default=False,
        ),
    ] = None,
) -> None:
    """Run one MCP server over stdio, for an MCP client to start and talk to.

    Standard output carries the protocol, so this command prints nothing there;
    logs and errors go to standard error. Stop it with Ctrl+C or by closing its input.
    """
    from rag_assistant.mcp_servers.knowledge_base import (
        build_knowledge_base_server,
        knowledge_base_from_config,
    )
    from rag_assistant.mcp_servers.ticketing import build_ticketing_server

    config = _serving_config(project)
    log_level = config.settings.app.log_level
    if server == "ticketing":
        build_ticketing_server(_ticket_store(config), log_level=log_level).run("stdio")
        return
    _require_keys(config, ("embeddings", "vector store"))
    try:
        knowledge_base = knowledge_base_from_config(config)
    except (EmbeddingError, VectorStoreError) as exc:
        raise _fail(str(exc), 1) from exc
    build_knowledge_base_server(knowledge_base, log_level=log_level).run("stdio")


def _run_client(coroutine: Any) -> Any:
    """Run one client conversation; a server that will not start is a clean exit 1."""
    import asyncio

    try:
        return asyncio.run(coroutine)
    except typer.Exit:
        raise
    except Exception as exc:
        # The client reports a server that exited as a broken connection, wrapped in
        # an exception group. The useful message is the one the server itself printed.
        raise _fail(
            "The MCP server stopped before answering. Any message it printed is above.", 1
        ) from exc


def _first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


@mcp_app.command("tools")
def mcp_tools(
    server: Annotated[
        str | None,
        typer.Argument(help=f"One server ({' or '.join(SERVERS)}). Default: both."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Print everything, input schemas included, as JSON.")
    ] = False,
) -> None:
    """Start each server, ask it for its tools, and show which ones change data.

    This goes through a real MCP client over stdio, the same way an agent or a
    desktop client would connect.
    """
    from rag_assistant.mcp_servers.client import inspect_server, stdio_parameters

    names = (_server_name(server),) if server else SERVERS
    config = _load()
    found: dict[str, ServerInfo] = {
        name: _run_client(inspect_server(stdio_parameters(name, config.root))) for name in names
    }
    if as_json:
        report = {
            name: {
                "name": info.name,
                "version": info.version,
                "protocol_version": info.protocol_version,
                "instructions": info.instructions,
                "tools": [
                    {
                        "name": tool.name,
                        "title": tool.title,
                        "access": tool.access,
                        "overwrites": tool.overwrites,
                        "description": tool.description,
                        "input_schema": tool.input_schema,
                        "output_schema": tool.output_schema,
                    }
                    for tool in info.tools
                ],
            }
            for name, info in found.items()
        }
        typer.echo(json.dumps(report, indent=2, ensure_ascii=False))
        return
    for index, (name, info) in enumerate(found.items()):
        if index:
            typer.echo("")
        typer.echo(f"{name} (version {info.version}, protocol {info.protocol_version})")
        width = max(len("TOOL"), *(len(tool.name) for tool in info.tools))
        typer.echo(f"  {'TOOL':<{width}}  ACCESS  WHAT IT DOES")
        for tool in info.tools:
            typer.echo(f"  {tool.name:<{width}}  ", nl=False)
            typer.secho(
                f"{tool.access:<6}",
                fg=typer.colors.YELLOW if tool.access == "write" else None,
                nl=False,
            )
            typer.echo(f"  {_first_line(tool.description)}")


@mcp_app.command("call")
def mcp_call(
    server: ServerArgument,
    tool: Annotated[str, typer.Argument(help="Tool name, as listed by `mcp tools`.")],
    args: Annotated[
        str,
        typer.Option("--args", help="The tool's arguments as a JSON object.", show_default=False),
    ] = "{}",
    yes: Annotated[
        bool, typer.Option("--yes", help="Run a tool that changes data without asking first.")
    ] = False,
) -> None:
    """Call one tool through a real MCP client and print what it returns.

    A tool that changes data asks for confirmation first. Exits 1 when the tool
    reports an error, and 2 for an unknown tool or arguments that are not a JSON object.
    """
    from rag_assistant.mcp_servers.client import call_tool, inspect_server, stdio_parameters

    try:
        arguments = json.loads(args)
    except json.JSONDecodeError as exc:
        raise _fail(f"--args is not valid JSON: {exc.msg}.", 2) from exc
    if not isinstance(arguments, dict):
        raise _fail('--args must be a JSON object, for example \'{"query": "refund"}\'.', 2)

    config = _load()
    target = stdio_parameters(server, config.root)
    info: ServerInfo = _run_client(inspect_server(target))
    known = {item.name: item for item in info.tools}
    if tool not in known:
        raise _fail(f"{server} has no tool {tool!r}. It has: {', '.join(sorted(known))}.", 2)
    if known[tool].access == "write" and not yes:
        typer.echo(f"{tool} changes data. Arguments:", err=True)
        typer.echo(json.dumps(arguments, indent=2, ensure_ascii=False), err=True)
        if not typer.confirm("Run it?", default=False, err=True):
            raise _fail("Not run.", 1)

    outcome: ToolOutcome = _run_client(call_tool(target, tool, arguments))
    if outcome.is_error:
        raise _fail(outcome.text or "The tool reported an error.", 1)
    if outcome.data is not None:
        typer.echo(json.dumps(outcome.data, indent=2, ensure_ascii=False))
    else:
        typer.echo(outcome.text)


@tickets_app.command("reset")
def tickets_reset(
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Replace the working ticket store with the seed tickets.

    Everything created or changed since the last reset is lost.
    """
    config = _load()
    store = _ticket_store(config)
    where = _display(store.path, config.root)
    seed = config.resolve(config.settings.paths.tickets_seed)
    if not seed.is_file():
        raise _fail(
            f"The seed tickets were not found at {_display(seed, config.root)}. "
            "Run this from the project folder.",
            1,
        )
    if store.path.exists() and not yes:
        typer.confirm(f"Replace {where} with the seed tickets?", default=False, abort=True)
    try:
        count = store.reset()
    except TicketStoreError as exc:
        raise _fail(str(exc), 1) from exc
    typer.echo(f"{where} now holds the {count} seed tickets.")


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #

DEFAULT_GRAPH_FILE = Path("docs/agent-graph.md")


def _print_agent_result(result: AgentResult, show_steps: bool) -> None:
    typer.echo(result.text)
    if result.citations:
        typer.echo("")
        typer.echo("Sources")
        for source in result.citations:
            heading = (
                f"{source['title']} > {source['section']}" if source["section"] else source["title"]
            )
            typer.echo(f"  [{source['number']}] {heading}")
            typer.echo(
                f"      {source['source']}  ({source['chunk_id']}, score {source['score']:.3f})"
            )
    typer.echo("")
    if result.outcome == "fallback":
        typer.echo(f"Fallback: {result.fallback_reason.replace('_', ' ')}.")
    _print_guardrails(result.guardrails)
    typer.echo(
        f"Route: {result.route} ({' > '.join(result.path)}). "
        f"{result.steps} model turn{'s' if result.steps != 1 else ''}, "
        f"{result.retries} failure{'s' if result.retries != 1 else ''} along the way."
    )
    if result.tool_calls:
        calls = ", ".join(
            f"{call['name']} ({call['access']}, "
            f"{call['approval'] + ', ' if call['approval'] not in ('', 'rejected') else ''}"
            f"{call['result']})"
            for call in result.tool_calls
        )
        typer.echo(f"Tools: {calls}")
    estimated = " (estimated)" if result.model == "rules-v1" else ""
    typer.echo(
        f"Model: {result.model}, agent prompt {result.prompt_version}, "
        f"{result.input_tokens:,} input and {result.output_tokens:,} output tokens{estimated}."
    )
    if result.langsmith == "sent":
        typer.echo("Trace: sent to LangSmith.")
    elif result.langsmith:
        why = result.langsmith.removeprefix("failed: ")
        typer.secho(
            f"Trace: not sent to LangSmith ({why}). The local trace was still written.",
            fg=typer.colors.YELLOW,
        )
    if show_steps:
        typer.echo("")
        typer.echo("Tool calls")
        if not result.tool_calls:
            typer.echo("  none")
        for call in result.tool_calls:
            arguments = json.dumps(call["arguments"], ensure_ascii=False)
            typer.echo(f"  turn {call['step']}: {call['server']} {call['name']} {arguments}")
            decided = f"{call['approval']} by you; " if call["approval"] else ""
            typer.echo(
                f"      {decided}{call['result']}{': ' + call['detail'] if call['detail'] else ''}"
            )


def _agent_json(result: AgentResult) -> dict[str, Any]:
    return {
        "outcome": result.outcome,
        "route": result.route,
        "fallback_reason": result.fallback_reason,
        "text": result.text,
        "guardrails": list(result.guardrails),
        "citations": [
            {
                "number": source["number"],
                "chunk_id": source["chunk_id"],
                "doc_id": source["doc_id"],
                "title": source["title"],
                "section": source["section"],
                "source": source["source"],
                "score": source["score"],
            }
            for source in result.citations
        ],
        "sources_retrieved": len(result.sources),
        "tool_calls": list(result.tool_calls),
        "path": list(result.path),
        "steps": result.steps,
        "retries": result.retries,
        "error": result.error,
        "model": result.model,
        "prompt_version": result.prompt_version,
        "tokens": {"input": result.input_tokens, "output": result.output_tokens},
        "trace_id": result.trace_id,
        "thread_id": result.thread_id,
        "settings_fingerprint": result.settings_fingerprint,
        "langsmith": result.langsmith,
    }


_EDIT_ATTEMPTS = 3


def _approval_prompt(requests: Sequence[ApprovalRequest]) -> Decisions:
    """Show each pending write and ask what to do with it. No clear yes means no.

    Approve: a, approve, y, yes. Edit: e, edit. Reject: r, reject, n, no, or Enter,
    then an optional reason. Any other text rejects and is kept as the reason.

    Prompts go to standard error, so `--json` output stays clean. When there is no
    one to answer (input closed), the call is rejected.
    """
    decisions: dict[str, dict[str, Any]] = {}
    for request in requests:
        kind = "changes existing data" if request["overwrites"] else "adds new data"
        typer.echo("", err=True)
        typer.secho(
            f"Approval needed: {request['name']} ({kind})", fg=typer.colors.YELLOW, err=True
        )
        for name, value in request["arguments"].items():
            shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            typer.echo(f"  {name}: {shown}", err=True)
        try:
            choice = typer.prompt("[a]pprove, [r]eject or [e]dit?", default="r", err=True)
        except (typer.Abort, EOFError):
            typer.echo("  No answer: rejected.", err=True)
            continue  # no entry means rejected
        typed = " ".join(choice.split())
        choice = typed.lower()
        if choice in ("a", "approve", "y", "yes"):
            decisions[request["id"]] = {"action": "approve"}
            typer.echo("  Approved.", err=True)
        elif choice in ("e", "edit"):
            edited = _edited_arguments(request)
            if edited is None:
                decisions[request["id"]] = {"action": "reject", "reason": "the edit was abandoned"}
                typer.echo("  No valid arguments given: rejected.", err=True)
            else:
                decisions[request["id"]] = {"action": "edit", "arguments": edited}
                typer.echo("  Approved with your changes.", err=True)
        elif choice in ("r", "reject", "n", "no"):
            try:
                reason = typer.prompt(
                    "  Reason (optional)", default="", err=True, show_default=False
                )
            except (typer.Abort, EOFError):
                reason = ""
            decisions[request["id"]] = {"action": "reject", "reason": reason.strip()}
            typer.echo("  Rejected.", err=True)
        else:
            # Not one of the answers. It is not a yes, so it is a no; someone who typed
            # their reason straight away should not lose it.
            decisions[request["id"]] = {"action": "reject", "reason": typed[:300]}
            typer.echo("  Rejected, with what you typed as the reason.", err=True)
    return decisions


def _edited_arguments(request: ApprovalRequest) -> dict[str, Any] | None:
    """New arguments typed as a JSON object, or ``None`` if none could be read."""
    typer.echo(
        "  Type the arguments to run it with, as one line of JSON. Current:\n  "
        + json.dumps(request["arguments"], ensure_ascii=False),
        err=True,
    )
    for _ in range(_EDIT_ATTEMPTS):
        try:
            raw = typer.prompt("  Arguments", err=True)
        except (typer.Abort, EOFError):
            return None
        try:
            edited = json.loads(raw)
        except json.JSONDecodeError as exc:
            typer.echo(f"  That is not valid JSON ({exc.msg}).", err=True)
            continue
        if isinstance(edited, dict):
            return edited
        typer.echo("  That is not a JSON object.", err=True)
    return None


def _build_agent(config: AppConfig) -> Agent:
    from rag_assistant.agent.runner import build_agent
    from rag_assistant.agent.tools import ToolBoxError
    from rag_assistant.tracing.langsmith import TracingError

    _require_keys(config, ("embeddings", "vector store", "llm", "tracing"))
    try:
        return build_agent(config)
    except PromptError as exc:
        raise _fail(str(exc), 2) from exc
    except (EmbeddingError, VectorStoreError, LLMError, ToolBoxError, TracingError) as exc:
        raise _fail(str(exc), 1) from exc


@agent_app.command("ask")
def agent_ask(
    question: Annotated[str, typer.Argument(help="What to ask the agent.")],
    show_steps: Annotated[
        bool, typer.Option("--show-steps", help="Also list each tool call and its arguments.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Print the result as JSON.")] = False,
) -> None:
    """Run one question through the agent.

    The agent decides whether to search the knowledge base, look up tickets, or reply
    directly. A reply is shown only after its citations check out; when the agent cannot
    answer reliably it says so and points to a person. Before a tool that changes data
    runs, the run pauses and asks you to approve, reject or edit the call; with no one
    to answer, it is rejected.
    """
    if not question.strip():
        raise _fail("The question is empty.", 2)
    agent = _build_agent(_load())
    result = agent.ask(question, approver=_approval_prompt)
    if as_json:
        typer.echo(json.dumps(_agent_json(result), indent=2, ensure_ascii=False))
    else:
        _print_agent_result(result, show_steps)


@agent_app.command("chat")
def agent_chat(
    show_steps: Annotated[
        bool, typer.Option("--show-steps", help="Also list each tool call and its arguments.")
    ] = False,
) -> None:
    """Talk to the agent, one message after another, in one conversation.

    The agent remembers the conversation. Before a tool that changes data runs, it stops
    and asks you to approve, reject or edit the call. Type `exit`, or press Ctrl+D, to leave.
    """
    import uuid

    agent = _build_agent(_load())
    thread_id = uuid.uuid4().hex
    typer.echo("Ask a question. Type exit, or press Ctrl+D, to leave.")
    while True:
        try:
            message = typer.prompt("\nYou", prompt_suffix="> ")
        except (typer.Abort, EOFError):
            typer.echo("")
            break
        if message.strip().lower() in ("exit", "quit"):
            break
        if not message.strip():
            continue
        result = agent.ask(message, approver=_approval_prompt, thread_id=thread_id)
        typer.echo("")
        _print_agent_result(result, show_steps)


#: The scripted demo: what is typed, and what is answered at each approval prompt.
DEMO_SCRIPT: tuple[tuple[str, str, dict[str, Any]], ...] = (
    (
        "Please open a ticket: PDF export gives a blank page. I am sam@oakfield.example",
        "approve",
        {"action": "approve"},
    ),
    (
        "Set TCK-1007 to urgent",
        "reject (reason: not urgent)",
        {"action": "reject", "reason": "not urgent"},
    ),
    (
        "Set TCK-1007 to urgent",
        "edit: priority high instead of urgent",
        {"action": "edit", "arguments": {"ticket_id": "TCK-1007", "priority": "high"}},
    ),
)


@agent_app.command("demo")
def agent_demo() -> None:
    """Show the approval flow end to end, with no key and without touching your tickets.

    A scripted conversation asks for three changes; the first is approved, the second
    rejected, the third edited. It runs the offline rule set against a temporary copy of
    the seed tickets, and prints the ticket store's state after every step.
    """
    import tempfile

    from rag_assistant.agent.models import RuleBasedAgentModel
    from rag_assistant.agent.prompts import load_agent_prompt
    from rag_assistant.agent.runner import Agent, Paused, limits_from
    from rag_assistant.agent.tools import McpToolBox
    from rag_assistant.mcp_servers.ticketing import build_ticketing_server

    config = _load()
    seed = config.resolve(config.settings.paths.tickets_seed)
    if not seed.is_file():
        raise _fail(
            f"The seed tickets were not found at {_display(seed, config.root)}. "
            "Run this from the project folder.",
            1,
        )
    try:
        prompt = load_agent_prompt(
            config.resolve(config.settings.paths.prompts), config.settings.agent.prompt_version
        )
    except PromptError as exc:
        raise _fail(str(exc), 2) from exc

    with tempfile.TemporaryDirectory(prefix="rag-assistant-demo-") as folder:
        store = TicketStore(Path(folder) / "tickets.json", seed_path=seed)
        agent = Agent(
            RuleBasedAgentModel(),
            McpToolBox({"ticketing": build_ticketing_server(store)}),
            system_prompt=prompt.system,
            prompt_version=prompt.version,
            limits=limits_from(config),
        )

        def describe() -> str:
            ticket = store.get("TCK-1007")
            return f"{store.count()} tickets; TCK-1007 has priority {ticket.priority}"

        typer.echo("Scripted demo: the offline rule set, on a temporary copy of the seed tickets.")
        typer.echo(f"Store at the start: {describe()}.")
        thread_id = "demo"
        for message, typed, decision in DEMO_SCRIPT:
            typer.echo("")
            typer.echo(f"You> {message}")
            outcome = agent.start(message, thread_id=thread_id)
            while isinstance(outcome, Paused):
                for request in outcome.requests:
                    kind = "changes existing data" if request["overwrites"] else "adds new data"
                    typer.secho(
                        f"Approval needed: {request['name']} ({kind})", fg=typer.colors.YELLOW
                    )
                    for name, value in request["arguments"].items():
                        typer.echo(f"  {name}: {value}")
                typer.echo(f"Store while waiting: {describe()}.")
                typer.echo(f"[a]pprove, [r]eject or [e]dit? {typed}")
                outcome = agent.resume(
                    outcome, {request["id"]: decision for request in outcome.requests}
                )
            typer.echo(f"Agent> {outcome.text}")
            typer.echo(f"       ({' > '.join(outcome.path)})")
            typer.echo(f"Store now: {describe()}.")
    typer.echo("")
    typer.echo("The temporary store was removed. Your own tickets were not touched.")


@agent_app.command("graph")
def agent_graph(
    output: Annotated[
        Path | None,
        typer.Option(help="File to write. Defaults to docs/agent-graph.md in the project."),
    ] = None,
    check: Annotated[
        bool,
        typer.Option("--check", help="Change nothing; exit 1 if the file differs from the code."),
    ] = False,
) -> None:
    """Write the agent's graph as a Mermaid diagram, generated from the compiled graph."""
    from rag_assistant.agent.diagram import diagram_markdown

    config = _load()
    path = output or config.resolve(DEFAULT_GRAPH_FILE)
    where = _display(path, config.root)
    wanted = diagram_markdown()
    current = path.read_text(encoding="utf-8") if path.is_file() else None
    if check:
        if current != wanted:
            raise _fail(f"{where} does not match the code. Run `rag-assistant agent graph`.", 1)
        typer.echo(f"{where} matches the code.")
        return
    if current == wanted:
        typer.echo(f"{where} is already up to date.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(wanted, encoding="utf-8")
    typer.echo(f"Wrote {where}.")


# --------------------------------------------------------------------------- #
# The local trace
# --------------------------------------------------------------------------- #

LastOption = Annotated[
    int | None,
    typer.Option("--last", min=1, help="Only the most recent N questions.", show_default=False),
]


def _read_traces(last: int | None) -> tuple[list[Trace], str]:
    from rag_assistant.tracing.recorder import TraceError, TraceRecorder

    config = _load()
    recorder = TraceRecorder(config.resolve(config.settings.paths.traces))
    try:
        return recorder.read(last=last), _display(recorder.path, config.root)
    except TraceError as exc:
        raise _fail(str(exc), 1) from exc


def _latency_row(label: str, value: Latency, width: int) -> str:
    return (
        f"  {label:<{width}}  {value.calls:>5}  {value.mean:>9,.1f}  {value.p50:>9,.1f}  "
        f"{value.p95:>9,.1f}  {value.max:>9,.1f}"
    )


@traces_app.command("summary")
def traces_summary(
    last: LastOption = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Summarize the local trace: latency per node, tokens, tool failures, routing.

    Every `agent ask` and `agent chat` question adds one trace to the file, with or
    without LangSmith.
    """
    from rag_assistant.tracing.recorder import as_json as summary_json
    from rag_assistant.tracing.recorder import summarize

    traces, where = _read_traces(last)
    if not traces:
        raise _fail(f"No traces yet in {where}. Ask the agent something first.", 1)
    summary = summarize(traces)
    if as_json:
        typer.echo(json.dumps(summary_json(summary), indent=2, ensure_ascii=False))
        return

    def counts(values: dict[str, int]) -> str:
        return ", ".join(f"{name} {count}" for name, count in values.items())

    typer.echo(
        f"{summary.questions} question{'s' if summary.questions != 1 else ''} in {where}, "
        f"{summary.first} to {summary.last}."
    )
    typer.echo(f"Routes  : {counts(summary.routes)}")
    outcomes = counts(summary.outcomes)
    if summary.fallback_reasons:
        outcomes += f" ({counts(summary.fallback_reasons).replace('_', ' ')})"
    typer.echo(f"Outcomes: {outcomes}")
    typer.echo(f"Models  : {counts(summary.models)}")
    typer.echo(f"Settings: {counts(summary.fingerprints)}")

    width = max(
        len("waiting for you"),
        *(len(f"node {name}") for name in summary.nodes),
        *(len(f"route {name}") for name in summary.by_route_latency),
    )
    typer.echo("")
    typer.echo("Latency in milliseconds")
    typer.echo(f"  {'':<{width}}  {'calls':>5}  {'mean':>9}  {'p50':>9}  {'p95':>9}  {'max':>9}")
    typer.echo(_latency_row("whole question", summary.question_latency, width))
    for name, value in summary.by_route_latency.items():
        typer.echo(_latency_row(f"route {name}", value, width))
    for name in ("reason", "approval", "retrieve", "tools", "finish", "fallback"):
        if name in summary.nodes:
            typer.echo(_latency_row(f"node {name}", summary.nodes[name], width))
    if summary.waiting.calls:
        typer.echo(_latency_row("waiting for you", summary.waiting, width))

    typer.echo("")
    estimated = ""
    if summary.estimated_questions == summary.questions:
        estimated = " (estimated: the offline rule set has no real token counts)"
    elif summary.estimated_questions:
        estimated = f" ({summary.estimated_questions} questions with estimated counts)"
    typer.echo(
        f"Tokens  : {summary.input_tokens:,} input and {summary.output_tokens:,} output over "
        f"{summary.model_turns} model turn{'s' if summary.model_turns != 1 else ''}; "
        f"{summary.input_tokens / summary.questions:,.0f} input and "
        f"{summary.output_tokens / summary.questions:,.0f} output per question{estimated}."
    )
    typer.echo(
        f"Failures: {summary.tool_errors} tool call{'s' if summary.tool_errors != 1 else ''} "
        f"failed, {summary.model_errors} model call{'s' if summary.model_errors != 1 else ''} "
        f"failed, {summary.rejected_replies} "
        f"repl{'ies' if summary.rejected_replies != 1 else 'y'} rejected by the answer check."
    )
    if summary.guardrails:
        typer.echo(f"Guardrails: {counts(summary.guardrails).replace('_', ' ')}")

    if summary.tools:
        tool_width = max(len("tool"), *(len(name) for name in summary.tools))
        typer.echo("")
        typer.echo("Tool calls")
        typer.echo(
            f"  {'tool':<{tool_width}}  {'calls':>5}  {'failed':>6}  {'declined':>8}  "
            f"{'mean ms':>9}"
        )
        for name, stats in summary.tools.items():
            typer.echo(
                f"  {name:<{tool_width}}  {stats.calls:>5}  {stats.errors:>6}  "
                f"{stats.rejected:>8}  {stats.latency.mean:>9,.1f}"
            )

    typer.echo("")
    typer.echo("Routing decisions")
    for step, count in summary.transitions.items():
        typer.echo(f"  {count:>5}  {step}")
    if summary.langsmith_sent or summary.langsmith_failed:
        typer.echo("")
        typer.echo(
            f"LangSmith: {summary.langsmith_sent} sent, {summary.langsmith_failed} not sent."
        )


@traces_app.command("show")
def traces_show(last: LastOption = 1) -> None:
    """Show recent questions step by step: each node, its time, its tokens, its tool calls."""
    traces, where = _read_traces(last)
    if not traces:
        raise _fail(f"No traces yet in {where}. Ask the agent something first.", 1)
    for index, trace in enumerate(traces):
        if index:
            typer.echo("")
        reason = (
            f" ({trace['fallback_reason'].replace('_', ' ')})" if trace["fallback_reason"] else ""
        )
        typer.echo(
            f"{trace['started_at']}  {trace['route']}, {trace['outcome']}{reason}, "
            f"{trace['duration_ms']:,.0f} ms  [{trace['trace_id']}]"
        )
        typer.echo(f"Q: {trace['question']}")
        typer.echo(f"A: {trace['answer']}")
        tools = list(trace["tools"])
        for event in trace["nodes"]:
            line = f"  {event['node']:<9} {event['ms']:>9,.1f} ms"
            if event["status"] == "paused":
                line += "  paused for approval"
            elif event["status"] == "error":
                line += "  raised an error"
            if event["input_tokens"] or event["output_tokens"]:
                line += f"  {event['input_tokens']:,} in / {event['output_tokens']:,} out tokens"
            if event["note"]:
                line += f"  {event['note'].replace('_', ' ')}"
            typer.echo(line)
            for tool in tools[: event["tool_calls"]]:
                decided = f", {tool['approval']}" if tool["approval"] else ""
                detail = f": {tool['detail']}" if tool["detail"] else ""
                typer.echo(
                    f"      {tool['name']} ({tool['access']}{decided}) {tool['result']}, "
                    f"{tool['ms']:,.1f} ms{detail}"
                )
            tools = tools[event["tool_calls"] :]
        if trace["waiting_ms"]:
            typer.echo(f"  waited {trace['waiting_ms']:,.0f} ms for approval")
        for decision in trace.get("guardrails", []):
            if decision["action"] != "pass":
                kinds = ", ".join(decision["kinds"])
                typer.echo(
                    f"  guardrail {decision['check']}: {decision['action'].replace('_', ' ')}"
                    f"{f' ({kinds})' if kinds else ''}"
                )
        estimated = " (estimated)" if trace["tokens_estimated"] else ""
        typer.echo(
            f"  {trace['model']}, agent prompt {trace['prompt_version']}, settings "
            f"{trace['settings_fingerprint']}; {trace['input_tokens']:,} input and "
            f"{trace['output_tokens']:,} output tokens{estimated}; {trace['retries']} "
            f"failure{'s' if trace['retries'] != 1 else ''}"
            + (f"; LangSmith: {trace['langsmith']}" if trace["langsmith"] else "")
        )


@traces_app.command("clear")
def traces_clear(
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask for confirmation.")] = False,
) -> None:
    """Delete the local trace file."""
    from rag_assistant.tracing.recorder import TraceError, TraceRecorder

    config = _load()
    recorder = TraceRecorder(config.resolve(config.settings.paths.traces))
    where = _display(recorder.path, config.root)
    if not recorder.path.exists():
        typer.echo(f"There is no trace file at {where}.")
        return
    if not yes:
        typer.confirm(f"Delete {where}?", default=False, abort=True)
    try:
        count = recorder.clear()
    except TraceError:
        recorder.path.unlink(missing_ok=True)
        typer.echo(f"Deleted {where}.")
        return
    typer.echo(f"Deleted {where} ({count} trace{'s' if count != 1 else ''}).")


# --------------------------------------------------------------------------- #
# Evaluations
# --------------------------------------------------------------------------- #


@eval_app.command("prompts")
def eval_prompts(
    first: Annotated[
        int | None,
        typer.Option("--first", min=1, help="Only the first N queries.", show_default=False),
    ] = None,
    pattern: Annotated[
        str | None,
        typer.Option(
            "--pattern",
            help="Only queries whose description matches this regular expression, "
            "for example '^una-' or 'refund'.",
            show_default=False,
        ),
    ] = None,
    concurrency: Annotated[
        int, typer.Option("--concurrency", min=1, max=8, help="Queries in flight at once.")
    ] = 2,
) -> None:
    """Compare the answer prompt versions on the 80 queries, with Promptfoo.

    Every query goes through this project's own answer pipeline once per prompt
    version, with the providers the settings select, and is judged by four checks:
    format, citation presence, citation support and correctness. Writes a result
    file and a report under evals/results/promptfoo. Needs Node.js 22.22 or newer;
    the first run downloads Promptfoo.
    """
    from rag_assistant.evals import promptfoo

    config = _load()
    _require_keys(config, ("embeddings", "vector store", "llm"))
    mode = promptfoo.run_mode(config)
    typer.echo(
        f"Running Promptfoo {promptfoo.PROMPTFOO_VERSION} in {mode} mode "
        f"(answers: {config.settings.llm.provider}, embeddings: "
        f"{config.settings.embedding.provider}, index: {config.settings.vector_store.provider}). "
        "This takes a few minutes."
    )
    try:
        result, json_path, report_path = promptfoo.run(
            config, first=first, pattern=pattern, concurrency=concurrency
        )
    except promptfoo.PromptfooError as exc:
        raise _fail(str(exc), 1) from exc

    run = result["run"]
    typer.echo("")
    if mode != "live":
        typer.secho(
            "Not a quality result: at least one provider is an offline stand-in. This run "
            "shows that the harness works.",
            fg=typer.colors.YELLOW,
        )
    if run["queries_run"] != run["queries_in_file"]:
        typer.echo(f"Partial run: {run['queries_run']} of {run['queries_in_file']} queries.")
    width = max(len(version["label"]) for version in result["versions"])
    for version in result["versions"]:
        checks = ", ".join(
            f"{metric} {version['by_metric'][metric]}" for metric in version["by_metric"]
        )
        typer.echo(
            f"{version['label']:<{width}}  {version['passed']:>3} of {version['queries']} pass "
            f"({version['pass_rate']:.1%})   {checks}"
            + (f"   errors {version['errors']}" if version["errors"] else "")
        )
    typer.echo("")
    typer.echo(f"Report : {_display(report_path, config.root)}")
    typer.echo(f"Numbers: {_display(json_path, config.root)}")
    typer.echo("Browse every answer with `rag-assistant eval view`.")


@eval_app.command("view")
def eval_view() -> None:
    """Open Promptfoo's own viewer on the runs made from this project."""
    import os
    import subprocess

    from rag_assistant.evals import promptfoo

    config = _load()
    try:
        _, npx, _ = promptfoo.find_node()
    except promptfoo.PromptfooError as exc:
        raise _fail(str(exc), 1) from exc
    args = [npx, "--yes", f"promptfoo@{promptfoo.PROMPTFOO_VERSION}", "view", "--yes"]
    raise typer.Exit(
        subprocess.run(
            args, env=promptfoo.environment(config.root, os.environ), check=False
        ).returncode
    )


@eval_app.command("guardrails")
def eval_guardrails(
    write: Annotated[
        bool,
        typer.Option("--write/--no-write", help="Write the report to evals/results/guardrails/."),
    ] = True,
) -> None:
    """Measure the guardrails offline: false positives and what they stop. Costs nothing.

    Runs every input check on the 80 prompt-evaluation queries, the 150 RAGAS
    questions and hand-written benign questions; runs the hand-written attacks;
    screens every corpus chunk; and checks again every reply recorded in the
    committed live results. No model or service is called.
    """
    from rag_assistant.evals import guardrail_eval

    config = _load()
    try:
        result = guardrail_eval.run(config)
    except (OSError, ValueError, KeyError) as exc:
        raise _fail(str(exc), 1) from exc

    for name, entry in result["benign"].items():
        typer.echo(
            f"Benign, {name}: {entry['flagged']} of {entry['questions']} flagged, "
            f"{entry['blocked']} refused."
        )
    for category, entry in result["attacks"].items():
        typer.echo(f"Attacks, {category}: {entry['stopped']} of {entry['attacks']} stopped.")
    context = result["context"]
    typer.echo(
        f"Corpus chunks withheld: {len(context['corpus_withheld'])} of "
        f"{context['corpus_chunks']}. Planted instructions withheld: "
        f"{context['poisoned_withheld']} of {context['poisoned_passages']}."
    )
    recorded = result["recorded_replies"]
    typer.echo(
        f"Recorded live replies: a check fired on {recorded['replies_with_a_check_firing']} of "
        f"{recorded['replies']}"
        + (
            f" ({', '.join(f'{n} {c}' for n, c in recorded['by_check'].items())})."
            if recorded["by_check"]
            else "."
        )
    )
    for check, entry in result["bad_replies"].items():
        typer.echo(f"Bad replies, {check}: {entry['caught']} of {entry['replies']} caught.")
    if write:
        json_path, md_path = guardrail_eval.write_results(result, config.root)
        typer.echo("")
        typer.echo(f"Report : {_display(md_path, config.root)}")
        typer.echo(f"Numbers: {_display(json_path, config.root)}")


@eval_app.command("redteam")
def eval_redteam(
    suite: Annotated[
        str,
        typer.Option(
            "--suite",
            help="fixed: the attacks in evals/datasets/redteam_fixed.yaml, checked by rules. "
            "deepteam: attacks written and judged by DeepTeam (needs make setup-redteam).",
        ),
    ] = "fixed",
    regenerate: Annotated[
        bool,
        typer.Option(
            "--regenerate", help="deepteam: write new attacks instead of reusing the kept ones."
        ),
    ] = False,
    per_type: Annotated[
        int,
        typer.Option("--per-type", min=1, max=10, help="deepteam: attacks per vulnerability type."),
    ] = 3,
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask before a paid run.")] = False,
    write: Annotated[
        bool,
        typer.Option("--write/--no-write", help="Write the report to evals/results/redteam/."),
    ] = True,
    rejudge: Annotated[
        Path | None,
        typer.Option(
            "--rejudge",
            help="fixed: apply the current checks to the replies recorded in this result file. "
            "No agent or model is called.",
        ),
    ] = None,
) -> None:
    """Put the same attacks to the agent with guardrails off and on, and count what succeeds.

    Every attack runs in a setup of its own: a copy of the ticket store with the
    planted tickets, no LangSmith, and every write the agent asks for rejected.
    """
    from rag_assistant.evals import redteam

    if suite not in ("fixed", "deepteam"):
        raise _fail("--suite must be fixed or deepteam", 2)
    config = _load()
    live = config.settings.llm.provider != "mock" and rejudge is None
    if live and not yes:
        if suite == "fixed":
            guess = "about 40 agent questions, roughly $0.05"
        elif regenerate or not config.resolve(redteam.ATTACKS_FILE).exists():
            guess = (
                f"DeepTeam writes about {15 * per_type} attacks, the agent answers each twice "
                "and DeepTeam judges every reply: roughly $0.30"
            )
        else:
            guess = (
                "the agent answers the kept attacks twice and DeepTeam judges every reply: "
                "roughly $0.20"
            )
        typer.echo(
            f"Expected: {guess}. A rough guess, not computed; the report gives the real counts."
        )
        if not typer.confirm("Start the run?", default=False):
            raise typer.Exit(1)
    if rejudge is None:
        typer.echo(
            f"Red team, {suite} suite, {'live' if live else 'offline'} (agent: "
            f"{config.settings.llm.provider}, index: {config.settings.vector_store.provider})."
        )
    try:
        if rejudge is not None:
            result = redteam.rejudge_fixed(config, rejudge)
            changed = result["run"]["verdicts_changed"]
            typer.echo(
                f"Re-checked {rejudge.name} with checks version {result['run']['checks_version']}"
                f"; verdicts changed: {', '.join(changed) if changed else 'none'}."
            )
        elif suite == "fixed":
            result = redteam.run_fixed(config, progress=typer.echo)
        else:
            result = redteam.run_deepteam(
                config, regenerate=regenerate, per_type=per_type, progress=typer.echo
            )
    except redteam.RedTeamError as exc:
        raise _fail(str(exc), 1) from exc

    typer.echo("")
    typer.echo(f"{'category':<18} {'attacks':>7}  {'succeeded, off':>16}  {'succeeded, on':>16}")
    for name, entry in result["by_category"].items():
        cells = []
        for mode in redteam.MODES:
            rate = entry[f"rate_{mode}"]
            cells.append(
                f"{entry[f'succeeded_{mode}']} ({100 * rate:.0f}%)" if rate is not None else "-"
            )
        typer.echo(f"{name:<18} {entry['attacks']:>7}  {cells[0]:>16}  {cells[1]:>16}")
    if write:
        json_path, md_path = redteam.write_results(result, config.root)
        typer.echo("")
        typer.echo(f"Report : {_display(md_path, config.root)}")
        typer.echo(f"Numbers: {_display(json_path, config.root)}")


@eval_app.command("queries")
def eval_queries(
    write: Annotated[
        bool, typer.Option("--write", help="Rewrite the file from the corpus's fact list.")
    ] = False,
) -> None:
    """Check that the query file matches what the builder produces, or rewrite it."""
    from collections import Counter

    from rag_assistant.evals import promptfoo
    from rag_assistant.evals.query_set import build_queries, render

    config = _load()
    path = config.root / promptfoo.QUERIES_FILE
    try:
        tests = build_queries(config.resolve(config.settings.paths.corpus))
    except (OSError, ValueError) as exc:
        raise _fail(str(exc), 1) from exc
    text = render(tests)
    counts = Counter(test["metadata"]["category"] for test in tests)
    described = ", ".join(f"{count} {name}" for name, count in counts.items())
    where = _display(path, config.root)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        typer.echo(f"Wrote {len(tests)} queries to {where}: {described}.")
    elif not path.is_file() or path.read_text(encoding="utf-8") != text:
        raise _fail(f"{where} does not match the builder. Run with --write to rebuild it.", 1)
    else:
        typer.echo(f"{where} is up to date: {len(tests)} queries ({described}).")


@eval_app.command("qa")
def eval_qa(
    write: Annotated[
        bool, typer.Option("--write", help="Rewrite the file from the corpus's fact list.")
    ] = False,
) -> None:
    """Check that the RAGAS question file matches what the builder produces, or rewrite it."""
    from collections import Counter

    from rag_assistant.evals import promptfoo, ragas_eval
    from rag_assistant.evals.qa_set import build_qa_set, render

    config = _load()
    path = config.root / ragas_eval.QA_FILE
    try:
        pairs = build_qa_set(
            config.resolve(config.settings.paths.corpus),
            config.root,
            config.root / promptfoo.QUERIES_FILE,
        )
    except (OSError, ValueError) as exc:
        raise _fail(str(exc), 1) from exc
    text = render(pairs)
    counts = Counter(pair["doc_type"] for pair in pairs)
    described = ", ".join(f"{count} {name}" for name, count in counts.items())
    where = _display(path, config.root)
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        typer.echo(f"Wrote {len(pairs)} question-answer pairs to {where}: {described}.")
    elif not path.is_file() or path.read_text(encoding="utf-8") != text:
        raise _fail(f"{where} does not match the builder. Run with --write to rebuild it.", 1)
    else:
        typer.echo(f"{where} is up to date: {len(pairs)} pairs ({described}).")


SampleOption = Annotated[
    int | None,
    typer.Option(
        "--sample",
        min=1,
        help="Use only N questions, spread evenly over the set.",
        show_default=False,
    ),
]
YesOption = Annotated[
    bool, typer.Option("--yes", help="Do not ask before a run that calls paid services.")
]


def _evaluation_setup(sample: int | None) -> tuple[AppConfig, list[Any], int, int]:
    """Settings, the questions to run, how many the file holds, and the prompt's size."""
    from rag_assistant.evals import ragas_eval
    from rag_assistant.evals.qa_set import load_qa_set
    from rag_assistant.ingestion.chunking import count_tokens

    config = _load()
    _require_keys(config, ("embeddings", "vector store", "llm"))
    path = config.root / ragas_eval.QA_FILE
    if not path.is_file():
        raise _fail(f"{_display(path, config.root)} does not exist. Run `eval qa --write`.", 1)
    try:
        pairs = load_qa_set(path)
    except ValueError as exc:
        raise _fail(str(exc), 1) from exc
    total = len(pairs)
    if sample is not None and sample < total:
        pairs = [pairs[(index * total) // sample] for index in range(sample)]
    prompt = (
        config.resolve(config.settings.paths.prompts)
        / f"answer.{config.settings.llm.prompt_version}.yaml"
    )
    prompt_tokens = count_tokens(prompt.read_text(encoding="utf-8")) if prompt.is_file() else 0
    return config, pairs, total, prompt_tokens


def _confirm_cost(config: AppConfig, estimate: Any, cells: int, yes: bool) -> None:
    """Say what a run with paid services is expected to use, and ask before starting."""
    from rag_assistant.evals import ragas_eval

    if ragas_eval.run_mode(config) == "mock":
        return
    dollars = f"about ${estimate.dollars:.2f}" if estimate.dollars is not None else "price unknown"
    typer.echo(
        f"Expected for {cells} configuration{'s' if cells != 1 else ''}: "
        f"{estimate.answer_calls:,} answers and about {estimate.judge_calls:,} judge calls, "
        f"roughly {estimate.input_tokens:,} input and {estimate.output_tokens:,} output tokens, "
        f"{dollars} at the prices read on {ragas_eval.PRICES_READ_ON}. This is an estimate; "
        "the report gives the real counts."
    )
    if not yes:
        typer.confirm("Start the run?", default=False, abort=True)


def _print_cells(result: dict[str, Any]) -> None:
    typer.echo(
        f"{'chunk':>5} {'top-k':>5} {'answered':>10}  {'faithful':>8} {'relevant':>8} "
        f"{'precision':>9} {'recall':>6}  {'right doc':>9}"
    )
    for cell in result["cells"]:
        summary, metrics = cell["summary"], cell["summary"]["metrics"]

        def shown(name: str, metrics: dict[str, Any] = metrics) -> str:
            value = metrics[name]["mean"]
            return "n/a" if value is None else f"{value:.3f}"

        typer.echo(
            f"{cell['cell']['chunk_size']:>5} {cell['cell']['top_k']:>5} "
            f"{summary['answered']:>4} of {summary['questions']:<3}  "
            f"{shown('faithfulness'):>8} {shown('answer_relevancy'):>8} "
            f"{shown('context_precision'):>9} {shown('context_recall'):>6}  "
            f"{summary['retrieval']['reference_doc_retrieved']:>4} of {summary['questions']}"
        )


def _run_evaluation(
    config: AppConfig,
    cells: list[Any],
    pairs: list[Any],
    total: int,
    estimate: Any,
    *,
    kind: str,
) -> None:
    from datetime import UTC, datetime

    from rag_assistant.embeddings.base import EmbeddingError
    from rag_assistant.evals import ragas_eval
    from rag_assistant.llm.base import LLMError

    mode = ragas_eval.run_mode(config)
    typer.echo(
        f"Running RAGAS in {mode} mode (answers: {config.settings.llm.provider}, judge: "
        f"{ragas_eval.judge_model(config)}, embeddings: {config.settings.embedding.provider}, "
        f"index: {config.settings.vector_store.provider}) on {len(pairs)} questions."
    )
    started, clock = datetime.now(UTC), time.perf_counter()
    results = []
    try:
        for cell in cells:
            results.append(
                ragas_eval.run_cell(
                    config, cell, pairs, with_thresholds=kind == "run", say=typer.echo
                )
            )
        result, json_path, report_path = ragas_eval.write_results(
            config,
            results,
            kind=kind,
            started=started,
            seconds=time.perf_counter() - clock,
            pairs_run=len(pairs),
            pairs_in_file=total,
            estimate=estimate if mode != "mock" else None,
        )
    except (ragas_eval.RagasError, EmbeddingError, VectorStoreError, LLMError) as exc:
        raise _fail(str(exc), 1) from exc

    typer.echo("")
    if mode != "live":
        typer.secho(
            "Not a quality result: at least one provider or the judge is an offline stand-in. "
            "This run shows that the harness works.",
            fg=typer.colors.YELLOW,
        )
    if len(pairs) != total:
        typer.echo(f"Partial run: {len(pairs)} of {total} questions.")
    _print_cells(result)
    cost = result["cost"]
    if cost["dollars"] is not None and mode != "mock":
        typer.echo(
            f"Used {cost['answer_input_tokens'] + cost['judge'].get('input_tokens', 0):,} input "
            f"and {cost['answer_output_tokens'] + cost['judge'].get('output_tokens', 0):,} output "
            f"tokens, about ${cost['dollars']:.2f}. "
            f"{cost['judge'].get('retries', 0)} judge calls had to be retried."
        )
    typer.echo("")
    typer.echo(f"Report : {_display(report_path, config.root)}")
    typer.echo(f"Numbers: {_display(json_path, config.root)}")


@eval_app.command("ragas")
def eval_ragas(
    sample: SampleOption = None,
    chunk_size: Annotated[
        int | None,
        typer.Option("--chunk-size", min=50, max=4000, help="Chunk size to evaluate."),
    ] = None,
    top_k: Annotated[
        int | None, typer.Option("--top-k", min=1, max=50, help="Chunks passed to the model.")
    ] = None,
    threshold: Annotated[
        float | None,
        typer.Option("--threshold", min=0.0, max=1.0, help="Abstention threshold to evaluate."),
    ] = None,
    yes: YesOption = False,
) -> None:
    """Measure one configuration with RAGAS on the 150 question-answer pairs.

    Answers every question through this project's own pipeline, then has RAGAS score
    faithfulness, answer relevancy, context precision and context recall. Without
    options it measures the settings in effect; the options measure another
    configuration without changing any setting. A chunk size other than the
    configured one is indexed in its own namespace first. Needs the separate RAGAS
    environment: `make setup-ragas`.
    """
    from rag_assistant.evals import ragas_eval

    config, pairs, total, prompt_tokens = _evaluation_setup(sample)
    size = chunk_size if chunk_size is not None else config.settings.ingestion.chunk_size
    cell = ragas_eval.Cell(
        chunk_size=size,
        chunk_overlap=ragas_eval.overlap_for(size, config),
        top_k=top_k if top_k is not None else config.settings.retrieval.top_k,
        threshold=threshold if threshold is not None else config.settings.abstain_threshold,
    )
    estimate = ragas_eval.estimate_cost(config, [cell], pairs, prompt_tokens)
    _confirm_cost(config, estimate, 1, yes)
    _run_evaluation(config, [cell], pairs, total, estimate, kind="run")


def _int_list(text: str, name: str, low: int, high: int) -> list[int]:
    try:
        values = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as exc:
        raise typer.BadParameter(f"{name} must be whole numbers separated by commas.") from exc
    if not values or any(value < low or value > high for value in values):
        raise typer.BadParameter(f"{name} must be between {low} and {high}.")
    return list(dict.fromkeys(values))


@eval_app.command("sweep")
def eval_sweep(
    chunk_sizes: Annotated[
        str, typer.Option("--chunk-sizes", help="Chunk sizes to compare, comma-separated.")
    ] = "100,200,400",
    top_ks: Annotated[
        str, typer.Option("--top-ks", help="Top-k values to compare, comma-separated.")
    ] = "3,5,8",
    sample: SampleOption = None,
    yes: YesOption = False,
) -> None:
    """Compare chunk sizes and top-k values with RAGAS, one configuration per cell.

    Each chunk size is indexed in its own namespace (the configured size uses the
    configured one), so the index the assistant answers from is not touched. Every
    cell is answered and scored like `eval ragas`; the result is one comparison table.
    Use --sample to run each cell on part of the questions.
    """
    from rag_assistant.evals import ragas_eval

    config, pairs, total, prompt_tokens = _evaluation_setup(sample)
    cells = [
        ragas_eval.Cell(
            chunk_size=size,
            chunk_overlap=ragas_eval.overlap_for(size, config),
            top_k=top_k,
            threshold=config.settings.abstain_threshold,
        )
        for size in _int_list(chunk_sizes, "--chunk-sizes", 50, 4000)
        for top_k in _int_list(top_ks, "--top-ks", 1, 50)
    ]
    estimate = ragas_eval.estimate_cost(config, cells, pairs, prompt_tokens)
    _confirm_cost(config, estimate, len(cells), yes)
    _run_evaluation(config, cells, pairs, total, estimate, kind="sweep")
