"""Command-line entry point: ``rag-assistant`` or ``python -m rag_assistant``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

from rag_assistant import __version__
from rag_assistant.config import AppConfig, ConfigError, load_config
from rag_assistant.corpus import DEFAULT_SEED, build_corpus, diff_corpus, write_corpus
from rag_assistant.embeddings import Embedder, EmbeddingError, build_embedder
from rag_assistant.ingestion import IngestResult, ManifestError, build_chunks, write_outputs
from rag_assistant.ingestion.sync import apply_sync, plan_sync, planned_requests
from rag_assistant.llm import LLMError, build_chat_model
from rag_assistant.rag import Answer, PromptError, RagPipeline, Retriever, load_prompt
from rag_assistant.readiness import check_services
from rag_assistant.vectorstores import (
    FilterError,
    PineconeVectorStore,
    VectorStore,
    VectorStoreError,
    build_vector_store,
    local_index_path,
)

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


_CHATTY_LOGGERS = ("pinecone", "openai", "httpx", "httpx2", "httpcore", "httpcore2")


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


def _load(overrides: dict[str, Any] | None = None) -> AppConfig:
    """Load configuration for a command; a bad config is a clean exit 2, not a traceback.

    ``overrides`` carries command-line options, which win over files and environment.
    """
    try:
        config = load_config(overrides=overrides)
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
