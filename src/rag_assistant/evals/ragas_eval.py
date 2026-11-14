"""The RAGAS evaluation: answer the 150 questions, have RAGAS score them, report.

RAGAS cannot be installed next to this project's dependencies, so the work is
split in two. This module, in the project's environment, prepares the index for a
configuration, runs the answer pipeline over the question set, and writes the
samples to a file. ``evals/ragas/score.py``, run with the interpreter of a second
environment (``.venv-ragas``), scores them with RAGAS and writes the scores back.
This module then adds what needs no judge (was the right document retrieved, how
many questions were refused), and writes the result files.

A *cell* is one configuration: chunk size, chunk overlap, top-k and abstention
threshold. Chunks of a size other than the configured one are indexed in their
own namespace, so a sweep never touches the index the assistant answers from.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import Any

from rag_assistant.config import AppConfig, load_config
from rag_assistant.embeddings.factory import build_embedder, embedding_model
from rag_assistant.evals.checks import contains_value
from rag_assistant.evals.promptfoo import git_state
from rag_assistant.evals.qa_set import QAPair
from rag_assistant.guardrails import build_guardrails
from rag_assistant.ingestion.chunking import count_tokens
from rag_assistant.ingestion.pipeline import build_chunks
from rag_assistant.ingestion.sync import apply_sync, plan_sync
from rag_assistant.llm.factory import answer_model, build_chat_model
from rag_assistant.rag.pipeline import RagPipeline
from rag_assistant.rag.prompts import load_prompt
from rag_assistant.rag.retriever import Retriever
from rag_assistant.tracing.fingerprint import settings_fingerprint
from rag_assistant.vectorstores.factory import build_vector_store
from rag_assistant.vectorstores.pinecone_store import PineconeVectorStore

QA_FILE = Path("evals/datasets/ragas_qa.jsonl")
SCORER = Path("evals/ragas/score.py")
RESULTS_DIR = Path("evals/results/ragas")
RESULT_FORMAT = 1
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
OVERLAP_SHARE = 0.15  # chunk overlap as a share of chunk size, for sizes other than the default
THRESHOLDS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)

# Prices in US dollars per million tokens, read from the provider's price list on the
# date given. Used only to turn token counts into an estimate; unknown models get none.
PRICES_READ_ON = "2026-11-11"
PRICES: dict[str, tuple[float, float]] = {"claude-haiku-5-5": (0.10, 0.50)}
# The built-in token estimate against Claude's own count: in the Step 10 live runs the
# model counted about 1.33 times the estimate.
CLAUDE_TOKENS_PER_ESTIMATED = 1.33
# Fixed text of each RAGAS 0.4.3 prompt (instructions and examples), in estimated tokens,
# measured from the prompts themselves; and the judge calls each sample costs.
JUDGE_FIXED_TOKENS = {
    "statements": 420,
    "verdicts": 915,
    "question": 345,
    "useful": 1025,
    "recall": 970,
}
# Measured in the Step 11 live runs: 138 to 146 output tokens per judge call (effort low).
JUDGE_OUTPUT_TOKENS_PER_CALL = 150
_MARKER = re.compile(r"\s*\[\d+\]")


class RagasError(RuntimeError):
    """The evaluation could not be run."""


@dataclass(frozen=True)
class Cell:
    chunk_size: int
    chunk_overlap: int
    top_k: int
    threshold: float

    @property
    def label(self) -> str:
        return f"chunk {self.chunk_size}, top-k {self.top_k}"


def overlap_for(chunk_size: int, config: AppConfig) -> int:
    """The configured overlap for the configured size; otherwise the same share of the size."""
    settings = config.settings.ingestion
    if chunk_size == settings.chunk_size:
        return settings.chunk_overlap
    return max(0, round(chunk_size * OVERLAP_SHARE))


def namespace_for(cell: Cell, config: AppConfig) -> str:
    """The configured namespace for the configured chunking; a separate one for any other."""
    settings = config.settings
    same = (cell.chunk_size, cell.chunk_overlap) == (
        settings.ingestion.chunk_size,
        settings.ingestion.chunk_overlap,
    )
    if same:
        return settings.vector_store.namespace
    return f"eval-c{cell.chunk_size}-o{cell.chunk_overlap}"


def cell_config(base: AppConfig, cell: Cell) -> AppConfig:
    """The project's settings with one cell's chunking, namespace, top-k and threshold.

    Only what differs from the project's settings is overridden, so the cell that is
    the configured one has the project's own settings fingerprint.
    """
    settings = base.settings
    overrides: dict[str, dict[str, Any]] = {}
    if (cell.chunk_size, cell.chunk_overlap) != (
        settings.ingestion.chunk_size,
        settings.ingestion.chunk_overlap,
    ):
        overrides["ingestion"] = {
            "chunk_size": cell.chunk_size,
            "chunk_overlap": cell.chunk_overlap,
        }
        overrides["vector_store"] = {"namespace": namespace_for(cell, base)}
    retrieval: dict[str, Any] = {}
    if cell.top_k != settings.retrieval.top_k:
        retrieval["top_k"] = cell.top_k
    if cell.threshold != settings.abstain_threshold:
        retrieval["abstain_threshold"] = cell.threshold
    if retrieval:
        overrides["retrieval"] = retrieval
    return load_config(root=base.root, overrides=overrides) if overrides else base


def run_mode(config: AppConfig) -> str:
    """``live`` when every provider and the judge are hosted, ``mock`` when none is."""
    settings = config.settings
    offline = [
        settings.embedding.provider == "mock",
        settings.vector_store.provider == "local",
        settings.llm.provider == "mock",  # the judge follows the answer model's provider
    ]
    return "mock" if all(offline) else "mixed" if any(offline) else "live"


def judge_model(config: AppConfig) -> str:
    if config.settings.llm.provider == "mock":
        return "stub-overlap-v1"
    return config.settings.evaluation.judge_model or answer_model(config)


# --------------------------------------------------------------------------- #
# Index and samples
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class IndexState:
    namespace: str
    chunks: int
    embedded: int
    embedding_tokens: int


def prepare_index(config: AppConfig) -> IndexState:
    """Bring the cell's namespace up to date with the corpus chunked at the cell's size."""
    settings = config.settings
    chunked = build_chunks(
        config.resolve(settings.paths.corpus),
        root=config.root,
        chunk_size=settings.ingestion.chunk_size,
        chunk_overlap=settings.ingestion.chunk_overlap,
        boilerplate_patterns=settings.ingestion.boilerplate_patterns,
    )
    embedder = build_embedder(config)
    store = build_vector_store(config, dimension=embedder.dimension)
    plan = plan_sync(chunked.chunks, store.fingerprints(), embedder)
    embedded = 0
    if not plan.is_noop:
        embedded = apply_sync(plan, store, embedder).embedded
        if isinstance(store, PineconeVectorStore):
            store.wait_for_count(len(chunked.chunks))
    return IndexState(
        namespace=settings.vector_store.namespace,
        chunks=len(chunked.chunks),
        embedded=embedded,
        embedding_tokens=embedder.usage.tokens,
    )


def build_pipeline(config: AppConfig) -> tuple[RagPipeline, Retriever]:
    settings = config.settings
    embedder = build_embedder(config)
    store = build_vector_store(config, dimension=embedder.dimension)
    retriever = Retriever(
        embedder, store, top_k=settings.retrieval.top_k, filters=settings.retrieval.filters
    )
    prompt = load_prompt(config.resolve(settings.paths.prompts), settings.llm.prompt_version)
    pipeline = RagPipeline(
        retriever,
        build_chat_model(config),
        prompt,
        abstain_threshold=settings.abstain_threshold,
        guardrails=build_guardrails(config, system_prompts=[prompt.system]),
    )
    return pipeline, retriever


def _strip_markers(text: str) -> str:
    return _MARKER.sub("", text).strip()


def answer_sample(pipeline: RagPipeline, pair: QAPair) -> dict[str, Any]:
    """One question through the pipeline, as the row RAGAS scores plus what needs no judge."""
    started = time.perf_counter()
    answer = pipeline.answer(pair["question"])
    elapsed = (time.perf_counter() - started) * 1000
    docs = [str(chunk.metadata.get("doc_id", "")) for chunk in answer.retrieved]
    rank = docs.index(pair["doc_id"]) + 1 if pair["doc_id"] in docs else 0
    return {
        "id": pair["id"],
        "doc_type": pair["doc_type"],
        "user_input": pair["question"],
        "response": _strip_markers(answer.text),
        "retrieved_contexts": [chunk.text for chunk in answer.retrieved],
        "reference": pair["reference"],
        "answered": answer.status == "answered",
        "status": answer.status,
        "reason": answer.reason,
        "top_score": answer.top_score,
        "retrieved_ids": [chunk.chunk_id for chunk in answer.retrieved],
        "reference_doc_rank": rank,  # 0: the document that states the answer was not retrieved
        "value_in_context": any(
            contains_value(chunk.text, pair["reference_value"]) for chunk in answer.retrieved
        ),
        "value_in_answer": answer.status == "answered"
        and contains_value(_strip_markers(answer.text), pair["reference_value"]),
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "latency_ms": round(elapsed, 1),
        "guardrails": [f"{d.check} {d.action}" for d in answer.guardrails if d.fired],
    }


def make_samples(
    config: AppConfig,
    pairs: Sequence[QAPair],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Answer every question. Live runs answer several at once; offline runs one at a time."""
    pipeline, _ = build_pipeline(config)
    workers = (
        1 if config.settings.llm.provider == "mock" else config.settings.evaluation.answer_workers
    )
    samples: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sample in pool.map(lambda pair: answer_sample(pipeline, pair), pairs):
            samples.append(sample)
            if progress is not None:
                progress(len(samples), len(pairs))
    return samples


def top_scores(config: AppConfig, questions: Sequence[str]) -> list[float | None]:
    """The best retrieval score for each question. No model is called."""
    _, retriever = build_pipeline(config)
    scores: list[float | None] = []
    for question in questions:
        chunks = retriever.retrieve(question)
        scores.append(round(chunks[0].score, 4) if chunks else None)
    return scores


# --------------------------------------------------------------------------- #
# Scoring, in the other environment
# --------------------------------------------------------------------------- #


def scorer_command(config: AppConfig, samples: Path, output: Path) -> list[str]:
    settings = config.settings
    python = config.resolve(settings.evaluation.ragas_python)
    if not python.is_file():
        raise RagasError(
            f"RAGAS is installed in its own environment, and {settings.evaluation.ragas_python} "
            "does not exist. Create it with `make setup-ragas`."
        )
    live_judge = settings.llm.provider != "mock"
    args = [
        str(python), str(config.root / SCORER),
        "--samples", str(samples),
        "--output", str(output),
        "--judge", "claude" if live_judge else "stub",
        "--embeddings", "pinecone" if settings.embedding.provider == "pinecone" else "stub",
        "--workers", str(settings.evaluation.judge_workers),
    ]  # fmt: skip
    if live_judge:
        args += ["--model", judge_model(config)]
        args += ["--max-tokens", str(settings.evaluation.judge_max_output_tokens)]
        if settings.evaluation.judge_effort:
            args += ["--effort", settings.evaluation.judge_effort]
    if settings.embedding.provider == "pinecone":
        args += ["--embedding-model", embedding_model(config)]
    return args


def scorer_environment(config: AppConfig, base: Mapping[str, str]) -> dict[str, str]:
    """The environment the scorer runs in: the keys it needs, RAGAS's analytics off."""
    env = {key: value for key, value in base.items() if not key.startswith("VIRTUAL_ENV")}
    env["RAGAS_DO_NOT_TRACK"] = "true"
    secrets = config.secrets
    for name, secret in (
        ("ANTHROPIC_API_KEY", secrets.anthropic_api_key),
        ("PINECONE_API_KEY", secrets.pinecone_api_key),
    ):
        if secret is not None:
            env[name] = secret.get_secret_value()
    return env


def score_samples(config: AppConfig, samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Have RAGAS score the samples. Returns the scorer's output."""
    wanted = ("id", "user_input", "response", "retrieved_contexts", "reference", "answered")
    with tempfile.TemporaryDirectory() as scratch:
        samples_path = Path(scratch) / "samples.jsonl"
        output_path = Path(scratch) / "scores.json"
        samples_path.write_text(
            "".join(
                json.dumps({key: sample[key] for key in wanted}, ensure_ascii=False) + "\n"
                for sample in samples
            ),
            encoding="utf-8",
        )
        done = subprocess.run(
            scorer_command(config, samples_path, output_path),
            cwd=config.root,
            env=scorer_environment(config, os.environ),
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0 or not output_path.is_file():
            tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-8:])
            hint = (
                " Recreate the environment with `make setup-ragas`." if done.returncode == 3 else ""
            )
            raise RagasError(f"The RAGAS scorer exited with code {done.returncode}.{hint}\n{tail}")
        try:
            scored: dict[str, Any] = json.loads(output_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise RagasError("The RAGAS scorer's output is not valid JSON.") from exc
    missing = [sample["id"] for sample in samples if sample["id"] not in scored.get("scores", {})]
    if missing:
        raise RagasError(f"The RAGAS scorer returned no scores for: {', '.join(missing[:5])}.")
    return scored


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Estimate:
    answer_calls: int
    judge_calls: int
    input_tokens: int
    output_tokens: int
    dollars: float | None  # None: no price is known for the model


def price(model: str, input_tokens: int, output_tokens: int) -> float | None:
    if model not in PRICES:
        return None
    per_input, per_output = PRICES[model]
    return (input_tokens * per_input + output_tokens * per_output) / 1_000_000


def estimate_cost(
    config: AppConfig, cells: Sequence[Cell], pairs: Sequence[QAPair], prompt_tokens: int
) -> Estimate:
    """What a live run is expected to use, from sizes known before it starts.

    Assumes every question is answered and every retrieved chunk is as long as the
    cell's chunk size, so it leans high on input tokens: by 9% to 21% in the Step 11
    live runs. Output tokens per call are the figures those runs and Step 10 measured.
    """
    answer_calls = judge_calls = input_tokens = output_tokens = 0
    question = fmean(count_tokens(pair["question"]) for pair in pairs) if pairs else 0.0
    reference = fmean(count_tokens(pair["reference"]) for pair in pairs) if pairs else 0.0
    answer_output = 170  # tokens per answer, thinking included, as measured in Step 10
    fixed = JUDGE_FIXED_TOKENS
    for cell in cells:
        contexts = cell.top_k * cell.chunk_size
        per_answer = prompt_tokens + contexts + question
        per_judged = (
            fixed["statements"] + question + 60
            + fixed["verdicts"] + contexts + 60
            + 3 * (fixed["question"] + 60)
            + cell.top_k * (fixed["useful"] + question + reference) + contexts
            + fixed["recall"] + question + reference + contexts
        )  # fmt: skip
        answer_calls += len(pairs)
        judge_calls += len(pairs) * (6 + cell.top_k)
        input_tokens += round(len(pairs) * (per_answer + per_judged) * CLAUDE_TOKENS_PER_ESTIMATED)
        output_tokens += len(pairs) * (
            answer_output + (6 + cell.top_k) * JUDGE_OUTPUT_TOKENS_PER_CALL
        )
    return Estimate(
        answer_calls=answer_calls,
        judge_calls=judge_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        dollars=price(judge_model(config), input_tokens, output_tokens),
    )


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def _mean(values: Sequence[float | None]) -> dict[str, Any]:
    present = [value for value in values if value is not None]
    return {"mean": round(fmean(present), 4) if present else None, "n": len(present)}


def summarize(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate one cell's samples (each already carrying its ``scores``)."""
    answered = [sample for sample in samples if sample["answered"]]
    refused = Counter(
        f"{sample['status']} ({sample['reason']})" if sample["reason"] else sample["status"]
        for sample in samples
        if not sample["answered"]
    )
    ranks = [sample["reference_doc_rank"] for sample in samples]
    metrics = {
        metric: _mean([sample["scores"].get(metric) for sample in samples]) for metric in METRICS
    }
    by_type: dict[str, Any] = {}
    for doc_type in sorted({sample["doc_type"] for sample in samples}):
        group = [sample for sample in samples if sample["doc_type"] == doc_type]
        by_type[doc_type] = {
            "questions": len(group),
            "answered": sum(1 for sample in group if sample["answered"]),
            **{
                metric: _mean([sample["scores"].get(metric) for sample in group])["mean"]
                for metric in METRICS
            },
            "reference_doc_retrieved": sum(1 for s in group if s["reference_doc_rank"] > 0),
        }
    wanted = sum(4 if s["answered"] else 2 for s in samples if s["retrieved_contexts"])
    computed = sum(1 for s in samples for value in s["scores"].values() if value is not None)
    return {
        "questions": len(samples),
        "answered": len(answered),
        "not_answered": dict(refused.most_common()),
        "metrics": metrics,
        "scores_wanted": wanted,
        "scores_computed": computed,
        "by_doc_type": by_type,
        "retrieval": {
            "reference_doc_retrieved": sum(1 for rank in ranks if rank > 0),
            "reference_doc_first": sum(1 for rank in ranks if rank == 1),
            "mean_reciprocal_rank": round(fmean(1 / rank if rank else 0.0 for rank in ranks), 4)
            if ranks
            else None,
            "value_in_context": sum(1 for sample in samples if sample["value_in_context"]),
        },
        "value_in_answer": sum(1 for sample in samples if sample["value_in_answer"]),
        "answer_input_tokens": sum(sample["input_tokens"] for sample in samples),
        "answer_output_tokens": sum(sample["output_tokens"] for sample in samples),
        "mean_latency_ms": round(fmean(s["latency_ms"] for s in samples), 1) if samples else 0.0,
    }


def threshold_table(
    answerable: Sequence[float | None],
    off_topic: Sequence[float | None],
    on_topic: Sequence[float | None],
) -> list[dict[str, Any]]:
    """How many questions each threshold would refuse before the model is called."""

    def refused(scores: Sequence[float | None], threshold: float) -> int:
        return sum(1 for score in scores if score is None or score < threshold)

    return [
        {
            "threshold": threshold,
            "answerable_refused": refused(answerable, threshold),
            "off_topic_refused": refused(off_topic, threshold),
            "on_topic_unanswerable_refused": refused(on_topic, threshold),
        }
        for threshold in THRESHOLDS
    ]


def unanswerable_questions(prompt_queries: Path) -> tuple[list[str], list[str]]:
    """The Step 10 questions the corpus cannot answer: (unrelated, about the product)."""
    from rag_assistant.evals.query_set import UNRELATED, load_queries

    if not prompt_queries.is_file():
        return [], []
    questions = [
        str(test["vars"]["question"])
        for test in load_queries(prompt_queries)
        if test["metadata"]["category"] == "unanswerable"
    ]
    unrelated = [question for question in questions if question in UNRELATED]
    return unrelated, [question for question in questions if question not in UNRELATED]


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #


@dataclass
class CellResult:
    cell: Cell
    index: IndexState
    settings_fingerprint: str
    summary: dict[str, Any]
    samples: list[dict[str, Any]]
    scorer: dict[str, Any]
    thresholds: list[dict[str, Any]]


def run_cell(
    base: AppConfig,
    cell: Cell,
    pairs: Sequence[QAPair],
    *,
    with_thresholds: bool = True,
    say: Callable[[str], None] = lambda _: None,
) -> CellResult:
    """Index, answer, score and summarize one configuration."""
    config = cell_config(base, cell)
    say(f"{cell.label}: indexing")
    index = prepare_index(config)
    say(
        f"{cell.label}: {index.chunks} chunks in namespace {index.namespace}"
        + (f", {index.embedded} embedded now" if index.embedded else ", already up to date")
    )
    samples = make_samples(config, pairs)
    say(f"{cell.label}: {sum(1 for s in samples if s['answered'])} of {len(samples)} answered")
    scored = score_samples(config, samples)
    for sample in samples:
        sample["scores"] = scored["scores"][sample["id"]]
    thresholds: list[dict[str, Any]] = []
    if with_thresholds:
        unrelated, about_product = unanswerable_questions(
            base.root / "evals/datasets/prompt_queries.yaml"
        )
        thresholds = threshold_table(
            [sample["top_score"] for sample in samples],
            top_scores(config, unrelated),
            top_scores(config, about_product),
        )
    usage = scored.get("usage", {})
    say(
        f"{cell.label}: scored with {usage.get('calls', 0)} judge calls, "
        f"{scored.get('scores_computed', 0)} of {scored.get('scores_wanted', 0)} scores computed"
    )
    return CellResult(
        cell=cell,
        index=index,
        settings_fingerprint=settings_fingerprint(config),
        summary=summarize(samples),
        samples=samples,
        scorer={key: value for key, value in scored.items() if key != "scores"},
        thresholds=thresholds,
    )


def run_metadata(
    config: AppConfig, *, started: datetime, seconds: float, pairs: int
) -> dict[str, Any]:
    settings = config.settings
    commit, dirty = git_state(config.root)
    qa_path = config.root / QA_FILE
    prompt = config.resolve(settings.paths.prompts) / f"answer.{settings.llm.prompt_version}.yaml"

    def sha(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""

    return {
        "date": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_seconds": round(seconds, 1),
        "mode": run_mode(config),
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "providers": {
            "embedding": settings.embedding.provider,
            "vector_store": settings.vector_store.provider,
            "llm": settings.llm.provider,
        },
        "models": {
            "answer": answer_model(config),
            "embedding": embedding_model(config),
            "judge": judge_model(config),
        },
        "judge_effort": settings.evaluation.judge_effort or "",
        "prompt_version": settings.llm.prompt_version,
        "prompt_sha256": sha(prompt),
        "default_filters": dict(settings.retrieval.filters),
        "qa_file": QA_FILE.as_posix(),
        "qa_sha256": sha(qa_path),
        "questions_run": pairs,
    }


def _cell_json(result: CellResult, *, with_samples: bool) -> dict[str, Any]:
    data: dict[str, Any] = {
        "cell": asdict(result.cell),
        "namespace": result.index.namespace,
        "chunks_in_index": result.index.chunks,
        "settings_fingerprint": result.settings_fingerprint,
        "summary": result.summary,
        "scorer": result.scorer,
        "thresholds": result.thresholds,
    }
    if with_samples:
        data["samples"] = [
            {key: value for key, value in sample.items() if key != "retrieved_contexts"}
            for sample in result.samples
        ]
    return data


def judge_usage(results: Sequence[CellResult]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for result in results:
        for key, value in (result.scorer.get("usage") or {}).items():
            total[key] += int(value)
    return dict(total)


def write_results(
    config: AppConfig,
    results: Sequence[CellResult],
    *,
    kind: str,
    started: datetime,
    seconds: float,
    pairs_run: int,
    pairs_in_file: int,
    estimate: Estimate | None,
) -> tuple[dict[str, Any], Path, Path]:
    """Write the result file and the report. ``kind`` is ``run`` or ``sweep``."""
    metadata = run_metadata(config, started=started, seconds=seconds, pairs=pairs_run)
    metadata["questions_in_file"] = pairs_in_file
    usage = judge_usage(results)
    answer_in = sum(result.summary["answer_input_tokens"] for result in results)
    answer_out = sum(result.summary["answer_output_tokens"] for result in results)
    total_in, total_out = (
        answer_in + usage.get("input_tokens", 0),
        answer_out + usage.get("output_tokens", 0),
    )
    cost: dict[str, Any] = {
        "answer_input_tokens": answer_in,
        "answer_output_tokens": answer_out,
        "judge": usage,
        "dollars": price(metadata["models"]["judge"], total_in, total_out),
        "prices_read_on": PRICES_READ_ON,
        "estimate_before_run": asdict(estimate) if estimate is not None else None,
    }
    result = {
        "format": RESULT_FORMAT,
        "kind": kind,
        "run": metadata,
        "cost": cost,
        "ragas": results[0].scorer.get("ragas", "") if results else "",
        "cells": [_cell_json(item, with_samples=True) for item in results],
    }
    directory = config.root / RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{started.strftime('%Y-%m-%dT%H%M%SZ')}-{metadata['mode']}"
    partial = pairs_run != pairs_in_file
    if kind == "sweep":
        # A sweep on part of the questions is a deliberate saving and a result to keep.
        stem += "-sweep" + (f"-{pairs_run}q" if partial else "")
    elif partial:
        stem += "-partial"  # a trial run: git-ignored
    json_path, report_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(render_report(result), encoding="utf-8")
    return result, json_path, report_path


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({part / whole:.1%})" if whole else "0 of 0"


def render_report(result: Mapping[str, Any]) -> str:
    run, cells = result["run"], result["cells"]
    sweep = result["kind"] == "sweep"
    title = "RAGAS sweep" if sweep else "RAGAS evaluation"
    lines = [f"# {title}: {run['date']} ({run['mode']} run)", ""]
    if run["mode"] != "live":
        lines += [
            "> **This is not a quality result.** At least one of the embedder, the index, the",
            "> answer model and the judge was an offline stand-in (see the run details). The",
            "> stand-in judge decides by word overlap. The run shows that the harness works end",
            "> to end; its numbers say nothing about the assistant.",
            "",
        ]
    else:
        lines += [
            "> **One run, judged by a model.** Neither the answers nor the judge's verdicts are",
            "> pinned, so the same configuration scores a little differently each time. The",
            "> judge is the same model family that wrote the answers.",
            "",
        ]
    if run["questions_run"] != run["questions_in_file"]:
        lines += [
            f"> Partial run: {run['questions_run']} of the {run['questions_in_file']} questions.",
            "",
        ]
    lines += [
        "Faithfulness and answer relevancy are averaged over the questions that were answered;",
        "context precision and context recall over all questions. `evals/README.md` says what",
        "each metric is.",
        "",
    ]
    header = (
        "| Chunk size | Top-k | Threshold | Answered | Faithfulness | Answer relevancy | "
        "Context precision | Context recall | Right document retrieved | Answer input tokens |"
    )
    lines += [header, "|" + "---|" * 10]
    for cell in cells:
        summary, metrics, spec = cell["summary"], cell["summary"]["metrics"], cell["cell"]
        lines.append(
            f"| {spec['chunk_size']} | {spec['top_k']} | {spec['threshold']:g} | "
            f"{summary['answered']} of {summary['questions']} | "
            + " | ".join(_score(metrics[metric]["mean"]) for metric in METRICS)
            + f" | {_share(summary['retrieval']['reference_doc_retrieved'], summary['questions'])}"
            f" | {summary['answer_input_tokens']:,} |"
        )
    lines.append("")

    for cell in cells if not sweep else []:
        summary = cell["summary"]
        lines += ["## What happened to the questions", "", "| | |", "|---|---|"]
        lines.append(f"| Answered | {_share(summary['answered'], summary['questions'])} |")
        for reason, count in summary["not_answered"].items():
            lines.append(f"| Not answered: {reason} | {count} |")
        retrieval = summary["retrieval"]
        lines += [
            f"| The document that states the answer was retrieved | "
            f"{_share(retrieval['reference_doc_retrieved'], summary['questions'])} |",
            f"| ...and ranked first | "
            f"{_share(retrieval['reference_doc_first'], summary['questions'])} |",
            f"| Mean reciprocal rank of that document | {retrieval['mean_reciprocal_rank']} |",
            f"| A retrieved chunk contains the short answer (string test) | "
            f"{_share(retrieval['value_in_context'], summary['questions'])} |",
            f"| The answer contains the short answer (string test) | "
            f"{_share(summary['value_in_answer'], summary['questions'])} |",
            f"| Scores RAGAS could compute | "
            f"{_share(summary['scores_computed'], summary['scores_wanted'])} |",
            "",
            "## By kind of document",
            "",
            "| Kind | Questions | Answered | Faithfulness | Answer relevancy | "
            "Context precision | Context recall | Right document retrieved |",
            "|" + "---|" * 8,
        ]
        for doc_type, row in summary["by_doc_type"].items():
            lines.append(
                f"| {doc_type} | {row['questions']} | {row['answered']} | "
                + " | ".join(_score(row[metric]) for metric in METRICS)
                + f" | {row['reference_doc_retrieved']} |"
            )
        if cell["thresholds"]:
            lines += [
                "",
                "## What other abstention thresholds would refuse",
                "",
                "Counted from retrieval scores alone: a question whose best score is under the",
                "threshold is refused before the model is called. The unanswerable questions are",
                "the 14 from the prompt evaluation.",
                "",
                "| Threshold | Answerable refused | Off-topic refused | "
                "On-topic but unanswerable refused |",
                "|---|---|---|---|",
            ]
            for row in cell["thresholds"]:
                lines.append(
                    f"| {row['threshold']:.2f} | {row['answerable_refused']} | "
                    f"{row['off_topic_refused']} | {row['on_topic_unanswerable_refused']} |"
                )
        unfaithful = sorted(
            (
                sample
                for sample in cell["samples"]
                if (sample["scores"].get("faithfulness") or 1.0) < 1.0
                and sample["scores"].get("faithfulness") is not None
            ),
            key=lambda sample: (sample["scores"]["faithfulness"], sample["id"]),
        )
        lines += ["", "## Answers the judge found least faithful", ""]
        if not unfaithful:
            lines.append("None: every faithfulness score that was computed is 1.")
        else:
            lines.append(f"{len(unfaithful)} answers scored under 1. The lowest, at most ten:")
            lines.append("")
        for sample in unfaithful[:10]:
            lines.append(
                f"- `{sample['id']}` {_score(sample['scores']['faithfulness'])}: "
                f"{sample['user_input']} — {' '.join(sample['response'].split())[:240]}"
            )
        lines.append("")

    cost = result["cost"]
    judge = cost["judge"]
    lines += ["## Cost", "", "| | |", "|---|---|"]
    lines += [
        f"| Answer model | {cost['answer_input_tokens']:,} input and "
        f"{cost['answer_output_tokens']:,} output tokens |",
        f"| Judge | {judge.get('calls', 0):,} calls, {judge.get('input_tokens', 0):,} input and "
        f"{judge.get('output_tokens', 0):,} output tokens, {judge.get('retries', 0)} retried |",
    ]
    if cost["dollars"] is not None:
        lines.append(
            f"| At the prices read on {cost['prices_read_on']} | about ${cost['dollars']:.2f}, "
            "computed from the token counts |"
        )
    estimate = cost["estimate_before_run"]
    if estimate is not None:
        expected = (
            f"about ${estimate['dollars']:.2f}" if estimate["dollars"] is not None else "no price"
        )
        lines.append(
            f"| Estimated before the run | {estimate['judge_calls']:,} judge calls, "
            f"{estimate['input_tokens']:,} input and {estimate['output_tokens']:,} output "
            f"tokens, {expected} |"
        )
    lines += ["", "## Run details", "", "| | |", "|---|---|"]
    details = [
        ("Date (UTC)", run["date"]),
        ("Mode", run["mode"]),
        (
            "Commit",
            run["git_commit"] + (" with uncommitted changes" if run["uncommitted_changes"] else ""),
        ),
        ("Answer model", run["models"]["answer"]),
        (
            "Judge",
            run["models"]["judge"]
            + (
                f", effort {run['judge_effort']}"
                if run["judge_effort"] and run["mode"] != "mock"
                else ""
            ),
        ),
        ("Embedding model", run["models"]["embedding"]),
        ("Providers", ", ".join(f"{k}: {v}" for k, v in run["providers"].items())),
        ("Answer prompt", f"`answer.{run['prompt_version']}.yaml`"),
        ("Default filters", json.dumps(run["default_filters"])),
        ("Namespaces", ", ".join(sorted({cell["namespace"] for cell in cells}))),
        (
            "Settings fingerprints",
            ", ".join(sorted({cell["settings_fingerprint"] for cell in cells})),
        ),
        (
            "Questions",
            f"{run['questions_run']} of {run['questions_in_file']} in `{run['qa_file']}`",
        ),
        ("RAGAS", str(result["ragas"])),
        ("Duration", f"{run['duration_seconds']:.0f} s"),
    ]
    lines += [f"| {name} | {value} |" for name, value in details]
    return "\n".join(lines) + "\n"
