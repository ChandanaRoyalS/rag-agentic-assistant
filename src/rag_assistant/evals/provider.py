"""What Promptfoo calls for each query: this project's own answer pipeline.

Promptfoo keeps one Python worker per provider and loads the script once, so the
pipeline for a prompt version is built on the first question and reused.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from rag_assistant.config import AppConfig, load_config
from rag_assistant.embeddings.factory import build_embedder
from rag_assistant.evals.checks import AnswerRecord, Expected, record_of, run_checks
from rag_assistant.guardrails import build_guardrails
from rag_assistant.llm.factory import build_chat_model
from rag_assistant.rag.pipeline import RagPipeline
from rag_assistant.rag.prompts import load_prompt
from rag_assistant.rag.retriever import Retriever
from rag_assistant.tracing.fingerprint import settings_fingerprint
from rag_assistant.vectorstores.factory import build_vector_store

_PIPELINES: dict[tuple[str, str], tuple[RagPipeline, AppConfig]] = {}


def config_for(root: Path, prompt_version: str) -> AppConfig:
    """The project's settings with the answer prompt switched to ``prompt_version``."""
    return load_config(root=root, overrides={"llm": {"prompt_version": prompt_version}})


def build_pipeline(config: AppConfig) -> RagPipeline:
    """The answer pipeline the settings describe: the one `rag-assistant ask` runs."""
    settings = config.settings
    embedder = build_embedder(config)
    store = build_vector_store(config, dimension=embedder.dimension)
    prompt = load_prompt(config.resolve(settings.paths.prompts), settings.llm.prompt_version)
    return RagPipeline(
        Retriever(
            embedder, store, top_k=settings.retrieval.top_k, filters=settings.retrieval.filters
        ),
        build_chat_model(config),
        prompt,
        abstain_threshold=settings.abstain_threshold,
        guardrails=build_guardrails(config, system_prompts=[prompt.system]),
    )


def _pipeline(root: Path, prompt_version: str) -> tuple[RagPipeline, AppConfig]:
    key = (str(root), prompt_version)
    if key not in _PIPELINES:
        config = config_for(root, prompt_version)
        _PIPELINES[key] = (build_pipeline(config), config)
    return _PIPELINES[key]


def run_query(
    question: str, *, root: Path, prompt_version: str, filters: Mapping[str, Any] | None
) -> tuple[AnswerRecord, AppConfig, float]:
    """Answer one query. ``filters`` empty or None means the project's default filters."""
    pipeline, config = _pipeline(root, prompt_version)
    started = time.perf_counter()
    answer = pipeline.answer(question, filters=dict(filters) if filters else None)
    return record_of(answer), config, (time.perf_counter() - started) * 1000


def call_api(prompt: str, options: Mapping[str, Any], context: Mapping[str, Any]) -> dict[str, Any]:
    """Promptfoo's provider contract: the question is the prompt; the answer is the output."""
    settings = options.get("config") or {}
    root = Path(settings.get("project_root") or Path(settings["basePath"]).parents[1])
    variables = context.get("vars") or {}
    try:
        record, config, elapsed = run_query(
            str(variables.get("question") or prompt),
            root=root,
            prompt_version=str(settings.get("prompt_version", "v1")),
            filters=variables.get("filters") or None,
        )
    except Exception as exc:  # reported to Promptfoo as an error, not as a failed answer
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "output": record["text"],
        "tokenUsage": {
            "prompt": record["input_tokens"],
            "completion": record["output_tokens"],
            "total": record["input_tokens"] + record["output_tokens"],
        },
        "latencyMs": round(elapsed),
        "metadata": {"record": record, "settings_fingerprint": settings_fingerprint(config)},
    }


def grade(metric: str, context: Mapping[str, Any]) -> dict[str, Any]:
    """Promptfoo's assertion contract for one of the four checks."""
    metadata = context.get("metadata") or (context.get("providerResponse") or {}).get("metadata")
    record: AnswerRecord | None = (metadata or {}).get("record")
    if record is None:
        return {"pass": False, "score": 0.0, "reason": "the provider returned no answer record"}
    variables = context.get("vars") or {}
    expected = cast(Expected, variables.get("expected") or {})
    verdict = run_checks(record, expected, variables.get("filters") or None)[metric]
    return {"pass": verdict.passed, "score": float(verdict.passed), "reason": verdict.reason}
