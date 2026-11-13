"""A short, stable ID for the settings a result was produced under.

Two runs with the same fingerprint used the same chunking, embedding, index,
retrieval, model, agent and guardrail settings, with defaults filled in. Paths, log level
and tracing settings are left out: they do not change what the assistant does.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from rag_assistant.config import AppConfig
from rag_assistant.embeddings.factory import embedding_model
from rag_assistant.llm.factory import answer_model

_SECTIONS = ("ingestion", "embedding", "vector_store", "retrieval", "llm", "agent", "guardrails")


def fingerprint_inputs(config: AppConfig) -> dict[str, Any]:
    """Exactly what the fingerprint is computed from."""
    snapshot = config.settings.snapshot()
    inputs: dict[str, Any] = {name: snapshot[name] for name in _SECTIONS}
    # Settings left empty mean "the provider's default". Record what that resolves to,
    # so a changed default changes the fingerprint.
    inputs["effective"] = {
        "embedding_model": embedding_model(config),
        "answer_model": answer_model(config),
        "abstain_threshold": config.settings.abstain_threshold,
    }
    return inputs


def settings_fingerprint(config: AppConfig) -> str:
    """Twelve hex characters identifying the behaviour-relevant settings."""
    canonical = json.dumps(fingerprint_inputs(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
