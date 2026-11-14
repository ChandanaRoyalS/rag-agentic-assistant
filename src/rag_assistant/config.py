"""Typed, layered configuration.

Settings are assembled from five layers; later layers win:

1. defaults declared on the models in this module
2. ``config/settings.yaml`` (or the file named by ``RAG_CONFIG_FILE``)
3. the ``.env`` file in the project root
4. process environment variables
5. explicit ``overrides`` passed to :func:`load_config`

Non-secret settings are addressed as ``RAG_<SECTION>__<FIELD>`` in the
environment, for example ``RAG_RETRIEVAL__TOP_K=8``.

API keys are deliberately kept out of :class:`Settings`. They live in
:class:`Secrets`, are read only from the environment or ``.env``, and are
wrapped in ``SecretStr``. A settings snapshot can therefore be printed, logged
or stored next to evaluation results without any risk of leaking a credential.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

ENV_PREFIX = "RAG_"
NESTED_DELIMITER = "__"
CONFIG_FILE_ENV = "RAG_CONFIG_FILE"
DEFAULT_CONFIG_FILE = Path("config/settings.yaml")
DEFAULT_ENV_FILE = Path(".env")

#: Values in ``.env.example`` start with this. Such values count as "not set",
#: so copying the example file unchanged never looks like a configured key.
PLACEHOLDER_PREFIX = "replace-with-"

#: Field on :class:`Secrets` -> environment variable that supplies it.
SECRET_ENV_VARS: dict[str, str] = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "openai_api_key": "OPENAI_API_KEY",
    "pinecone_api_key": "PINECONE_API_KEY",
    "langsmith_api_key": "LANGSMITH_API_KEY",
}


class ConfigError(Exception):
    """Configuration could not be loaded or failed validation."""


# --------------------------------------------------------------------------- #
# Settings (non-secret)
# --------------------------------------------------------------------------- #


class _Section(BaseModel):
    """Base for settings sections: unknown keys are errors and values are read-only."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class AppSettings(_Section):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class PathSettings(_Section):
    """Where data and generated artifacts live, relative to the project root."""

    corpus: Path = Path("data/corpus")
    processed: Path = Path("data/processed")
    index: Path = Path("data/index")
    prompts: Path = Path("prompts")
    eval_results: Path = Path("evals/results")
    tickets: Path = Path("data/tickets/tickets.json")
    tickets_seed: Path = Path("data/fixtures/tickets.seed.json")
    traces: Path = Path("data/traces/agent.jsonl")


class IngestionSettings(_Section):
    chunk_size: int = Field(default=400, ge=50, le=4000, description="Target chunk size in tokens.")
    chunk_overlap: int = Field(
        default=60, ge=0, description="Tokens shared by neighboring chunks of one section."
    )
    boilerplate_patterns: tuple[str, ...] = Field(
        default=(),
        description="Extra regular expressions; a line or paragraph matching one is dropped.",
    )

    @model_validator(mode="after")
    def _overlap_fits_in_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        for pattern in self.boilerplate_patterns:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"boilerplate_patterns: invalid regular expression: {exc}"
                ) from exc
        return self


class EmbeddingSettings(_Section):
    provider: Literal["mock", "pinecone", "openai"] = "mock"
    model: str | None = Field(
        default=None,
        min_length=1,
        description="Embedding model. Empty means the provider's default.",
    )
    dimensions: int | None = Field(
        default=None,
        ge=8,
        le=20000,
        description="Vector length. Empty means the model's own length.",
    )
    batch_size: int = Field(
        default=96, ge=1, le=2048, description="Texts per request (Pinecone allows at most 96)."
    )
    max_retries: int = Field(
        default=5, ge=0, le=10, description="Retries after a rate limit, timeout or server error."
    )


class VectorStoreSettings(_Section):
    provider: Literal["local", "pinecone"] = "local"
    index_name: str = Field(
        default="support-kb",
        pattern=r"^[a-z0-9]([a-z0-9-]{0,43}[a-z0-9])?$",
        description="Lowercase letters, digits and hyphens, at most 45 characters.",
    )
    namespace: str = Field(default="default", pattern=r"^[A-Za-z0-9_-]{1,64}$")
    cloud: Literal["aws", "gcp", "azure"] = Field(
        default="aws", description="Where a new Pinecone index is created."
    )
    region: str = Field(default="us-east-1", description="Region for a new Pinecone index.")


def _default_filters() -> dict[str, str | list[str]]:
    return {"status": "current"}


class RetrievalSettings(_Section):
    top_k: int = Field(default=5, ge=1, le=50, description="Chunks passed to the model.")
    abstain_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Abstain when the best retrieval score is below this value. "
        "Empty means the default for the selected embedding provider.",
    )
    filters: dict[str, str | list[str]] = Field(
        default_factory=_default_filters,
        description="Metadata filters: a value, or a list meaning any-of. "
        "By default only current documents are used, not superseded versions.",
    )


class LLMSettings(_Section):
    provider: Literal["mock", "anthropic"] = "mock"
    model: str | None = Field(
        default=None, min_length=1, description="Answer model. Empty means the provider's default."
    )
    max_output_tokens: int = Field(
        default=2000,
        ge=64,
        le=128000,
        description="Most tokens the model may produce, thinking included.",
    )
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default=None, description="How hard the model thinks. Empty means the model's default."
    )
    max_retries: int = Field(
        default=5, ge=0, le=10, description="Retries after a rate limit, timeout or server error."
    )
    prompt_version: str = Field(
        default="v1",
        pattern=r"^v[0-9]+$",
        description="Which prompts/answer.<version>.yaml to use.",
    )


class AgentSettings(_Section):
    max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Failures allowed in one run before the fallback path: a tool call that "
        "returns an error, a model call that fails, or an answer that fails its checks.",
    )
    max_steps: int = Field(
        default=6,
        ge=1,
        le=20,
        description="Most model turns in one run. Reaching it without an answer is a fallback.",
    )
    prompt_version: str = Field(
        default="v1",
        pattern=r"^v[0-9]+$",
        description="Which prompts/agent.<version>.yaml to use.",
    )
    mcp_transport: Literal["in-process", "stdio"] = Field(
        default="in-process",
        description="How the agent reaches the MCP servers: inside its own process, or by "
        "starting each one as a separate program.",
    )
    escalation_contact: str = Field(
        default="support@calderwick.example",
        min_length=3,
        max_length=120,
        description="Where the fallback message sends people for help from a person.",
    )


class TracingSettings(_Section):
    provider: Literal["none", "langsmith"] = Field(
        default="none",
        description="Where agent runs are traced besides the local trace file, which is "
        "always written.",
    )
    project: str = Field(
        default="rag-agentic-assistant",
        min_length=1,
        max_length=128,
        description="LangSmith project the traces go to. Created on first use.",
    )
    endpoint: str | None = Field(
        default=None,
        pattern=r"^https?://\S+$",
        description="LangSmith API URL. Empty means the US region; an account in another "
        "region needs its own, for example https://eu.api.smith.langchain.com.",
    )
    send_content: bool = Field(
        default=True,
        description="Send questions, passages, ticket text and replies to LangSmith. False "
        "sends only structure, timing, tags and token counts.",
    )


#: Abstention thresholds, by embedding provider. Similarity scores are not comparable
#: between embedders, so one number cannot serve them all. Pinecone's was set from the
#: Step 11 live runs (0.3 before that); the other two are starting values, never tuned.
DEFAULT_ABSTAIN_THRESHOLDS: dict[str, float] = {"mock": 0.2, "pinecone": 0.25, "openai": 0.3}


class EvaluationSettings(_Section):
    """The RAGAS and red-team evaluations: who judges, how hard, how many requests at once."""

    judge_model: str | None = Field(
        default=None,
        min_length=1,
        description="Model that judges answers. Empty means the answer model.",
    )
    judge_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = Field(
        default="low", description="How hard the judge thinks. Empty means the model's default."
    )
    judge_max_output_tokens: int = Field(
        default=4000, ge=256, le=128000, description="Most tokens per judge reply, thinking too."
    )
    judge_workers: int = Field(default=4, ge=1, le=32, description="Judge requests in flight.")
    answer_workers: int = Field(
        default=4, ge=1, le=16, description="Questions answered at once in a live run."
    )
    ragas_python: Path = Field(
        default=Path(".venv-ragas/bin/python"),
        description="Interpreter of the separate environment RAGAS is installed in.",
    )
    redteam_python: Path = Field(
        default=Path(".venv-redteam/bin/python"),
        description="Interpreter of the separate environment DeepTeam is installed in.",
    )


class GuardrailSettings(_Section):
    """Rule-based checks on questions, on retrieved text and on replies (Step 12).

    ``enabled`` switches all of them; each other field switches one. A check that
    is off is not run and leaves no decision in the trace.
    """

    enabled: bool = Field(default=True, description="False turns every guardrail off.")
    input_injection: bool = Field(
        default=True,
        description="Refuse questions that try to give the assistant new instructions.",
    )
    input_jailbreak: bool = Field(
        default=True,
        description="Refuse questions that try to talk the assistant out of its limits.",
    )
    input_harmful: bool = Field(
        default=True,
        description="Refuse requests for weapons, malware, fraud, violence or self-harm.",
    )
    input_pii: bool = Field(
        default=True,
        description="Remove card numbers, ID numbers, account numbers and secrets from questions "
        "before anything sees or stores them.",
    )
    context_injection: bool = Field(
        default=True,
        description="Withhold retrieved passages, and remove lines of tool results, that address "
        "instructions to the assistant.",
    )
    output_harmful: bool = Field(default=True, description="Block replies with harmful content.")
    output_system_prompt: bool = Field(
        default=True, description="Block replies that repeat the system prompt."
    )
    output_self_correction: bool = Field(
        default=True, description="Reject replies that correct themselves in view of the user."
    )
    output_grounding: bool = Field(
        default=True,
        description="Leave out sentences whose numbers or names no cited passage contains, and "
        "sentences that describe the sources instead of answering.",
    )
    output_pii: bool = Field(
        default=True,
        description="Remove card numbers, ID numbers, account numbers and secrets from replies, "
        "and email addresses or phone numbers that nothing the reply was written from contains.",
    )
    allowed_contacts: list[str] = Field(
        default_factory=list,
        description="Email addresses and phone numbers a reply may always contain. The agent's "
        "escalation contact is always allowed.",
    )

    def on(self, check: str) -> bool:
        """True when the guardrails are on and ``check`` is switched on."""
        return self.enabled and bool(getattr(self, check))


class Settings(_Section):
    """Every non-secret setting. Safe to print and to store with evaluation results."""

    app: AppSettings = Field(default_factory=AppSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    tracing: TracingSettings = Field(default_factory=TracingSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    guardrails: GuardrailSettings = Field(default_factory=GuardrailSettings)

    @property
    def abstain_threshold(self) -> float:
        """The abstention threshold in effect: the configured one, or the embedder's default."""
        configured = self.retrieval.abstain_threshold
        if configured is not None:
            return configured
        return DEFAULT_ABSTAIN_THRESHOLDS[self.embedding.provider]

    def snapshot(self) -> dict[str, Any]:
        """JSON-serializable copy of every setting. Contains no secrets."""
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Secrets
# --------------------------------------------------------------------------- #


class Secrets(BaseModel):
    """API keys. Never read from YAML, never printed, never serialized in clear."""

    model_config = ConfigDict(frozen=True)

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    pinecone_api_key: SecretStr | None = None
    langsmith_api_key: SecretStr | None = None

    def presence(self) -> dict[str, bool]:
        """Which keys are set, by environment variable name. Safe to print."""
        return {
            variable: getattr(self, field) is not None
            for field, variable in SECRET_ENV_VARS.items()
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class AppConfig:
    """What a command needs: validated settings, secrets, and where they came from."""

    settings: Settings
    secrets: Secrets
    root: Path
    config_file: Path | None
    env_file: Path | None

    def resolve(self, path: Path) -> Path:
        """Absolute form of a settings path, anchored at the project root."""
        return path if path.is_absolute() else self.root / path


def find_project_root(start: Path | None = None) -> Path:
    """Nearest directory at or above ``start`` that contains ``config/settings.yaml``.

    This lets commands run from any subdirectory of a checkout. When no such
    directory exists (for example the package is used outside a checkout),
    ``start`` itself is returned and the built-in defaults apply.
    """
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / DEFAULT_CONFIG_FILE).is_file():
            return candidate
    return here


def load_config(
    *,
    root: Path | None = None,
    config_file: Path | None = None,
    env: Mapping[str, str] | None = None,
    read_dotenv: bool = True,
    overrides: Mapping[str, Any] | None = None,
) -> AppConfig:
    """Load, merge and validate configuration.

    Args:
        root: Project root. Defaults to :func:`find_project_root`.
        config_file: YAML settings file. Defaults to the file named by
            ``RAG_CONFIG_FILE`` if set, otherwise ``<root>/config/settings.yaml``
            when that exists. Relative paths are resolved against ``root``.
        env: Environment to read. Defaults to ``os.environ``. Tests pass a dict
            so they never depend on the developer's shell.
        read_dotenv: Whether to read ``<root>/.env`` when it exists.
        overrides: Nested mapping applied last, e.g. ``{"retrieval": {"top_k": 3}}``.

    Raises:
        ConfigError: A named file is missing or malformed, or a value is invalid.
    """
    root = (root or find_project_root()).resolve()
    process_env = dict(os.environ if env is None else env)

    dotenv: dict[str, str] = {}
    env_file: Path | None = None
    candidate = root / DEFAULT_ENV_FILE
    if read_dotenv and candidate.is_file():
        env_file = candidate
        dotenv = {k: v for k, v in dotenv_values(candidate).items() if v is not None}
    combined_env = {**dotenv, **process_env}  # the process environment wins

    yaml_path = _locate_config_file(root, config_file, combined_env)
    layers: list[Mapping[str, Any]] = [
        _read_yaml(yaml_path) if yaml_path else {},
        _env_overrides(dotenv),
        _env_overrides(process_env),
        overrides or {},
    ]
    merged: dict[str, Any] = {}
    for layer in layers:
        merged = _deep_merge(merged, layer)

    try:
        settings = Settings.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(_describe(exc)) from exc

    return AppConfig(
        settings=settings,
        secrets=_load_secrets(combined_env),
        root=root,
        config_file=yaml_path,
        env_file=env_file,
    )


def _locate_config_file(root: Path, explicit: Path | None, env: Mapping[str, str]) -> Path | None:
    named = explicit
    if named is None and env.get(CONFIG_FILE_ENV, "").strip():
        named = Path(env[CONFIG_FILE_ENV].strip())
    if named is not None:
        named = named.expanduser()
        path = named if named.is_absolute() else root / named
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        return path
    default = root / DEFAULT_CONFIG_FILE
    return default if default.is_file() else None


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        # Report position only: never echo file content into an error message.
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}" if mark is not None else ""
        raise ConfigError(f"{path}: not valid YAML{where}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping of sections at the top level")
    return data


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    """Turn ``RAG_SECTION__FIELD=value`` pairs into a nested dict."""
    nested: dict[str, Any] = {}
    # Sorted so a parent (RAG_A__B) is always handled before its children (RAG_A__B__C).
    for name in sorted(env):
        upper = name.upper()
        if not upper.startswith(ENV_PREFIX) or upper == CONFIG_FILE_ENV:
            continue
        keys = upper[len(ENV_PREFIX) :].lower().split(NESTED_DELIMITER)
        if not all(keys):
            raise ConfigError(f"{name}: malformed setting name")
        cursor = nested
        for key in keys[:-1]:
            child = cursor.setdefault(key, {})
            if not isinstance(child, dict):
                raise ConfigError(f"{name}: conflicts with another {ENV_PREFIX}* variable")
            cursor = child
        cursor[keys[-1]] = _parse_env_value(name, env[name])
    return nested


def _parse_env_value(name: str, raw: str) -> Any:
    """Leave plain strings for pydantic to coerce; parse ``{...}`` and ``[...]`` as JSON."""
    value = raw.strip()
    if value.startswith(("{", "[")):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{name}: value looks like JSON but does not parse") from exc
    return value


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def _describe(exc: ValidationError) -> str:
    """One line per problem, naming the setting but never echoing its value."""
    secret_names = {name.lower() for pair in SECRET_ENV_VARS.items() for name in pair}
    lines = ["Invalid configuration:"]
    for error in exc.errors(include_url=False, include_input=False, include_context=False):
        location = ".".join(str(part) for part in error["loc"]) or "(top level)"
        message = "unknown setting" if error["type"] == "extra_forbidden" else error["msg"]
        if error["loc"] and str(error["loc"][-1]).lower() in secret_names:
            message += " (API keys are read only from the environment or .env)"
        lines.append(f"  {location}: {message}")
    return "\n".join(lines)


def _load_secrets(env: Mapping[str, str]) -> Secrets:
    values: dict[str, SecretStr] = {}
    for field, variable in SECRET_ENV_VARS.items():
        raw = env.get(variable, "").strip()
        if raw and not raw.startswith(PLACEHOLDER_PREFIX):
            values[field] = SecretStr(raw)
    return Secrets(**values)
