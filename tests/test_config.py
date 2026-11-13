"""Configuration loading: defaults, layering, validation and secret handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_assistant.config import ConfigError, find_project_root, load_config


def write_settings(root: Path, text: str) -> Path:
    path = root / "config" / "settings.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --- defaults and layering ---------------------------------------------------


def test_defaults_need_no_files_and_keep_every_provider_offline(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={})

    settings = config.settings
    assert settings.embedding.provider == "mock"
    assert settings.vector_store.provider == "local"
    assert settings.llm.provider == "mock"
    assert settings.tracing.provider == "none"
    assert settings.embedding.model is None  # the provider's default
    assert settings.llm.model is None  # the provider's default
    assert settings.retrieval.filters == {"status": "current"}
    assert settings.retrieval.abstain_threshold is None  # the embedder's default
    assert settings.abstain_threshold == 0.2
    assert config.config_file is None
    assert config.env_file is None


def test_each_embedder_has_its_own_default_abstention_threshold(tmp_path: Path) -> None:
    """Pinecone's is the value the Step 11 live runs chose; a configured one always wins."""

    def threshold(**env: str) -> float:
        return load_config(root=tmp_path, env=env).settings.abstain_threshold

    assert threshold() == 0.2
    assert threshold(RAG_EMBEDDING__PROVIDER="pinecone") == 0.25
    assert threshold(RAG_EMBEDDING__PROVIDER="openai") == 0.3
    assert (
        threshold(RAG_EMBEDDING__PROVIDER="pinecone", RAG_RETRIEVAL__ABSTAIN_THRESHOLD="0.4") == 0.4
    )


def test_yaml_overrides_defaults_and_leaves_other_values_alone(tmp_path: Path) -> None:
    settings_file = write_settings(tmp_path, "retrieval:\n  top_k: 9\n")

    config = load_config(root=tmp_path, env={})

    assert config.settings.retrieval.top_k == 9
    assert config.settings.retrieval.filters == {"status": "current"}
    assert config.config_file == settings_file.resolve()


def test_precedence_is_yaml_then_dotenv_then_environment_then_overrides(tmp_path: Path) -> None:
    def top_k(**kwargs: Any) -> int:
        kwargs.setdefault("env", {})
        return load_config(root=tmp_path, **kwargs).settings.retrieval.top_k

    write_settings(tmp_path, "retrieval:\n  top_k: 9\n")
    assert top_k() == 9

    (tmp_path / ".env").write_text("RAG_RETRIEVAL__TOP_K=7\n", encoding="utf-8")
    assert top_k() == 7
    assert top_k(read_dotenv=False) == 9

    in_environment = {"RAG_RETRIEVAL__TOP_K": "3"}
    assert top_k(env=in_environment) == 3

    assert top_k(env=in_environment, overrides={"retrieval": {"top_k": 1}}) == 1


def test_environment_strings_are_coerced_to_the_declared_types(tmp_path: Path) -> None:
    env = {
        "RAG_RETRIEVAL__TOP_K": "8",
        "RAG_RETRIEVAL__ABSTAIN_THRESHOLD": "0.45",
        "RAG_INGESTION__CHUNK_SIZE": "800",
        "RAG_PATHS__CORPUS": "data/private",
        "rag_agent__max_retries": "0",  # names are case-insensitive
    }

    settings = load_config(root=tmp_path, env=env).settings

    assert settings.retrieval.top_k == 8
    assert settings.retrieval.abstain_threshold == pytest.approx(0.45)
    assert settings.ingestion.chunk_size == 800
    assert settings.paths.corpus == Path("data/private")
    assert settings.agent.max_retries == 0


def test_metadata_filters_accept_json_or_nested_variables(tmp_path: Path) -> None:
    as_json = load_config(
        root=tmp_path, env={"RAG_RETRIEVAL__FILTERS": '{"doc_type": ["policy", "faq"]}'}
    )
    assert as_json.settings.retrieval.filters == {"doc_type": ["policy", "faq"]}

    nested = load_config(root=tmp_path, env={"RAG_RETRIEVAL__FILTERS__DOC_TYPE": "policy"})
    assert nested.settings.retrieval.filters == {"doc_type": "policy"}


def test_json_value_survives_the_dotenv_file_as_documented(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        """RAG_RETRIEVAL__FILTERS='{"doc_type": "policy"}'\n""", encoding="utf-8"
    )

    config = load_config(root=tmp_path, env={})

    assert config.settings.retrieval.filters == {"doc_type": "policy"}
    assert config.env_file == (tmp_path / ".env").resolve()


def test_settings_snapshot_is_plain_json(tmp_path: Path) -> None:
    snapshot = load_config(root=tmp_path, env={}).settings.snapshot()

    assert json.loads(json.dumps(snapshot)) == snapshot
    assert snapshot["retrieval"] == {
        "top_k": 5,
        "abstain_threshold": None,
        "filters": {"status": "current"},
    }


# --- validation --------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "named_in_error"),
    [
        ({"RAG_RETRIEVAL__TOP_K": "0"}, "retrieval.top_k"),
        ({"RAG_RETRIEVAL__TOP_K": "many"}, "retrieval.top_k"),
        ({"RAG_RETRIEVAL__ABSTAIN_THRESHOLD": "1.5"}, "retrieval.abstain_threshold"),
        ({"RAG_INGESTION__CHUNK_OVERLAP": "400"}, "chunk_overlap must be smaller"),
        ({"RAG_EMBEDDING__PROVIDER": "cohere"}, "embedding.provider"),
        ({"RAG_AGENT__MAX_RETRIES": "-1"}, "agent.max_retries"),
        ({"RAG_AGENT__MAX_STEPS": "0"}, "agent.max_steps"),
        ({"RAG_AGENT__MAX_STEPS": "21"}, "agent.max_steps"),
        ({"RAG_AGENT__MCP_TRANSPORT": "http"}, "agent.mcp_transport"),
        ({"RAG_AGENT__PROMPT_VERSION": "latest"}, "agent.prompt_version"),
        ({"RAG_AGENT__ESCALATION_CONTACT": ""}, "agent.escalation_contact"),
        ({"RAG_TRACING__PROVIDER": "langfuse"}, "tracing.provider"),
        ({"RAG_TRACING__ENDPOINT": "eu"}, "tracing.endpoint"),
        ({"RAG_TRACING__PROJECT": ""}, "tracing.project"),
        ({"RAG_TRACING__SEND_CONTENT": "sometimes"}, "tracing.send_content"),
        ({"RAG_RETRIEVAL__TOPK": "5"}, "retrieval.topk"),  # typo in a field name
        ({"RAG_RETREIVAL__TOP_K": "5"}, "retreival"),  # typo in a section name
        ({"RAG_RETRIEVAL__FILTERS": "{not json"}, "RAG_RETRIEVAL__FILTERS"),
        ({"RAG_RETRIEVAL": "x", "RAG_RETRIEVAL__TOP_K": "5"}, "RAG_RETRIEVAL__TOP_K"),
    ],
)
def test_invalid_or_unknown_settings_are_rejected_by_name(
    tmp_path: Path, env: dict[str, str], named_in_error: str
) -> None:
    with pytest.raises(ConfigError) as raised:
        load_config(root=tmp_path, env=env)

    assert named_in_error in str(raised.value)


def test_unknown_key_in_the_settings_file_is_rejected(tmp_path: Path) -> None:
    write_settings(tmp_path, "retrieval:\n  topk: 5\n")

    with pytest.raises(ConfigError, match=r"retrieval\.topk: unknown setting"):
        load_config(root=tmp_path, env={})


def test_malformed_settings_file_reports_the_line_not_the_content(tmp_path: Path) -> None:
    write_settings(tmp_path, "retrieval:\n  top_k: [1, 2\nllm: pasted-by-mistake\n")

    with pytest.raises(ConfigError) as raised:
        load_config(root=tmp_path, env={})

    assert "not valid YAML at line" in str(raised.value)
    assert "pasted-by-mistake" not in str(raised.value)


def test_settings_file_must_be_a_mapping(tmp_path: Path) -> None:
    write_settings(tmp_path, "- just\n- a list\n")

    with pytest.raises(ConfigError, match="expected a mapping"):
        load_config(root=tmp_path, env={})


# --- secrets -----------------------------------------------------------------


def test_api_keys_come_from_the_environment_and_are_never_exposed(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={"OPENAI_API_KEY": "test-openai-key"})

    key = config.secrets.openai_api_key
    assert key is not None
    assert key.get_secret_value() == "test-openai-key"
    assert config.secrets.presence() == {
        "ANTHROPIC_API_KEY": False,
        "OPENAI_API_KEY": True,
        "PINECONE_API_KEY": False,
        "LANGSMITH_API_KEY": False,
    }
    for rendered in (
        repr(config),
        str(config.secrets),
        config.secrets.model_dump_json(),
        json.dumps(config.settings.snapshot()),
    ):
        assert "test-openai-key" not in rendered


def test_api_keys_are_read_from_the_dotenv_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("PINECONE_API_KEY=test-pinecone-key\n", encoding="utf-8")

    config = load_config(root=tmp_path, env={})

    key = config.secrets.pinecone_api_key
    assert key is not None
    assert key.get_secret_value() == "test-pinecone-key"


@pytest.mark.parametrize("value", ["replace-with-your-openai-api-key", "", "   "])
def test_placeholder_and_blank_keys_count_as_not_set(tmp_path: Path, value: str) -> None:
    config = load_config(root=tmp_path, env={"OPENAI_API_KEY": value})

    assert config.secrets.openai_api_key is None


@pytest.mark.parametrize("key_name", ["openai_api_key", "OPENAI_API_KEY"])
def test_api_keys_in_the_settings_file_are_rejected_without_echoing_them(
    tmp_path: Path, key_name: str
) -> None:
    write_settings(tmp_path, f"{key_name}: test-openai-key\n")

    with pytest.raises(ConfigError) as raised:
        load_config(root=tmp_path, env={})

    message = str(raised.value)
    assert key_name in message
    assert ".env" in message
    assert "test-openai-key" not in message


# --- locating files ----------------------------------------------------------


def test_config_file_can_be_named_by_environment_variable(tmp_path: Path) -> None:
    write_settings(tmp_path, "retrieval:\n  top_k: 9\n")
    (tmp_path / "config" / "tuned.yaml").write_text("retrieval:\n  top_k: 4\n", encoding="utf-8")

    config = load_config(root=tmp_path, env={"RAG_CONFIG_FILE": "config/tuned.yaml"})

    assert config.settings.retrieval.top_k == 4
    assert config.config_file == (tmp_path / "config" / "tuned.yaml").resolve()


def test_a_named_config_file_must_exist(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Config file not found"):
        load_config(root=tmp_path, env={"RAG_CONFIG_FILE": "config/missing.yaml"})


def test_project_root_is_found_from_a_subdirectory(tmp_path: Path) -> None:
    write_settings(tmp_path, "{}\n")
    nested = tmp_path / "evals" / "datasets"
    nested.mkdir(parents=True)

    assert find_project_root(nested) == tmp_path.resolve()


def test_paths_resolve_against_the_project_root(tmp_path: Path) -> None:
    config = load_config(root=tmp_path, env={})

    assert config.resolve(config.settings.paths.corpus) == tmp_path.resolve() / "data" / "corpus"
    assert config.resolve(Path("/abs/elsewhere")) == Path("/abs/elsewhere")


def test_committed_settings_file_is_valid_and_fully_offline(repo_root: Path) -> None:
    """A fresh clone must work with no accounts: the committed file selects no live provider."""
    config = load_config(root=repo_root, env={}, read_dotenv=False)

    assert config.config_file == repo_root / "config" / "settings.yaml"
    settings = config.settings
    assert (settings.embedding.provider, settings.vector_store.provider) == ("mock", "local")
    assert (settings.llm.provider, settings.tracing.provider) == ("mock", "none")


def test_boilerplate_patterns_are_empty_by_default_and_accept_a_list(tmp_path: Path) -> None:
    default = load_config(root=tmp_path, env={}, read_dotenv=False)
    custom = load_config(
        root=tmp_path,
        env={"RAG_INGESTION__BOILERPLATE_PATTERNS": '["^Internal use only$", "^Draft:"]'},
        read_dotenv=False,
    )

    assert default.settings.ingestion.boilerplate_patterns == ()
    assert custom.settings.ingestion.boilerplate_patterns == ("^Internal use only$", "^Draft:")


def test_an_invalid_boilerplate_pattern_is_rejected_with_its_reason(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="boilerplate_patterns: invalid regular expression"):
        load_config(
            root=tmp_path,
            env={},
            read_dotenv=False,
            overrides={"ingestion": {"boilerplate_patterns": ["(unclosed"]}},
        )


def test_tracing_settings_default_to_the_us_endpoint_and_sending_text(tmp_path: Path) -> None:
    tracing = load_config(root=tmp_path, env={}).settings.tracing

    assert (tracing.provider, tracing.project) == ("none", "rag-agentic-assistant")
    assert tracing.endpoint is None and tracing.send_content is True
    eu = load_config(
        root=tmp_path, env={"RAG_TRACING__ENDPOINT": "https://eu.api.smith.langchain.com"}
    )
    assert eu.settings.tracing.endpoint == "https://eu.api.smith.langchain.com"
