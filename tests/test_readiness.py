"""Provider readiness: what needs a credential, and whether it is present."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.config import load_config
from rag_assistant.readiness import ServiceCheck, check_services


def test_default_configuration_needs_no_credentials(tmp_path: Path) -> None:
    checks = check_services(load_config(root=tmp_path, env={}))

    assert [c.component for c in checks] == ["embeddings", "vector store", "llm", "tracing"]
    assert all(c.ready and c.requires is None for c in checks)
    assert checks[-1].status == "off"


@pytest.mark.parametrize(
    ("switch", "component", "required_key"),
    [
        ("RAG_EMBEDDING__PROVIDER=openai", "embeddings", "OPENAI_API_KEY"),
        ("RAG_EMBEDDING__PROVIDER=pinecone", "embeddings", "PINECONE_API_KEY"),
        ("RAG_LLM__PROVIDER=anthropic", "llm", "ANTHROPIC_API_KEY"),
        ("RAG_VECTOR_STORE__PROVIDER=pinecone", "vector store", "PINECONE_API_KEY"),
        ("RAG_TRACING__PROVIDER=langsmith", "tracing", "LANGSMITH_API_KEY"),
    ],
)
def test_a_live_provider_is_ready_only_when_its_key_is_present(
    tmp_path: Path, switch: str, component: str, required_key: str
) -> None:
    name, value = switch.split("=")

    def check_for(env: dict[str, str]) -> ServiceCheck:
        checks = check_services(load_config(root=tmp_path, env={name: value, **env}))
        return next(c for c in checks if c.component == component)

    without_key = check_for({})
    assert (without_key.requires, without_key.ready) == (required_key, False)
    assert without_key.status == f"{required_key} missing"

    placeholder = check_for({required_key: "replace-with-your-key"})
    assert placeholder.ready is False

    with_key = check_for({required_key: "test-key"})
    assert with_key.ready is True
    assert with_key.status == f"{required_key} found"


def test_one_missing_key_does_not_affect_other_components(tmp_path: Path) -> None:
    env = {"RAG_LLM__PROVIDER": "anthropic", "RAG_VECTOR_STORE__PROVIDER": "pinecone"}
    env["PINECONE_API_KEY"] = "test-key"

    ready = {c.component: c.ready for c in check_services(load_config(root=tmp_path, env=env))}

    assert ready == {"embeddings": True, "vector store": True, "llm": False, "tracing": True}
