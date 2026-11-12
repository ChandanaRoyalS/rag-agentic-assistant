"""Which services the current settings select, and whether each is usable.

This backs ``rag-assistant doctor``. It inspects configuration only and never
calls a network service, so an API key is checked for presence, not validity.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_assistant.config import SECRET_ENV_VARS, AppConfig

#: Live provider name -> field on ``Secrets`` that it needs.
_PROVIDER_SECRET: dict[str, str] = {
    "anthropic": "anthropic_api_key",
    "openai": "openai_api_key",
    "pinecone": "pinecone_api_key",
    "langsmith": "langsmith_api_key",
}


@dataclass(frozen=True)
class ServiceCheck:
    component: str
    provider: str
    requires: str | None  # environment variable the provider needs, if any
    ready: bool

    @property
    def status(self) -> str:
        if self.provider == "none":
            return "off"
        if self.requires is None:
            return "offline, no key needed"
        return f"{self.requires} {'found' if self.ready else 'missing'}"


def check_services(config: AppConfig) -> list[ServiceCheck]:
    """One check per pluggable component, in pipeline order."""
    settings = config.settings
    selected = [
        ("embeddings", settings.embedding.provider),
        ("vector store", settings.vector_store.provider),
        ("llm", settings.llm.provider),
        ("tracing", settings.tracing.provider),
    ]
    checks: list[ServiceCheck] = []
    for component, provider in selected:
        secret_field = _PROVIDER_SECRET.get(provider)
        if secret_field is None:
            checks.append(ServiceCheck(component, provider, requires=None, ready=True))
        else:
            checks.append(
                ServiceCheck(
                    component,
                    provider,
                    requires=SECRET_ENV_VARS[secret_field],
                    ready=getattr(config.secrets, secret_field) is not None,
                )
            )
    return checks
