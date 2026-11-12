"""Build the answer model the settings select."""

from __future__ import annotations

from rag_assistant.config import AppConfig
from rag_assistant.llm.base import ChatModel, LLMError
from rag_assistant.llm.claude import ClaudeModel
from rag_assistant.llm.offline import ExtractiveModel

#: The model used when ``llm.model`` is left empty.
DEFAULT_MODELS: dict[str, str] = {"anthropic": "claude-haiku-5-5"}
_REQUEST_TIMEOUT_SECONDS = 120.0


def answer_model(config: AppConfig) -> str:
    """The answer model in effect: the configured one, or the provider's default."""
    settings = config.settings.llm
    return settings.model or DEFAULT_MODELS.get(settings.provider, "extractive-v1")


def build_chat_model(config: AppConfig) -> ChatModel:
    settings = config.settings.llm
    if settings.provider == "mock":
        return ExtractiveModel()

    key = config.secrets.anthropic_api_key
    if key is None:
        raise LLMError("ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example).")
    import anthropic  # imported here so the offline path never needs the package

    return ClaudeModel(
        anthropic.Anthropic(
            api_key=key.get_secret_value(),
            max_retries=0,  # ClaudeModel retries itself, and counts the attempts
            timeout=_REQUEST_TIMEOUT_SECONDS,
        ),
        model=answer_model(config),
        max_output_tokens=settings.max_output_tokens,
        effort=settings.effort,
        max_retries=settings.max_retries,
    )
