"""Answer models: one interface, an offline implementation and Claude."""

from rag_assistant.llm.base import ChatModel, Completion, LLMError, LLMUsage, Message
from rag_assistant.llm.claude import ClaudeModel
from rag_assistant.llm.factory import answer_model, build_chat_model
from rag_assistant.llm.offline import ExtractiveModel

__all__ = [
    "ChatModel",
    "ClaudeModel",
    "Completion",
    "ExtractiveModel",
    "LLMError",
    "LLMUsage",
    "Message",
    "answer_model",
    "build_chat_model",
]
