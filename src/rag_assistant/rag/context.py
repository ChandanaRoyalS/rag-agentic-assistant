"""How retrieved chunks and the question are laid out for the model.

Sources are numbered from 1 in retrieval order; those numbers are the citation
markers. Text is escaped so that neither a document nor a question can close a
tag and pose as part of the prompt.
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass

from rag_assistant.rag.retriever import RetrievedChunk

#: What the prompt tells a model to reply when the sources do not contain the answer.
INSUFFICIENT = "INSUFFICIENT_CONTEXT"
_ATTRIBUTES = ("title", "section", "status", "region", "updated")
_SOURCE = re.compile(r'<source id="(\d+)"[^>]*>\n?(.*?)\n?</source>', re.DOTALL)
_QUESTION = re.compile(r"<question>\n?(.*?)\n?</question>", re.DOTALL)


def format_sources(chunks: Sequence[RetrievedChunk]) -> str:
    """The ``<sources>`` block: one numbered ``<source>`` per chunk."""
    parts = ["<sources>"]
    for number, chunk in enumerate(chunks, 1):
        attributes = "".join(
            f' {name}="{html.escape(str(chunk.metadata[name]), quote=True)}"'
            for name in _ATTRIBUTES
            if chunk.metadata.get(name)
        )
        parts.append(f'<source id="{number}"{attributes}>')
        parts.append(html.escape(chunk.text, quote=False))
        parts.append("</source>")
    parts.append("</sources>")
    return "\n".join(parts)


def escape_question(question: str) -> str:
    return html.escape(question.strip(), quote=False)


@dataclass(frozen=True)
class ParsedRequest:
    question: str
    sources: dict[int, str]  # source number -> text


def parse_request(user_message: str) -> ParsedRequest:
    """Read a rendered request back. Used by the offline model and by test stand-ins."""
    question = _QUESTION.search(user_message)
    return ParsedRequest(
        question=html.unescape(question.group(1)).strip() if question else "",
        sources={
            int(number): html.unescape(text).strip()
            for number, text in _SOURCE.findall(user_message)
        },
    )
