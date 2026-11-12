"""Turn what a tool returned into what the model reads next.

Knowledge-base results become numbered sources: the number is the citation
marker, and the same passage keeps the same number for the whole run. All
text from tools is escaped, so nothing a document or a ticket contains can
close a tag and pose as part of the conversation.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Sequence
from typing import Any

from rag_assistant.agent.state import Source

#: What the model reads in place of a result when a person did not approve a write.
NOT_DONE_PREFIX = "Not done."
WRITE_REJECTED = (
    "Not done. The user was asked to approve {name} and declined{reason}. Nothing was "
    "changed. Do not try this again unless the user asks for it."
)
WRITE_NOT_APPROVED = (
    "Not done. {name} changes data and needs a person's approval, and nobody gave one "
    "for this call. Nothing was changed. Tell the user so."
)
#: The reason recorded for a write that was resumed without a decision.
NO_DECISION = "no decision was given"
#: Put in front of a result when the person changed the arguments before approving.
WRITE_EDITED = "The user changed the arguments before approving. It was run with: {arguments}"

#: Longest tool result, in characters, passed back to the model.
RESULT_CHARS_MAX = 12_000

_SOURCE = re.compile(r'<source id="(\d+)"[^>]*>\n?(.*?)\n?</source>', re.DOTALL)
_CONFIDENT = re.compile(r'<search_result[^>]*\bconfident="(true|false)"')


def sources_from_search(
    data: dict[str, Any], known: Sequence[Source]
) -> tuple[list[Source], list[Source]]:
    """Sources for a ``search_knowledge_base`` result.

    Returns ``(new, shown)``: the passages not seen before in this run, and every
    passage of this result in rank order, each with its run-wide number.
    """
    numbers = {source["chunk_id"]: source["number"] for source in known}
    new: list[Source] = []
    shown: list[Source] = []
    for hit in data.get("results", []):
        chunk_id = str(hit.get("chunk_id", ""))
        if not chunk_id:
            continue
        first_time = chunk_id not in numbers
        if first_time:
            numbers[chunk_id] = len(numbers) + 1
        source = Source(
            number=numbers[chunk_id],
            chunk_id=chunk_id,
            doc_id=str(hit.get("doc_id", "")),
            title=str(hit.get("title", "")),
            section=str(hit.get("section", "")),
            source=str(hit.get("source", "")),
            score=float(hit.get("score", 0.0)),
            status=str(hit.get("status", "")),
            region=str(hit.get("region", "")),
            text=str(hit.get("text", "")),
        )
        if first_time:
            new.append(source)
        shown.append(source)
    return new, shown


def source_from_document(data: dict[str, Any], known: Sequence[Source]) -> Source:
    """One source for a ``get_document`` result: the whole document as fetched."""
    doc_id = str(data.get("doc_id", ""))
    chunk_id = f"{doc_id}:document"
    parts = []
    for section in data.get("sections", []):
        heading = str(section.get("heading", "")).strip()
        text = str(section.get("text", "")).strip()
        parts.append(f"{heading}\n{text}" if heading else text)
    numbers = {source["chunk_id"]: source["number"] for source in known}
    return Source(
        number=numbers.get(chunk_id, len(numbers) + 1),
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=str(data.get("title", "")),
        section="",
        source=str(data.get("source", "")),
        score=0.0,
        status=str(data.get("status", "")),
        region=str(data.get("region", "")),
        text="\n\n".join(part for part in parts if part),
    )


def _attributes(source: Source) -> str:
    shown = {
        "title": source["title"],
        "section": source["section"],
        "status": source["status"],
        "region": source["region"],
    }
    return "".join(
        f' {name}="{html.escape(value, quote=True)}"' for name, value in shown.items() if value
    )


def format_sources(sources: Sequence[Source]) -> str:
    return "\n".join(
        f'<source id="{source["number"]}"{_attributes(source)}>\n'
        f"{html.escape(source['text'], quote=False)}\n</source>"
        for source in sources
    )


def format_search(data: dict[str, Any], shown: Sequence[Source]) -> str:
    """The observation for a search: whether it is confident, then the numbered passages."""
    confident = "true" if data.get("confident") else "false"
    best = data.get("best_score")
    header = (
        f'<search_result confident="{confident}" passages="{len(shown)}"'
        f' best_score="{best if best is not None else "none"}"'
        f' threshold="{data.get("threshold", "")}">'
    )
    body = format_sources(shown) if shown else "No passage matched."
    return f"{header}\n{body}\n</search_result>"


def format_document(source: Source, *, truncated: bool) -> str:
    cut = ' truncated="true"' if truncated else ""
    return f"<document{cut}>\n{format_sources([source])}\n</document>"


def format_result(text: str, data: dict[str, Any] | None) -> str:
    """The observation for any other tool: its structured result as JSON, or its text."""
    body = json.dumps(data, ensure_ascii=False, indent=1) if data is not None else text
    if len(body) > RESULT_CHARS_MAX:
        body = body[:RESULT_CHARS_MAX] + "\n[cut: the result was longer than this]"
    return body


def read_sources(observation: str) -> dict[int, str]:
    """Source numbers and texts in an observation. Used by the offline model."""
    return {
        int(number): html.unescape(text).strip() for number, text in _SOURCE.findall(observation)
    }


def read_confident(observation: str) -> bool | None:
    """The ``confident`` flag of a search observation, or ``None`` if it is not one."""
    found = _CONFIDENT.search(observation)
    return None if found is None else found.group(1) == "true"
