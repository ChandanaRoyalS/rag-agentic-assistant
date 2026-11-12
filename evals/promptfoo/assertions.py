"""Promptfoo assertions: the four checks every query is judged by.

Each function reads the answer record the provider attached to its response and
the query's expectation, and returns pass or fail with a reason. The checks
themselves are in rag_assistant.evals.checks.
"""

from typing import Any

from rag_assistant.evals.provider import grade


def response_format(output: str, context: dict[str, Any]) -> dict[str, Any]:
    return grade("format", context)


def citation_presence(output: str, context: dict[str, Any]) -> dict[str, Any]:
    return grade("citation_presence", context)


def citation_support(output: str, context: dict[str, Any]) -> dict[str, Any]:
    return grade("citation_support", context)


def correctness(output: str, context: dict[str, Any]) -> dict[str, Any]:
    return grade("correctness", context)
