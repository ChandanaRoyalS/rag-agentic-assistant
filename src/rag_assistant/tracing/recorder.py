"""The local trace: one line of JSON per agent question, and a summary over many.

This is the tracing that is always on. For each question it keeps how long
every node took, the tokens each model turn used, every tool call with its
outcome and duration, and the route the graph took. Nothing leaves the
machine; the file is git-ignored because it holds the questions and replies.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

FORMAT_VERSION = 1


class TraceError(RuntimeError):
    """The trace file cannot be read."""


class NodeEvent(TypedDict):
    """One execution of one graph node."""

    node: str
    ms: float
    status: Literal["ok", "paused", "error"]
    note: str  # "model_error" or "reply_rejected" when the node recorded a failure
    input_tokens: int  # tokens of the model turn, for `reason`; 0 elsewhere
    output_tokens: int
    tool_calls: int  # how many of the trace's tool calls this execution made, in order


class ToolEvent(TypedDict):
    """One tool call."""

    name: str
    server: str
    access: str
    result: str  # ok | error | rejected
    approval: str
    ms: float
    detail: str


class GuardEvent(TypedDict):
    """What one guardrail decided. Never holds the personal data it found."""

    check: str
    stage: str  # input | context | output
    action: str  # pass | block | redact | withhold | drop_sentences | reject
    kinds: list[str]
    count: int
    detail: str


class Trace(TypedDict):
    """Everything recorded about one question."""

    version: int
    trace_id: str
    thread_id: str
    started_at: str  # UTC, ISO 8601
    duration_ms: float  # working time; time spent waiting for approval is separate
    waiting_ms: float
    question: str
    answer: str
    outcome: str
    route: str
    fallback_reason: str
    steps: int
    retries: int
    model: str
    prompt_version: str
    settings_fingerprint: str
    tokens_estimated: bool  # true for the offline rule set, whose counts are estimates
    input_tokens: int
    output_tokens: int
    nodes: list[NodeEvent]
    routing: list[str]  # node names in order, from "start" to "end"
    tools: list[ToolEvent]
    langsmith: str  # "" | "sent" | "failed: <why>"
    guardrails: NotRequired[list[GuardEvent]]  # absent in traces written before Step 12


class TraceRecorder:
    """Appends traces to a JSON Lines file and reads them back."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, trace: Trace) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(trace, ensure_ascii=False) + "\n")

    def read(self, *, last: int | None = None) -> list[Trace]:
        """Traces in the order they were written; ``last`` keeps only the most recent."""
        if not self.path.is_file():
            return []
        traces: list[Trace] = []
        try:
            with self.path.open(encoding="utf-8") as stream:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise TraceError(
                            f"{self.path}, line {number}: not valid JSON ({exc.msg})."
                        ) from exc
                    if not isinstance(item, dict) or item.get("version") != FORMAT_VERSION:
                        raise TraceError(
                            f"{self.path}, line {number}: not a version {FORMAT_VERSION} trace."
                        )
                    traces.append(item)  # type: ignore[arg-type]
        except OSError as exc:
            raise TraceError(f"Cannot read {self.path}: {exc}") from exc
        return traces[-last:] if last else traces

    def clear(self) -> int:
        """Delete the file. Returns how many traces it held."""
        count = len(self.read()) if self.path.is_file() else 0
        self.path.unlink(missing_ok=True)
        return count


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Latency:
    calls: int
    mean: float
    p50: float
    p95: float
    max: float


def latency(values: Sequence[float]) -> Latency:
    """Mean and percentiles of ``values``. Percentiles use the nearest-rank method."""
    if not values:
        return Latency(0, 0.0, 0.0, 0.0, 0.0)
    ordered = sorted(values)

    def rank(share: float) -> float:
        return ordered[max(0, math.ceil(share * len(ordered)) - 1)]

    return Latency(
        calls=len(ordered),
        mean=sum(ordered) / len(ordered),
        p50=rank(0.50),
        p95=rank(0.95),
        max=ordered[-1],
    )


@dataclass(frozen=True)
class ToolStats:
    calls: int
    errors: int
    rejected: int
    latency: Latency


@dataclass(frozen=True)
class Summary:
    questions: int
    first: str
    last: str
    routes: dict[str, int]
    outcomes: dict[str, int]
    fallback_reasons: dict[str, int]
    question_latency: Latency
    waiting: Latency  # only questions that waited for an approval
    nodes: dict[str, Latency]
    input_tokens: int
    output_tokens: int
    estimated_questions: int  # questions whose token counts are estimates
    model_turns: int
    tool_errors: int
    model_errors: int
    rejected_replies: int
    tools: dict[str, ToolStats]
    transitions: dict[str, int]  # "reason > retrieve" -> count
    models: dict[str, int]
    fingerprints: dict[str, int]
    langsmith_sent: int
    langsmith_failed: int
    by_route_latency: dict[str, Latency] = field(default_factory=dict)
    guardrails: dict[str, int] = field(default_factory=dict)  # "check action" -> times it fired


def summarize(traces: Iterable[Trace]) -> Summary:
    items = list(traces)
    node_times: dict[str, list[float]] = {}
    tool_times: dict[str, list[float]] = {}
    tool_errors: Counter[str] = Counter()
    tool_rejected: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    route_times: dict[str, list[float]] = {}
    model_errors = rejected_replies = model_turns = 0

    for trace in items:
        route_times.setdefault(trace["route"], []).append(trace["duration_ms"])
        for event in trace["nodes"]:
            if event["status"] != "paused":  # a pause is not work; the node runs again later
                node_times.setdefault(event["node"], []).append(event["ms"])
            model_errors += event["note"] == "model_error"
            rejected_replies += event["note"] == "reply_rejected"
        model_turns += trace["steps"]
        for tool in trace["tools"]:
            tool_times.setdefault(tool["name"], []).append(tool["ms"])
            tool_errors[tool["name"]] += tool["result"] == "error"
            tool_rejected[tool["name"]] += tool["result"] == "rejected"
        for source, target in zip(trace["routing"], trace["routing"][1:], strict=False):
            transitions[f"{source} > {target}"] += 1

    return Summary(
        questions=len(items),
        first=items[0]["started_at"] if items else "",
        last=items[-1]["started_at"] if items else "",
        routes=dict(Counter(t["route"] for t in items).most_common()),
        outcomes=dict(Counter(t["outcome"] for t in items).most_common()),
        fallback_reasons=dict(
            Counter(t["fallback_reason"] for t in items if t["fallback_reason"]).most_common()
        ),
        question_latency=latency([t["duration_ms"] for t in items]),
        waiting=latency([t["waiting_ms"] for t in items if t["waiting_ms"] > 0]),
        nodes={name: latency(times) for name, times in node_times.items()},
        input_tokens=sum(t["input_tokens"] for t in items),
        output_tokens=sum(t["output_tokens"] for t in items),
        estimated_questions=sum(1 for t in items if t["tokens_estimated"]),
        model_turns=model_turns,
        tool_errors=sum(tool_errors.values()),
        model_errors=model_errors,
        rejected_replies=rejected_replies,
        tools={
            name: ToolStats(
                calls=len(times),
                errors=tool_errors[name],
                rejected=tool_rejected[name],
                latency=latency(times),
            )
            for name, times in tool_times.items()
        },
        transitions=dict(transitions.most_common()),
        models=dict(Counter(t["model"] for t in items).most_common()),
        fingerprints=dict(Counter(t["settings_fingerprint"] for t in items).most_common()),
        langsmith_sent=sum(1 for t in items if t["langsmith"] == "sent"),
        langsmith_failed=sum(1 for t in items if t["langsmith"].startswith("failed")),
        by_route_latency={name: latency(times) for name, times in route_times.items()},
        guardrails=dict(
            Counter(
                f"{decision['check']} {decision['action']}"
                for trace in items
                for decision in trace.get("guardrails", [])
                if decision["action"] != "pass"
            ).most_common()
        ),
    )


def as_json(summary: Summary) -> dict[str, Any]:
    """The summary as plain data, for `--json`."""

    def lat(value: Latency) -> dict[str, Any]:
        return {
            "calls": value.calls,
            "mean_ms": round(value.mean, 1),
            "p50_ms": round(value.p50, 1),
            "p95_ms": round(value.p95, 1),
            "max_ms": round(value.max, 1),
        }

    return {
        "questions": summary.questions,
        "first": summary.first,
        "last": summary.last,
        "routes": summary.routes,
        "outcomes": summary.outcomes,
        "fallback_reasons": summary.fallback_reasons,
        "latency": {
            "question": lat(summary.question_latency),
            "waiting_for_approval": lat(summary.waiting),
            "by_node": {name: lat(value) for name, value in summary.nodes.items()},
            "by_route": {name: lat(value) for name, value in summary.by_route_latency.items()},
        },
        "tokens": {
            "input": summary.input_tokens,
            "output": summary.output_tokens,
            "questions_with_estimated_counts": summary.estimated_questions,
        },
        "model_turns": summary.model_turns,
        "failures": {
            "tool_errors": summary.tool_errors,
            "model_errors": summary.model_errors,
            "rejected_replies": summary.rejected_replies,
        },
        "tools": {
            name: {
                "calls": stats.calls,
                "errors": stats.errors,
                "rejected": stats.rejected,
                **lat(stats.latency),
            }
            for name, stats in summary.tools.items()
        },
        "routing": summary.transitions,
        "models": summary.models,
        "settings_fingerprints": summary.fingerprints,
        "langsmith": {"sent": summary.langsmith_sent, "failed": summary.langsmith_failed},
        "guardrails": summary.guardrails,
    }
