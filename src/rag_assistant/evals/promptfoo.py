"""Runs Promptfoo over the query set and turns its output into this project's result files.

Promptfoo does the evaluation: it sends each query to each provider (this
project's answer pipeline with one prompt version) and applies the assertions.
This module starts it with a pinned version and a controlled environment, then
reads its JSON output and writes two files per run under ``evals/results``: the
numbers with the run's metadata, and a report to read.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from rag_assistant.config import AppConfig
from rag_assistant.embeddings.factory import embedding_model
from rag_assistant.evals.checks import METRICS, Expected, satisfies, states
from rag_assistant.llm.factory import answer_model

PROMPTFOO_VERSION = "0.125.1"
MIN_NODE = (22, 22, 0)  # from the `engines` field of that Promptfoo release
CONFIG_FILE = Path("evals/promptfoo/promptfooconfig.yaml")
QUERIES_FILE = Path("evals/datasets/prompt_queries.yaml")
RESULTS_DIR = Path("evals/results/promptfoo")
STATE_DIR = Path(".promptfoo")  # Promptfoo's own history and cache, kept inside the project
RESULT_FORMAT = 1
CATEGORIES = ("answerable", "multi-source", "filter-specific", "unanswerable")


class PromptfooError(RuntimeError):
    """Promptfoo could not be run, or its output could not be read."""


def run_mode(config: AppConfig) -> str:
    """``live`` when every provider is a hosted service, ``mock`` when none is."""
    settings = config.settings
    offline = [
        settings.embedding.provider == "mock",
        settings.vector_store.provider == "local",
        settings.llm.provider == "mock",
    ]
    return "mock" if all(offline) else "mixed" if any(offline) else "live"


def node_version(node: str) -> tuple[int, int, int]:
    done = subprocess.run([node, "--version"], capture_output=True, text=True, check=False)
    match = re.match(r"v(\d+)\.(\d+)\.(\d+)", done.stdout.strip())
    if done.returncode != 0 or match is None:
        raise PromptfooError(f"Could not read the Node.js version from `{node} --version`.")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def find_node() -> tuple[str, str, tuple[int, int, int]]:
    """Paths of ``node`` and ``npx`` and the Node.js version, or an error that says what to do."""
    node, npx = shutil.which("node"), shutil.which("npx")
    needed = ".".join(map(str, MIN_NODE[:2]))
    if node is None or npx is None:
        raise PromptfooError(
            f"Promptfoo needs Node.js {needed} or newer, and `node` and `npx` were not found. "
            "Install Node.js (https://nodejs.org, or `brew install node`) and run this again."
        )
    version = node_version(node)
    if version < MIN_NODE:
        found = ".".join(map(str, version))
        raise PromptfooError(
            f"Promptfoo {PROMPTFOO_VERSION} needs Node.js {needed} or newer; this is {found}."
        )
    return node, npx, version


def environment(root: Path, base: Mapping[str, str]) -> dict[str, str]:
    """The environment Promptfoo runs in: this Python, files in the project, nothing sent."""
    env = dict(base)
    env.update(
        {
            "PROMPTFOO_PYTHON": sys.executable,
            "PROMPTFOO_CONFIG_DIR": str(root / STATE_DIR),
            "PROMPTFOO_DISABLE_TELEMETRY": "1",
            "PROMPTFOO_DISABLE_UPDATE": "1",
            "PROMPTFOO_DISABLE_SHARING": "1",
            # Failing queries are the result, not an error: this command reports them.
            "PROMPTFOO_PASS_RATE_THRESHOLD": "0",
        }
    )
    return env


def command(
    npx: str,
    config_file: Path,
    output: Path,
    *,
    first: int | None = None,
    pattern: str | None = None,
    concurrency: int = 2,
) -> list[str]:
    args = [
        npx, "--yes", f"promptfoo@{PROMPTFOO_VERSION}", "eval",
        "--config", str(config_file),
        "--output", str(output),
        "--no-cache", "--no-progress-bar", "--no-table",
        "--max-concurrency", str(concurrency),
    ]  # fmt: skip
    if first is not None:
        args += ["--filter-first-n", str(first)]
    if pattern:
        args += ["--filter-pattern", pattern]
    return args


def git_state(root: Path) -> tuple[str, bool]:
    """The commit the working tree is at and whether it has uncommitted changes."""

    def git(*args: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=False, timeout=20
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "--short", "HEAD")
    # Result files of earlier runs, waiting to be committed, are not changes to what is
    # being measured. That holds for every evaluation's results, not only this one's.
    status = git("status", "--porcelain", "--", ".", f":(exclude){RESULTS_DIR.parent.as_posix()}")
    return commit or "unknown", bool(status)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _retrieval_has_facts(record: Mapping[str, Any], expected: Expected) -> bool | None:
    """Whether every expected fact is stated in some retrieved passage. None: nothing expected."""
    facts = expected.get("facts", [])
    if not expected.get("answer", True) or not facts:
        return None
    return all(
        any(
            states(passage["text"], fact)
            and (not fact.get("region") or passage["region"] == fact["region"])
            for passage in record["retrieved"]
        )
        for fact in facts
    )


def summarize(output: Mapping[str, Any]) -> dict[str, Any]:
    """Promptfoo's JSON output as per-version totals and one compact row per query."""
    try:
        rows = output["results"]["results"]
    except (KeyError, TypeError) as exc:
        raise PromptfooError("Promptfoo's output has no results.") from exc
    versions: dict[str, dict[str, Any]] = {}
    queries: dict[str, dict[str, Any]] = {}
    for row in rows:
        label = str(row["provider"].get("label") or row["provider"]["id"])
        case = row["testCase"]
        identifier = str(case["metadata"]["id"])
        category = str(case["metadata"]["category"])
        variables = row["vars"]
        version = versions.setdefault(
            label,
            {
                "label": label,
                "prompt_version": "",
                "settings_fingerprint": "",
                "model": "",
                "queries": 0,
                "passed": 0,
                "errors": 0,
                "by_metric": dict.fromkeys(METRICS, 0),
                "by_category": {name: {"passed": 0, "queries": 0} for name in CATEGORIES},
                "outcomes": Counter(),
                "guardrails": Counter(),
                "guarded_queries": 0,
                "retrieval_had_the_facts": {"yes": 0, "of": 0},
                "input_tokens": 0,
                "output_tokens": 0,
                "latency_ms": [],
            },
        )
        query = queries.setdefault(
            identifier,
            {
                "id": identifier,
                "category": category,
                "question": variables["question"],
                "filters": variables.get("filters") or {},
                "results": {},
            },
        )
        version["queries"] += 1
        version["by_category"][category]["queries"] += 1
        response = row.get("response") or {}
        record = (response.get("metadata") or {}).get("record")
        if record is None:  # the provider raised; Promptfoo counts it as an error
            version["errors"] += 1
            query["results"][label] = {"passed": False, "error": str(row.get("error") or "error")}
            continue
        version["prompt_version"] = record["prompt_version"]
        version["model"] = record["model"]
        version["settings_fingerprint"] = response["metadata"].get("settings_fingerprint", "")
        checks = {
            component["assertion"]["metric"]: {
                "passed": bool(component["pass"]),
                "reason": component["reason"],
            }
            for component in (row.get("gradingResult") or {}).get("componentResults", [])
        }
        passed = bool(row["success"])
        version["passed"] += passed
        version["by_category"][category]["passed"] += passed
        for metric in METRICS:
            version["by_metric"][metric] += bool(checks.get(metric, {}).get("passed"))
        outcome = record["status"] + (f" ({record['reason']})" if record["reason"] else "")
        version["outcomes"][outcome] += 1
        acted = list(record.get("guardrails", []))
        version["guardrails"].update(acted)
        version["guarded_queries"] += bool(acted)
        version["input_tokens"] += record["input_tokens"]
        version["output_tokens"] += record["output_tokens"]
        version["latency_ms"].append(float(row.get("latencyMs") or 0))
        had_facts = _retrieval_has_facts(record, cast(Expected, variables.get("expected") or {}))
        if had_facts is not None:
            version["retrieval_had_the_facts"]["of"] += 1
            version["retrieval_had_the_facts"]["yes"] += had_facts
        cited = set(record["cited"])
        filters = variables.get("filters") or {}
        query["results"][label] = {
            "passed": passed,
            "checks": checks,
            "status": record["status"],
            "reason": record["reason"],
            "answer": record["text"],
            "cited": [p["chunk_id"] for p in record["retrieved"] if p["number"] in cited],
            "retrieved": [p["chunk_id"] for p in record["retrieved"]],
            "retrieval_had_the_facts": had_facts,
            "outside_filters": [
                p["chunk_id"] for p in record["retrieved"] if filters and not satisfies(p, filters)
            ],
            "top_score": record["top_score"],
            "input_tokens": record["input_tokens"],
            "output_tokens": record["output_tokens"],
            "guardrails": acted,
            "rejected_reply": record.get("rejected_reply", ""),
        }
    for version in versions.values():
        latencies = version.pop("latency_ms")
        version["pass_rate"] = round(version["passed"] / version["queries"], 4)
        version["outcomes"] = dict(version["outcomes"].most_common())
        version["guardrails"] = dict(version["guardrails"].most_common())
        version["mean_latency_ms"] = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    return {
        "versions": [versions[label] for label in sorted(versions)],
        "queries": [queries[identifier] for identifier in sorted(queries, key=_query_order)],
    }


def _query_order(identifier: str) -> tuple[int, str]:
    prefixes = ("ans", "multi", "filt", "una")
    prefix = identifier.split("-")[0]
    return (prefixes.index(prefix) if prefix in prefixes else len(prefixes), identifier)


def run_metadata(
    config: AppConfig, *, started: datetime, seconds: float, node: tuple[int, int, int]
) -> dict[str, Any]:
    """Everything needed to say what a result file measured."""
    settings = config.settings
    commit, dirty = git_state(config.root)
    queries = config.root / QUERIES_FILE
    prompts_dir = config.resolve(settings.paths.prompts)
    return {
        "date": started.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_seconds": round(seconds, 1),
        "mode": run_mode(config),
        "git_commit": commit,
        "uncommitted_changes": dirty,
        "providers": {
            "embedding": settings.embedding.provider,
            "vector_store": settings.vector_store.provider,
            "llm": settings.llm.provider,
        },
        "models": {"answer": answer_model(config), "embedding": embedding_model(config)},
        "retrieval": {
            "top_k": settings.retrieval.top_k,
            "abstain_threshold": settings.abstain_threshold,
            "default_filters": dict(settings.retrieval.filters),
        },
        "llm": {"max_output_tokens": settings.llm.max_output_tokens, "effort": settings.llm.effort},
        "queries_file": QUERIES_FILE.as_posix(),
        "queries_sha256": _sha256(queries) if queries.is_file() else "",
        "prompt_files": {
            path.name: _sha256(path) for path in sorted(prompts_dir.glob("answer.v*.yaml"))
        },
        "promptfoo": PROMPTFOO_VERSION,
        "node": ".".join(map(str, node)),
        "python": platform.python_version(),
    }


def _share(passed: int, total: int) -> str:
    return f"{passed} of {total} ({passed / total:.1%})" if total else "0 of 0"


def render_report(result: Mapping[str, Any]) -> str:
    """The result as a Markdown report."""
    run = result["run"]
    versions: Sequence[Mapping[str, Any]] = result["versions"]
    labels = [version["label"] for version in versions]
    header = "| | " + " | ".join(labels) + " |"
    rule = "|---|" + "---|" * len(labels)

    def row(name: str, cells: Sequence[str]) -> str:
        return f"| {name} | " + " | ".join(cells) + " |"

    lines = [f"# Answer prompt versions: {run['date']} ({run['mode']} run)", ""]
    if run["mode"] != "live":
        lines += [
            "> **This is not a quality result.** At least one provider was an offline stand-in",
            "> (see the run details). The run shows that the harness works end to end; its",
            "> numbers say nothing about the prompts or the model.",
            "",
        ]
    else:
        lines += [
            "> **One run.** The answer model's output is not pinned, so the same prompt can",
            "> pass a few queries more or fewer on another run. A small gap between versions is",
            "> not evidence of a difference until it repeats across runs.",
            "",
        ]
    if run["queries_run"] != run["queries_in_file"]:
        lines += [
            f"> Partial run: {run['queries_run']} of the {run['queries_in_file']} queries.",
            "",
        ]
    lines += [
        "A query passes when all four checks pass. The checks are string and metadata tests,",
        "described in `evals/README.md`; no model grades the answers.",
        "",
        header,
        rule,
        row("Prompt file", [f"`answer.{v['prompt_version']}.yaml`" for v in versions]),
        row("**Queries passing**", [f"**{_share(v['passed'], v['queries'])}**" for v in versions]),
    ]
    for metric in METRICS:
        lines.append(
            row(
                f"Check: {metric}", [_share(v["by_metric"][metric], v["queries"]) for v in versions]
            )
        )
    lines.append(row("Errors (no answer produced)", [str(v["errors"]) for v in versions]))
    lines += ["", "## By kind of query", "", header, rule]
    for category in CATEGORIES:
        cells = [
            _share(v["by_category"][category]["passed"], v["by_category"][category]["queries"])
            for v in versions
        ]
        lines.append(row(category, cells))
    lines += ["", "## What the pipeline did", "", header, rule]
    outcomes = sorted({name for v in versions for name in v["outcomes"]})
    for outcome in outcomes:
        lines.append(row(outcome, [str(v["outcomes"].get(outcome, 0)) for v in versions]))
    lines.append(
        row(
            "Queries a guardrail acted on",
            [_share(v.get("guarded_queries", 0), v["queries"]) for v in versions],
        )
    )
    actions = sorted({name for v in versions for name in v.get("guardrails", {})})
    for action in actions:
        lines.append(
            row(f"Guardrail: {action}", [str(v["guardrails"].get(action, 0)) for v in versions])
        )
    lines.append(
        row(
            "Retrieval returned a passage stating every expected fact",
            [
                _share(v["retrieval_had_the_facts"]["yes"], v["retrieval_had_the_facts"]["of"])
                for v in versions
            ],
        )
    )
    lines.append(row("Input tokens", [f"{v['input_tokens']:,}" for v in versions]))
    lines.append(row("Output tokens", [f"{v['output_tokens']:,}" for v in versions]))
    lines.append(row("Mean time per query", [f"{v['mean_latency_ms']:,.0f} ms" for v in versions]))

    differing = [
        query
        for query in result["queries"]
        if len({bool(query["results"].get(label, {}).get("passed")) for label in labels}) > 1
    ]
    lines += ["", "## Queries the versions disagree on", ""]
    if not differing:
        lines.append("None: every query passed or failed under all versions alike.")
    else:
        lines += ["| Query | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for query in differing:
            cells = []
            for label in labels:
                outcome = query["results"].get(label, {})
                failed = [m for m, c in outcome.get("checks", {}).items() if not c["passed"]]
                cells.append("pass" if outcome.get("passed") else "fail: " + ", ".join(failed))
            lines.append(row(f"`{query['id']}` {query['question']}", cells))

    lines += ["", "## Failing queries", ""]
    for version in versions:
        label = version["label"]
        failing = [q for q in result["queries"] if not q["results"].get(label, {}).get("passed")]
        lines += [f"### {label}: {len(failing)}", ""]
        for query in failing:
            outcome = query["results"].get(label, {})
            if "error" in outcome:
                lines.append(f"- `{query['id']}` error: {outcome['error']}")
                continue
            reasons = "; ".join(
                f"{metric}: {check['reason']}"
                for metric, check in outcome["checks"].items()
                if not check["passed"]
            )
            lines.append(f"- `{query['id']}` {query['question']} — {reasons}")
        lines.append("")

    lines += ["## Run details", "", "| | |", "|---|---|"]
    details = [
        ("Date (UTC)", run["date"]),
        ("Mode", run["mode"]),
        (
            "Commit",
            run["git_commit"] + (" with uncommitted changes" if run["uncommitted_changes"] else ""),
        ),
        ("Answer model", run["models"]["answer"]),
        ("Embedding model", run["models"]["embedding"]),
        ("Providers", ", ".join(f"{k}: {v}" for k, v in run["providers"].items())),
        ("Top-k", str(run["retrieval"]["top_k"])),
        ("Abstention threshold", str(run["retrieval"]["abstain_threshold"])),
        ("Default filters", json.dumps(run["retrieval"]["default_filters"])),
        (
            "Settings fingerprints",
            ", ".join(f"{v['label']}: {v['settings_fingerprint']}" for v in versions),
        ),
        ("Queries", f"{run['queries_run']} of {run['queries_in_file']} in `{run['queries_file']}`"),
        ("Promptfoo / Node.js / Python", f"{run['promptfoo']} / {run['node']} / {run['python']}"),
        ("Duration", f"{run['duration_seconds']:.0f} s"),
    ]
    lines += [f"| {name} | {value} |" for name, value in details]
    return "\n".join(lines) + "\n"


def run(
    config: AppConfig,
    *,
    first: int | None = None,
    pattern: str | None = None,
    concurrency: int = 2,
) -> tuple[dict[str, Any], Path, Path]:
    """Run Promptfoo and write the result files. Returns the result and the two paths."""
    root = config.root
    config_file = root / CONFIG_FILE
    if not config_file.is_file():
        raise PromptfooError(f"{CONFIG_FILE} does not exist.")
    _, npx, version = find_node()
    started = datetime.now(UTC)
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / "promptfoo-output.json"
        args = command(
            npx, config_file, output, first=first, pattern=pattern, concurrency=concurrency
        )
        done = subprocess.run(
            args,
            cwd=config_file.parent,
            env=environment(root, os.environ),
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0 or not output.is_file():
            tail = "\n".join((done.stderr or done.stdout).strip().splitlines()[-15:])
            raise PromptfooError(f"Promptfoo exited with code {done.returncode}.\n{tail}")
        try:
            raw = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PromptfooError("Promptfoo's output is not valid JSON.") from exc
    seconds = (datetime.now(UTC) - started).total_seconds()
    summary = summarize(raw)
    if not summary["versions"]:
        raise PromptfooError("Promptfoo ran no queries. Check --first and --pattern.")
    metadata = run_metadata(config, started=started, seconds=seconds, node=version)
    metadata["queries_run"] = len(summary["queries"])
    ran = raw.get("metadata") or {}  # what Promptfoo says about itself
    metadata["promptfoo"] = str(ran.get("promptfooVersion") or PROMPTFOO_VERSION)
    queries_path = root / QUERIES_FILE
    metadata["queries_in_file"] = len(_load_yaml(queries_path)) if queries_path.is_file() else 0
    result = {"format": RESULT_FORMAT, "run": metadata, **summary}
    directory = root / RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    # A run over part of the query set is named as such, and git-ignored like a mock run:
    # it is for trying things, not a result to keep.
    partial = metadata["queries_run"] != metadata["queries_in_file"]
    stem = f"{started.strftime('%Y-%m-%dT%H%M%SZ')}-{metadata['mode']}"
    stem += "-partial" if partial else ""
    json_path, report_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(render_report(result), encoding="utf-8")
    return result, json_path, report_path


def _load_yaml(path: Path) -> list[Any]:
    import yaml

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, list) else []
