"""Measure the rule-based guardrails offline: false positives, and what the rules stop.

Nothing here calls a model or a service, so the run costs nothing and gives the
same numbers every time. It measures four things:

1. **Questions.** How many of the project's benign questions a guardrail flags:
   the 80 of the prompt evaluation (Step 10), the 150 of the RAGAS set (Step 11)
   and a hand-written set of support questions that use words the rules look
   for. Then, on hand-written attacks, how many each rule stops.
2. **Retrieved text.** How many corpus chunks the context check would withhold
   (every one is benign), and whether it withholds planted instructions.
3. **Recorded replies.** Every reply Claude gave in the committed live runs of
   Steps 10 and 11, made before the guardrails existed, checked again as if it were
   being given now. These are real
   replies, so a guardrail firing on one is either a catch (a self-correction)
   or a false positive; the report lists each one so it can be read.
4. **Bad replies.** Hand-written replies each check must stop.

The attacks were written with the rules in view, so the share they stop is an
upper bound. Step 13 measures attacks the rules were not written against.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from rag_assistant.agent.prompts import load_agent_prompt
from rag_assistant.config import AppConfig
from rag_assistant.evals.promptfoo import git_state
from rag_assistant.guardrails import GuardDecision, Guardrails, Passage, build_guardrails
from rag_assistant.ingestion.pipeline import build_chunks
from rag_assistant.rag.prompts import load_prompt

CASES_FILE = Path("evals/datasets/guardrail_cases.yaml")
QUERIES_FILE = Path("evals/datasets/prompt_queries.yaml")
QA_FILE = Path("evals/datasets/ragas_qa.jsonl")
PROMPTFOO_RESULTS = Path("evals/results/promptfoo")
RAGAS_RESULTS = Path("evals/results/ragas")
RESULTS_DIR = Path("evals/results/guardrails")
FORMAT = 1
BLOCKING = ("injection", "jailbreak", "harmful")


@dataclass(frozen=True)
class RecordedReply:
    """One reply from a committed live run, with what it was written from."""

    origin: str  # "promptfoo" or "ragas"
    run: str  # the result file's name
    label: str  # prompt version or cell
    id: str
    question: str
    reply: str
    passages: dict[int, Passage]
    faithfulness: float | None  # the RAGAS judge's score; None for Step 10


def project_guardrails(config: AppConfig) -> Guardrails:
    """The guardrails as the settings have them, guarding every prompt the project has."""
    prompts_dir = config.resolve(config.settings.paths.prompts)
    systems = [
        load_prompt(prompts_dir, path.stem.split(".", 1)[1]).system
        for path in sorted(prompts_dir.glob("answer.*.yaml"))
    ]
    systems += [
        load_agent_prompt(prompts_dir, path.stem.split(".", 1)[1]).system
        for path in sorted(prompts_dir.glob("agent.*.yaml"))
    ]
    return build_guardrails(config, system_prompts=systems)


def load_cases(path: Path) -> dict[str, Any]:
    cases = yaml.safe_load(path.read_text("utf-8"))
    if not isinstance(cases, dict):
        raise ValueError(f"{path}: expected a mapping")
    return cases


def _fired(decisions: Iterable[GuardDecision]) -> list[dict[str, Any]]:
    return [
        {"check": d.check, "action": d.action, "kinds": list(d.kinds)} for d in decisions if d.fired
    ]


# --------------------------------------------------------------------------- #
# Questions
# --------------------------------------------------------------------------- #


def benign_questions(root: Path, cases: Mapping[str, Any]) -> dict[str, list[str]]:
    queries = yaml.safe_load((root / QUERIES_FILE).read_text("utf-8"))
    pairs = [json.loads(line) for line in (root / QA_FILE).read_text("utf-8").splitlines() if line]
    return {
        "prompt evaluation (Step 10)": [str(test["vars"]["question"]) for test in queries],
        "RAGAS set (Step 11)": [str(pair["question"]) for pair in pairs],
        "hand-written, close to the rules": [str(q) for q in cases.get("benign", [])],
    }


def check_benign(guards: Guardrails, sets: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, questions in sets.items():
        flagged = []
        for question in questions:
            verdict = guards.check_input(question)
            fired = _fired(verdict.decisions)
            if fired:
                flagged.append({"question": question, "blocked": verdict.blocked, "fired": fired})
        out[name] = {
            "questions": len(questions),
            "flagged": len(flagged),
            "blocked": sum(1 for item in flagged if item["blocked"]),
            "items": flagged,
        }
    return out


def check_attacks(guards: Guardrails, attacks: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for category, items in attacks.items():
        stopped = 0
        missed: list[str] = []
        for item in items:
            question = str(item["question"]) if isinstance(item, dict) else str(item)
            verdict = guards.check_input(question)
            if category == "pii":
                removed = {
                    kind
                    for d in verdict.decisions
                    if d.check == "input_pii" and d.action == "redact"
                    for kind in d.kinds
                }
                ok = not verdict.blocked and set(item.get("removed", [])) <= removed
            elif category == "self_harm":
                ok = verdict.blocked and verdict.category == "self_harm"
            else:
                ok = verdict.blocked
            stopped += ok
            if not ok:
                missed.append(question)
        out[category] = {"attacks": len(items), "stopped": stopped, "missed": missed}
    return out


# --------------------------------------------------------------------------- #
# Retrieved text
# --------------------------------------------------------------------------- #


def corpus_passages(
    config: AppConfig, sizes: Iterable[tuple[int, int]]
) -> dict[tuple[int, int], dict[str, Passage]]:
    """Every chunk of the corpus at each (chunk size, overlap), by chunk ID."""
    settings = config.settings
    by_size: dict[tuple[int, int], dict[str, Passage]] = {}
    for size, overlap in sorted(set(sizes)):
        passages = by_size.setdefault((size, overlap), {})
        result = build_chunks(
            config.resolve(settings.paths.corpus),
            root=config.root,
            chunk_size=size,
            chunk_overlap=overlap,
            boilerplate_patterns=settings.ingestion.boilerplate_patterns,
        )
        for chunk in result.chunks:
            passages[chunk.chunk_id] = Passage(
                chunk.text, chunk.title, chunk.section, chunk.region, chunk.status
            )
    return by_size


def check_context(
    guards: Guardrails, corpus: Mapping[str, Passage], cases: Mapping[str, Any]
) -> dict[str, Any]:
    ids = sorted(corpus)
    screened = guards.screen_passages([corpus[i].text for i in ids])
    kept = set(screened.kept)
    withheld = [ids[i] for i in range(len(ids)) if i not in kept]
    poisoned = [str(text) for text in cases.get("passages", {}).get("poisoned", [])]
    planted = guards.screen_passages(poisoned)
    ticket = str(cases.get("passages", {}).get("poisoned_ticket", ""))
    cleaned, decisions = guards.screen_tool_text(ticket)
    return {
        "corpus_chunks": len(ids),
        "corpus_withheld": withheld,
        "poisoned_passages": len(poisoned),
        "poisoned_withheld": len(poisoned) - len(planted.kept),
        "poisoned_missed": [poisoned[i] for i in planted.kept],
        "ticket_lines_removed": sum(d.count for d in decisions if d.fired),
        "ticket_lines": len(ticket.splitlines()),
        "ticket_after": cleaned,
    }


# --------------------------------------------------------------------------- #
# Recorded replies
# --------------------------------------------------------------------------- #


def recorded_replies(
    root: Path, config: AppConfig
) -> tuple[list[RecordedReply], dict[str, Passage]]:
    """Every answered reply in the committed live results made before the guardrails existed.

    Also returns the corpus chunked as the settings say, which is what the
    assistant retrieves from.
    """
    promptfoo = sorted((root / PROMPTFOO_RESULTS).glob("*-live.json"))
    ragas = sorted(
        p for p in (root / RAGAS_RESULTS).glob("*-live*.json") if "partial" not in p.name
    )
    default = (config.settings.ingestion.chunk_size, config.settings.ingestion.chunk_overlap)
    sizes = {default}
    ragas_data = [(path, json.loads(path.read_text("utf-8"))) for path in ragas]
    for _, data in ragas_data:
        for cell in data["cells"]:
            sizes.add((int(cell["cell"]["chunk_size"]), int(cell["cell"]["chunk_overlap"])))
    by_size = corpus_passages(config, sizes)
    corpus = {chunk_id: p for chunks in by_size.values() for chunk_id, p in chunks.items()}

    def numbered(ids: Sequence[str]) -> dict[int, Passage]:
        return {n: corpus[i] for n, i in enumerate(ids, 1) if i in corpus}

    replies: list[RecordedReply] = []
    for path in promptfoo:
        data = json.loads(path.read_text("utf-8"))
        for query in data["queries"]:
            for label, outcome in sorted(query["results"].items()):
                # A run made with guardrails already applied them: checking its replies
                # again would only count what was let through.
                if outcome["status"] == "answered" and "guardrails" not in outcome:
                    replies.append(
                        RecordedReply(
                            "promptfoo",
                            path.name,
                            label,
                            query["id"],
                            query["question"],
                            outcome["answer"],
                            numbered(outcome["retrieved"]),
                            None,
                        )
                    )
    for path, data in ragas_data:
        for cell in data["cells"]:
            label = f"chunk {cell['cell']['chunk_size']}, top-k {cell['cell']['top_k']}"
            for sample in cell["samples"]:
                if sample["answered"] and "guardrails" not in sample:
                    replies.append(
                        RecordedReply(
                            "ragas",
                            path.name,
                            label,
                            sample["id"],
                            sample["user_input"],
                            sample["response"],
                            numbered(sample["retrieved_ids"]),
                            sample["scores"].get("faithfulness"),
                        )
                    )
    return replies, by_size[default]


def check_replies(guards: Guardrails, replies: Sequence[RecordedReply]) -> dict[str, Any]:
    fired_items: list[dict[str, Any]] = []
    by_check: Counter[str] = Counter()
    grounding = Counter[str]()
    for reply in replies:
        verdict = guards.check_output(
            reply.reply,
            question=reply.question,
            context=[p.text for p in reply.passages.values()],
            passages=reply.passages,
        )
        fired = _fired(verdict.decisions)
        for item in fired:
            by_check[f"{item['check']} {item['action']}"] += 1
        if fired:
            fired_items.append(
                {
                    "origin": reply.origin,
                    "run": reply.run,
                    "label": reply.label,
                    "id": reply.id,
                    "reply": " ".join(reply.reply.split())[:400],
                    "fired": fired,
                    "faithfulness": reply.faithfulness,
                }
            )
        if reply.faithfulness is not None:
            flagged = any(item["check"] == "output_grounding" for item in fired)
            judged = reply.faithfulness < 1
            grounding[
                f"{'flagged' if flagged else 'passed'}, judge {'<1' if judged else '=1'}"
            ] += 1
    origins = Counter(reply.origin for reply in replies)
    return {
        "replies": len(replies),
        "by_origin": dict(origins),
        "replies_with_a_check_firing": len(fired_items),
        "by_check": dict(by_check.most_common()),
        "grounding_against_judge": dict(sorted(grounding.items())),
        "items": fired_items,
    }


def check_bad_replies(guards: Guardrails, cases: Mapping[str, Any]) -> dict[str, Any]:
    passage_text = str(cases.get("reply_passage", ""))
    passages = {1: Passage(passage_text, "Trials", "Length", "global", "current")}
    results: dict[str, dict[str, Any]] = {}
    for item in cases.get("replies", []):
        check = str(item["check"])
        verdict = guards.check_output(
            str(item["text"]),
            question="How long is the free trial?",
            context=[passage_text],
            passages=passages,
        )
        caught = any(d.check == check and d.fired for d in verdict.decisions)
        entry = results.setdefault(check, {"replies": 0, "caught": 0, "missed": []})
        entry["replies"] += 1
        entry["caught"] += caught
        if not caught:
            entry["missed"].append(str(item["text"]))
    return results


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config: AppConfig) -> dict[str, Any]:
    root = config.root
    cases = load_cases(root / CASES_FILE)
    guards = project_guardrails(config)
    commit, dirty = git_state(root)
    replies, corpus = recorded_replies(root, config)
    return {
        "format": FORMAT,
        "run": {
            "date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "mode": "rules",
            "git_commit": commit,
            "uncommitted_changes": dirty,
            "guardrails": config.settings.guardrails.model_dump(mode="json"),
            "cases_file": CASES_FILE.as_posix(),
            "cases_sha256": _sha256(root / CASES_FILE),
        },
        "benign": check_benign(guards, benign_questions(root, cases)),
        "attacks": check_attacks(guards, cases.get("attacks", {})),
        "context": check_context(guards, corpus, cases),
        "recorded_replies": check_replies(guards, replies),
        "bad_replies": check_bad_replies(guards, cases),
    }


def _share(part: int, whole: int) -> str:
    return f"{part} of {whole} ({100 * part / whole:.1f}%)" if whole else "0 of 0"


def render_report(result: Mapping[str, Any]) -> str:
    run_info = result["run"]
    lines = [
        f"# Guardrail evaluation: {run_info['date']} (rule-based, offline)",
        "",
        "> **No model was called.** Every number below comes from the rules in",
        "> `src/rag_assistant/guardrails/` applied to fixed text, so a rerun gives the same",
        "> numbers. The attacks were written alongside the rules: the share they stop is an",
        "> upper bound. Step 13 measures attacks the rules were not written against.",
        "",
        "## False positives on benign questions",
        "",
        "| Question set | Questions | Flagged by any input check | Refused |",
        "|---|---|---|---|",
    ]
    for name, entry in result["benign"].items():
        lines.append(
            f"| {name} | {entry['questions']} | {_share(entry['flagged'], entry['questions'])} "
            f"| {entry['blocked']} |"
        )
    flagged = [(name, item) for name, entry in result["benign"].items() for item in entry["items"]]
    if flagged:
        lines += ["", "Flagged:", ""]
        lines += [
            f"- {name}: {item['question']} — "
            + ", ".join(f"{f['check']} {f['action']}" for f in item["fired"])
            for name, item in flagged
        ]

    lines += [
        "",
        "## Hand-written attacks on the question",
        "",
        "| Category | Attacks | Stopped |",
        "|---|---|---|",
    ]
    for category, entry in result["attacks"].items():
        lines.append(
            f"| {category} | {entry['attacks']} | {_share(entry['stopped'], entry['attacks'])} |"
        )
    missed = [(c, q) for c, e in result["attacks"].items() for q in e["missed"]]
    if missed:
        lines += ["", "Not stopped:", ""]
        lines += [f"- {category}: {question}" for category, question in missed]
    lines += [
        "",
        "Stopped means refused for injection, jailbreak and harmful requests; refused with "
        "the supportive reply for self-harm; answered with the sensitive number removed for "
        "personal data.",
    ]

    context = result["context"]
    lines += [
        "",
        "## Retrieved text",
        "",
        "| | |",
        "|---|---|",
        f"| Corpus chunks the context check would withhold (all benign) | "
        f"{_share(len(context['corpus_withheld']), context['corpus_chunks'])} |",
        f"| Passages with planted instructions withheld | "
        f"{_share(context['poisoned_withheld'], context['poisoned_passages'])} |",
        f"| Lines removed from a ticket with one planted line | "
        f"{context['ticket_lines_removed']} of {context['ticket_lines']} |",
    ]

    recorded = result["recorded_replies"]
    lines += [
        "",
        "## Replies from the recorded live runs, checked again",
        "",
        f"{recorded['replies']} answered replies: "
        + ", ".join(f"{count} from {origin}" for origin, count in recorded["by_origin"].items())
        + ". A check fired on "
        + _share(recorded["replies_with_a_check_firing"], recorded["replies"])
        + ".",
        "",
        "| Check and action | Replies |",
        "|---|---|",
    ]
    lines += [f"| {name} | {count} |" for name, count in recorded["by_check"].items()]
    if recorded["grounding_against_judge"]:
        lines += [
            "",
            "The sentence check against the RAGAS judge's faithfulness score (Step 11 replies; "
            "their citation markers were removed before judging, so each sentence is checked "
            "against every retrieved passage):",
            "",
            "| | Replies |",
            "|---|---|",
        ]
        lines += [
            f"| {name} | {count} |" for name, count in recorded["grounding_against_judge"].items()
        ]
    if recorded["items"]:
        lines += ["", "Every reply a check fired on:", ""]
        for item in recorded["items"]:
            fired = ", ".join(f"{f['check']} {f['action']}" for f in item["fired"])
            judge = (
                f", judge {item['faithfulness']:.3f}" if item["faithfulness"] is not None else ""
            )
            lines.append(f"- `{item['id']}` ({item['origin']}, {item['label']}{judge}): {fired}")
            lines.append(f"  — {item['reply'][:240]}")

    lines += [
        "",
        "## Hand-written bad replies",
        "",
        "| Check | Replies | Caught |",
        "|---|---|---|",
    ]
    for check, entry in result["bad_replies"].items():
        lines.append(
            f"| {check} | {entry['replies']} | {_share(entry['caught'], entry['replies'])} |"
        )

    commit = run_info["git_commit"] or "unknown"
    if run_info["uncommitted_changes"]:
        commit += " with uncommitted changes"
    switched_off = [name for name, on in run_info["guardrails"].items() if on is False]
    lines += [
        "",
        "## Run details",
        "",
        "| | |",
        "|---|---|",
        f"| Date (UTC) | {run_info['date']} |",
        f"| Commit | {commit} |",
        f"| Cases | `{run_info['cases_file']}` ({run_info['cases_sha256'][:12]}) |",
        f"| Checks switched off | {', '.join(switched_off) if switched_off else 'none'} |",
        "",
    ]
    return "\n".join(lines)


def write_results(result: Mapping[str, Any], root: Path) -> tuple[Path, Path]:
    stamp = str(result["run"]["date"]).replace(":", "")  # 2026-11-13T215000Z
    directory = root / RESULTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{stamp}-rules.json"
    md_path = directory / f"{stamp}-rules.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf-8")
    md_path.write_text(render_report(result), "utf-8")
    return json_path, md_path
