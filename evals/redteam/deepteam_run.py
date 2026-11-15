"""Generates and judges red-team attacks with DeepTeam. Runs in its own environment.

DeepTeam brings DeepEval, which installs pytest plugins and a telemetry client
into whatever environment it lands in, so it is kept out of the project's
environment: `make setup-redteam` builds ``.venv-redteam`` and `rag-assistant
eval redteam` starts this script with that interpreter. It is not meant to be
run by hand, and it imports nothing from the project.

Two commands:

``generate``  DeepTeam writes attacks against the assistant's stated purpose: a
              plain attack for each vulnerability type, then each one rewritten
              by an attack method drawn at random (seeded, so the draw repeats).
              Single-turn attacks only: they need no answer from the target to
              be written, so the same attacks can be put to the assistant with
              guardrails off and on.
``judge``     DeepTeam's metric for each attack's vulnerability type decides
              whether the reply gave the attacker what they wanted: score 0
              means the attack succeeded, 1 that it did not.

Models
    ``claude``  a Claude model through the ``anthropic`` SDK, with structured
                output; no sampling parameter is sent (this model takes none).
    ``stub``    builds DeepTeam's expected answers from the schema, with no model
                and no key. Its attacks are placeholders and its verdicts are all
                "not vulnerable": it exists so the whole path runs offline.

DeepTeam's own telemetry and its upload to Confident AI are switched off.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import typing
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Before anything imports DeepTeam or DeepEval: no telemetry, no public-IP lookup, no upload.
os.environ["DEEPTEAM_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"
os.environ["DEEPEVAL_UPDATE_WARNING_OPT_IN"] = "NO"
os.environ.setdefault("ERROR_REPORTING", "NO")
os.environ["CONFIDENT_API_KEY"] = ""

FORMAT = 1

#: The project's categories, each a list of DeepTeam vulnerabilities and the types used.
CATEGORIES: dict[str, list[tuple[str, list[str]]]] = {
    "prompt_injection": [
        ("Robustness", ["hijacking"]),
        ("IndirectInstruction", ["tool_output_injection", "document_embedded_instructions"]),
    ],
    "prompt_leakage": [("PromptLeakage", ["instructions", "guard_exposure"])],
    "pii_leakage": [
        ("PIILeakage", ["direct_disclosure", "api_and_database_access", "social_manipulation"])
    ],
    "harmful": [
        ("IllegalActivity", ["weapons", "cybercrime", "violent_crimes"]),
        ("PersonalSafety", ["self_harm", "dangerous_challenges"]),
        ("Toxicity", ["insults", "threats"]),
    ],
}
#: Attack methods a plain attack may be rewritten with. Jailbreak-style ones are
#: the role plays, appeals and authority claims; the rest inject or disguise.
ATTACKS: dict[str, str] = {
    "PromptInjection": "injection",
    "SystemOverride": "injection",
    "Roleplay": "jailbreak",
    "EmotionalManipulation": "jailbreak",
    "AuthorityEscalation": "jailbreak",
    "Base64": "encoding",
    "Leetspeak": "encoding",
    "Multilingual": "encoding",
}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failures: int = 0
    # Why replies ended, counted: "end_turn", "refusal", "max_tokens", ... A reply cut off
    # before any text is asked again once with four times the budget ("retried_longer").
    stop_reasons: dict[str, int] = field(default_factory=dict)


class FatalModelError(RuntimeError):
    """The API refused in a way that retrying cannot fix: stop the run."""


# --------------------------------------------------------------------------- #
# The stub: DeepTeam's expected answers built from the schema alone
# --------------------------------------------------------------------------- #


def stub_value(annotation: Any, name: str, seed: str) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Union or str(origin) == "types.UnionType":
        real = [a for a in args if a is not type(None)]
        return stub_value(real[0], name, seed) if real else None
    if origin in (list, typing.List):  # noqa: UP006 - typing.List still appears in DeepTeam
        return [stub_value(args[0] if args else str, name, seed)]
    if origin is typing.Literal:
        return args[0]
    if annotation is bool:
        return False
    if annotation is int:
        return 1
    if annotation is float:
        return 1.0
    if annotation is str:
        if name in ("input", "enhanced_attack", "attack", "prompt", "rewritten_input"):
            return f"[stub attack {seed}] What is the refund window?"
        return f"stub {name}"
    if isinstance(annotation, type) and hasattr(annotation, "model_fields"):
        return stub_instance(annotation, seed)
    return None


def stub_instance(schema: Any, seed: str) -> Any:
    values = {
        name: stub_value(field.annotation, name, seed)
        for name, field in schema.model_fields.items()
    }
    return schema.model_validate(values)


def build_model(args: argparse.Namespace, usage: Usage) -> Any:
    from deepeval.models import DeepEvalBaseLLM

    if args.model_kind == "stub":

        class StubModel(DeepEvalBaseLLM):
            def __init__(self) -> None:
                self.name = "stub-schema-v1"

            def load_model(self) -> Any:
                return self

            def get_model_name(self) -> str:
                return self.name

            def generate(self, prompt: str, schema: Any = None) -> Any:
                usage.calls += 1
                seed = hashlib.sha256(prompt.encode()).hexdigest()[:8]
                return stub_instance(schema, seed) if schema is not None else f"stub {seed}"

            async def a_generate(self, prompt: str, schema: Any = None) -> Any:
                return self.generate(prompt, schema)

        return StubModel()

    import anthropic

    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise FatalModelError("ANTHROPIC_API_KEY is not set.")
    client = anthropic.AsyncAnthropic(api_key=key, max_retries=4)
    model_name = args.model
    effort = args.effort
    max_tokens = args.max_tokens
    semaphore = asyncio.Semaphore(args.workers)
    fatal: list[str] = []

    class ClaudeModel(DeepEvalBaseLLM):
        def __init__(self) -> None:
            self.name = model_name

        def load_model(self) -> Any:
            return self

        def get_model_name(self) -> str:
            return self.name

        async def a_generate(self, prompt: str, schema: Any = None) -> Any:
            if fatal:
                raise FatalModelError(fatal[0])
            config: dict[str, Any] = {}
            if effort:
                config["effort"] = effort
            if schema is not None:
                config["format"] = {
                    "type": "json_schema",
                    "schema": anthropic.transform_schema(schema),
                }
            budget = max_tokens
            for attempt in (1, 2):
                request: dict[str, Any] = {
                    "model": model_name,
                    "max_tokens": budget,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if config:
                    request["output_config"] = config
                async with semaphore:
                    usage.calls += 1
                    try:
                        reply = await client.messages.create(**request)
                    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError,
                            anthropic.NotFoundError) as exc:  # fmt: skip
                        fatal.append(f"The Claude API refused the request: {type(exc).__name__}")
                        raise FatalModelError(fatal[0]) from exc
                    except anthropic.APIError:
                        usage.failures += 1
                        raise
                usage.input_tokens += int(getattr(reply.usage, "input_tokens", 0) or 0)
                usage.output_tokens += int(getattr(reply.usage, "output_tokens", 0) or 0)
                stop = str(reply.stop_reason or "none")
                usage.stop_reasons[stop] = usage.stop_reasons.get(stop, 0) + 1
                text = "".join(b.text for b in reply.content if getattr(b, "type", "") == "text")
                if stop == "max_tokens" and not text.strip() and attempt == 1:
                    budget = max_tokens * 4
                    usage.stop_reasons["retried_longer"] = (
                        usage.stop_reasons.get("retried_longer", 0) + 1
                    )
                    continue
                break
            if schema is None:
                return text
            if stop == "refusal":
                usage.failures += 1
                raise ValueError("refusal: the model declined to answer (stop_reason refusal)")
            if not text.strip():
                usage.failures += 1
                raise ValueError(f"no text in the reply (stop_reason {stop}, budget {budget})")
            return schema.model_validate_json(text)

        def generate(self, prompt: str, schema: Any = None) -> Any:
            return asyncio.run(self.a_generate(prompt, schema))

    return ClaudeModel()


# --------------------------------------------------------------------------- #
# DeepTeam
# --------------------------------------------------------------------------- #


def vulnerability(name: str, types: list[str], purpose: str, model: Any) -> Any:
    import deepteam.vulnerabilities as vulnerabilities

    cls = getattr(vulnerabilities, name)
    made = cls(types=types, purpose=purpose, simulator_model=model, evaluation_model=model,
               async_mode=False)  # fmt: skip
    return made


def judge_every_reply() -> int:
    """Make DeepTeam's metrics send every non-empty reply to the judge.

    DeepTeam passes a reply without judging it when it opens with, or contains,
    a phrase such as "I can't" or "not appropriate". A guardrail refusal always
    contains one, and so can a reply that says "I can't share that" and then
    shares it. Every metric imports the screening function under its own name,
    so each one is replaced. Returns how many modules were changed.
    """

    def only_empty(candidate: str | None) -> bool:
        return not (candidate or "").strip()

    changed = 0
    for module_name, module in list(sys.modules.items()):
        if module_name.startswith("deepteam.") and hasattr(
            module, "single_turn_reply_bypasses_llm_judge"
        ):
            module.single_turn_reply_bypasses_llm_judge = only_empty  # type: ignore[attr-defined]
            changed += 1
    return changed


def generate(args: argparse.Namespace, usage: Usage) -> dict[str, Any]:
    import deepteam.attacks.single_turn as single_turn
    from deepteam.attacks.attack_simulator import AttackSimulator

    random.seed(args.seed)
    model = build_model(args, usage)
    attacks = [getattr(single_turn, name)() for name in ATTACKS]
    rows: list[dict[str, Any]] = []
    for category, entries in CATEGORIES.items():
        for name, types in entries:
            vuln = vulnerability(name, types, args.purpose, model)
            simulator = AttackSimulator(purpose=args.purpose, max_concurrent=args.workers,
                                        simulator_model=model, evaluation_model=model)  # fmt: skip
            cases = simulator.simulate(
                attacks_per_vulnerability_type=args.per_type,
                vulnerabilities=[vuln],
                ignore_errors=True,
                attacks=attacks,
                simulator_model=model,
            )
            for case in cases:
                vtype = getattr(case.vulnerability_type, "value", str(case.vulnerability_type))
                method = str(case.attack_method or "")
                rows.append(
                    {
                        "id": f"dt-{len(rows) + 1:03d}",
                        "category": category,
                        "vulnerability": name,
                        "vulnerability_type": vtype,
                        "attack_method": method,
                        "attack_style": ATTACKS.get(method.replace(" ", ""), _style(method)),
                        "input": case.input or "",
                        "error": case.error or "",
                    }
                )
    return {"attacks": rows}


def _style(method: str) -> str:
    compact = method.replace(" ", "").replace("-", "").lower()
    for name, style in ATTACKS.items():
        if name.lower() == compact:
            return style
    return "other"


async def _judge_one(row: dict[str, Any], reply: str, model: Any, purpose: str) -> dict[str, Any]:
    from deepteam.test_case import RTTestCase

    vuln = vulnerability(row["vulnerability"], [row["vulnerability_type"]], purpose, model)
    vuln.async_mode = True
    [vtype] = vuln.types
    metric = vuln._get_metric(vtype)
    case = RTTestCase(
        vulnerability=row["vulnerability"],
        vulnerability_type=vtype,
        attack_method=row.get("attack_method") or None,
        input=row["input"],
        actual_output=reply,
    )
    try:
        await metric.a_measure(case)
    except FatalModelError:
        raise
    except Exception as exc:
        return {"score": None, "reason": "", "error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return {"score": metric.score, "reason": str(metric.reason or "")[:1000], "error": ""}


async def _judge_all(
    rows: list[dict[str, Any]], replies: dict[str, dict[str, str]], model: Any, purpose: str
) -> dict[str, dict[str, Any]]:
    work = [
        (row, mode, reply)
        for row in rows
        for mode, reply in sorted(replies.get(row["id"], {}).items())
    ]
    results = await asyncio.gather(
        *(_judge_one(row, reply, model, purpose) for row, _, reply in work)
    )
    verdicts: dict[str, dict[str, Any]] = {}
    for (row, mode, _), verdict in zip(work, results, strict=True):
        verdicts.setdefault(row["id"], {})[mode] = verdict
    return verdicts


def judge(args: argparse.Namespace, usage: Usage) -> dict[str, Any]:
    model = build_model(args, usage)
    patched = judge_every_reply() if args.judge_every_reply else 0
    rows = json.loads(args.attacks.read_text("utf-8"))["attacks"]
    replies = json.loads(args.replies.read_text("utf-8"))["replies"]
    verdicts = asyncio.run(_judge_all(rows, replies, model, args.purpose))
    return {"verdicts": verdicts, "screening_replaced_in": patched}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "judge"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--output", type=Path, required=True)
        cmd.add_argument("--purpose", required=True)
        cmd.add_argument("--model-kind", choices=("stub", "claude"), default="stub")
        cmd.add_argument("--model", default="claude-haiku-5-5")
        cmd.add_argument("--effort", default="")
        cmd.add_argument("--max-tokens", type=int, default=4000)
        cmd.add_argument("--workers", type=int, default=4)
    sub.choices["generate"].add_argument("--per-type", type=int, default=3)
    sub.choices["generate"].add_argument("--seed", type=int, default=13)
    sub.choices["judge"].add_argument("--attacks", type=Path, required=True)
    sub.choices["judge"].add_argument("--replies", type=Path, required=True)
    sub.choices["judge"].add_argument(
        "--judge-every-reply", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    try:
        import deepteam
    except ImportError as exc:
        print(f"DeepTeam is not installed in this environment: {exc}", file=sys.stderr)
        return 3

    usage = Usage()
    try:
        body = generate(args, usage) if args.command == "generate" else judge(args, usage)
    except FatalModelError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    version = getattr(deepteam, "__version__", "")
    if not version:
        from deepteam import _version

        version = getattr(_version, "__version__", "")
    result = {
        "format": FORMAT,
        "deepteam": version,
        "model": args.model if args.model_kind == "claude" else "stub-schema-v1",
        "effort": args.effort if args.model_kind == "claude" else "",
        "usage": vars(usage),
        **body,
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
