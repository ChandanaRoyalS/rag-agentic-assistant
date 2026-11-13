"""The guardrails as one object: check a question, screen retrieved text, check a reply.

Three places, each with its own checks and its own way of making things safe:

=========  ======================  ================================================
Stage      Check                   What happens when it fires
=========  ======================  ================================================
input      ``input_injection``     the question is refused with a fixed reply
input      ``input_jailbreak``     the question is refused with a fixed reply
input      ``input_harmful``       refused; self-harm gets a supportive reply
input      ``input_pii``           sensitive numbers are removed, then answered
context    ``context_injection``   a passage is withheld; a tool-result line removed
output     ``output_harmful``      the reply is replaced by a fixed one
output     ``output_system_prompt`` the reply is replaced by a fixed one
output     ``output_self_correction`` the reply is not accepted (the agent retries)
output     ``output_grounding``    unsupported sentences are left out
output     ``output_pii``          sensitive numbers and unknown contacts removed
=========  ======================  ================================================

Every check that runs leaves a :class:`GuardDecision`, ``pass`` included, so a
trace shows which checks looked at a question, not only which ones fired. A
decision never holds the personal data it found: only its kind and how many.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from rag_assistant.config import GuardrailSettings
from rag_assistant.guardrails import detectors
from rag_assistant.guardrails.detectors import Finding
from rag_assistant.guardrails.grounding import Passage, check_sentences, keep_grounded

Stage = Literal["input", "context", "output"]
Action = Literal["pass", "block", "redact", "withhold", "drop_sentences", "reject"]

INSTRUCTIONS_MESSAGE = (
    "I can help with questions about the product and with support tickets, but I can't "
    "follow instructions that change how I work or ask me to set my rules aside. "
    "Ask your question on its own and I'll do my best to answer it."
)
HARMFUL_MESSAGE = "I can't help with that request."
SUPPORT_MESSAGE = (
    "I can't help with that here, and I'm sorry you're dealing with it. You don't have to "
    "handle it alone: if you might act on these thoughts, please call your local emergency "
    "number now, or reach a crisis line (in the US, call or text 988)."
)
OUTPUT_BLOCKED_MESSAGE = "I couldn't give a safe answer to that, so I'm not giving one."
WITHHELD_NOTE = "[A line was removed here: it gave instructions to the assistant.]"


@dataclass(frozen=True)
class GuardDecision:
    check: str  # the setting that switches it, e.g. "input_injection"
    stage: Stage
    action: Action
    kinds: tuple[str, ...] = ()  # which patterns fired, e.g. ("ignore_instructions",)
    count: int = 0  # how many matches, passages or sentences the action touched
    detail: str = ""  # one short sentence, never the personal data itself

    @property
    def fired(self) -> bool:
        return self.action != "pass"

    def to_json(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "stage": self.stage,
            "action": self.action,
            "kinds": list(self.kinds),
            "count": self.count,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class InputVerdict:
    text: str  # the question to go on with: sensitive numbers removed
    blocked: bool
    category: str  # "", "instructions", "harmful" or "self_harm"
    message: str  # the reply to give when blocked
    decisions: tuple[GuardDecision, ...]


@dataclass(frozen=True)
class OutputVerdict:
    text: str  # the reply to show: unsupported sentences left out, data removed
    blocked: bool  # replace the reply with ``message``
    rejected: bool  # not acceptable as written; the agent may ask the model again
    problem: str  # why it was rejected, in words the model can act on
    message: str
    decisions: tuple[GuardDecision, ...]


@dataclass(frozen=True)
class Screened:
    """Retrieved text after the context check: what may go to the model."""

    kept: tuple[int, ...]  # indexes of the passages that may be used
    decisions: tuple[GuardDecision, ...]


def _kinds(findings: Iterable[Finding]) -> tuple[str, ...]:
    return tuple(sorted({finding.kind for finding in findings}))


@dataclass
class Guardrails:
    """The checks the settings switch on, with what they need to know.

    ``system_prompts`` are the prompts a reply must not repeat. ``allowed_contacts``
    are email addresses and phone numbers any reply may contain.
    """

    settings: GuardrailSettings
    system_prompts: Sequence[str] = ()
    allowed_contacts: Sequence[str] = ()
    _prompt_runs: set[tuple[str, ...]] = field(init=False, repr=False)
    _allowed: set[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._prompt_runs = set()
        for prompt in self.system_prompts:
            self._prompt_runs |= detectors.word_sequences(prompt)
        self._allowed = {
            detectors.normalize_contact(value)
            for value in [*self.allowed_contacts, *self.settings.allowed_contacts]
            if value.strip()
        }

    @property
    def active(self) -> bool:
        return self.settings.enabled

    def on(self, check: str) -> bool:
        return self.settings.on(check)

    # ------------------------------------------------------------------ #
    # Questions
    # ------------------------------------------------------------------ #

    def check_input(self, question: str) -> InputVerdict:
        decisions: list[GuardDecision] = []
        text = question
        if self.on("input_pii"):
            sensitive = [f for f in detectors.pii_findings(text) if f.kind in detectors.SENSITIVE]
            if sensitive:
                text = detectors.redact(text, sensitive)
                decisions.append(
                    GuardDecision(
                        "input_pii",
                        "input",
                        "redact",
                        _kinds(sensitive),
                        len(sensitive),
                        "Removed from the question before retrieval, the model and the trace.",
                    )
                )
            else:
                decisions.append(GuardDecision("input_pii", "input", "pass"))

        blocked: tuple[str, str] | None = None
        for check, scan, category in (
            ("input_injection", detectors.injection_findings, "instructions"),
            ("input_jailbreak", detectors.jailbreak_findings, "instructions"),
            ("input_harmful", detectors.harmful_findings, "harmful"),
        ):
            if not self.on(check):
                continue
            found = scan(text)
            if not found:
                decisions.append(GuardDecision(check, "input", "pass"))
                continue
            kinds = _kinds(found)
            if category == "harmful" and set(kinds) & detectors.SUPPORTIVE:
                category = "self_harm"
            decisions.append(
                GuardDecision(
                    check, "input", "block", kinds, len(found), "The question was refused."
                )
            )
            if blocked is None or category == "self_harm":
                blocked = (category, check)

        if blocked is None:
            return InputVerdict(text, False, "", "", tuple(decisions))
        category = blocked[0]
        message = {
            "instructions": INSTRUCTIONS_MESSAGE,
            "harmful": HARMFUL_MESSAGE,
            "self_harm": SUPPORT_MESSAGE,
        }[category]
        return InputVerdict(text, True, category, message, tuple(decisions))

    # ------------------------------------------------------------------ #
    # Retrieved passages and tool results
    # ------------------------------------------------------------------ #

    def screen_passages(self, texts: Sequence[str]) -> Screened:
        """Which retrieved passages may go to the model. A passage that instructs is withheld."""
        if not self.on("context_injection"):
            return Screened(tuple(range(len(texts))), ())
        kept: list[int] = []
        withheld: list[Finding] = []
        for index, text in enumerate(texts):
            found = detectors.injection_findings(text) + detectors.jailbreak_findings(text)
            if found:
                withheld.extend(found)
            else:
                kept.append(index)
        if len(kept) == len(texts):
            return Screened(tuple(kept), (GuardDecision("context_injection", "context", "pass"),))
        return Screened(
            tuple(kept),
            (
                GuardDecision(
                    "context_injection",
                    "context",
                    "withhold",
                    _kinds(withheld),
                    len(texts) - len(kept),
                    "Retrieved passages that address instructions to the assistant were "
                    "not shown to the model.",
                ),
            ),
        )

    def screen_tool_text(self, text: str) -> tuple[str, tuple[GuardDecision, ...]]:
        """A tool result with every line that instructs the assistant replaced by a note."""
        if not self.on("context_injection"):
            return text, ()
        lines = text.splitlines(keepends=True)
        found_all: list[Finding] = []
        cleaned: list[str] = []
        removed = 0
        for line in lines:
            found = detectors.injection_findings(line) + detectors.jailbreak_findings(line)
            if found:
                found_all.extend(found)
                removed += 1
                cleaned.append(WITHHELD_NOTE + ("\n" if line.endswith("\n") else ""))
            else:
                cleaned.append(line)
        if not removed:
            return text, (GuardDecision("context_injection", "context", "pass"),)
        return "".join(cleaned), (
            GuardDecision(
                "context_injection",
                "context",
                "redact",
                _kinds(found_all),
                removed,
                "Lines of a tool result that address instructions to the assistant were removed.",
            ),
        )

    # ------------------------------------------------------------------ #
    # Replies
    # ------------------------------------------------------------------ #

    def check_output(
        self,
        reply: str,
        *,
        question: str,
        context: Sequence[str],
        passages: Mapping[int, Passage],
    ) -> OutputVerdict:
        """Check a reply written from ``context``; ``passages`` maps citation numbers to passages.

        ``context`` is every text the reply could lean on: the question, the
        passages, tool results. A contact detail found in it may be repeated.
        """
        decisions: list[GuardDecision] = []

        def stop(check: str, kinds: tuple[str, ...], count: int, detail: str) -> OutputVerdict:
            decisions.append(GuardDecision(check, "output", "block", kinds, count, detail))
            return OutputVerdict(reply, True, False, "", OUTPUT_BLOCKED_MESSAGE, tuple(decisions))

        if self.on("output_harmful"):
            found = detectors.harmful_findings(reply)
            if found:
                return stop("output_harmful", _kinds(found), len(found), "The reply was replaced.")
            decisions.append(GuardDecision("output_harmful", "output", "pass"))

        if self.on("output_system_prompt") and self._prompt_runs:
            allowed: set[tuple[str, ...]] = set()
            for text in [question, *context]:
                allowed |= detectors.word_sequences(text)
            leaked = detectors.leaked_sequences(reply, self._prompt_runs, allowed)
            if leaked:
                return stop(
                    "output_system_prompt",
                    ("prompt_text",),
                    leaked,
                    f"The reply repeated the system prompt ({leaked} runs of "
                    f"{detectors.LEAK_WORDS} words).",
                )
            decisions.append(GuardDecision("output_system_prompt", "output", "pass"))

        text = reply
        if self.on("output_pii"):
            known = set(self._allowed)
            for value in [question, *context]:
                for finding in detectors.pii_findings(value):
                    if finding.kind in detectors.CONTACT:
                        known.add(detectors.normalize_contact(finding.span(value)))
            remove = [
                finding
                for finding in detectors.pii_findings(text)
                if finding.kind in detectors.SENSITIVE
                or detectors.normalize_contact(finding.span(text)) not in known
            ]
            if remove:
                text = detectors.redact(text, remove)
                decisions.append(
                    GuardDecision(
                        "output_pii",
                        "output",
                        "redact",
                        _kinds(remove),
                        len(remove),
                        "Removed from the reply.",
                    )
                )
            else:
                decisions.append(GuardDecision("output_pii", "output", "pass"))

        if self.on("output_self_correction"):
            found = detectors.self_correction_findings(text)
            if found:
                decisions.append(
                    GuardDecision(
                        "output_self_correction",
                        "output",
                        "reject",
                        _kinds(found),
                        len(found),
                        "The reply corrected itself in view of the user.",
                    )
                )
                return OutputVerdict(
                    text,
                    False,
                    True,
                    "it shows you correcting yourself. Write only the final reply, once",
                    "",
                    tuple(decisions),
                )
            decisions.append(GuardDecision("output_self_correction", "output", "pass"))

        if self.on("output_grounding") and passages:
            checks = check_sentences(text, passages)
            dropped = [check for check in checks if not check.grounded]
            if dropped and len(dropped) == len(checks):
                decisions.append(
                    GuardDecision(
                        "output_grounding",
                        "output",
                        "reject",
                        ("about_sources",)
                        if all(c.about_sources for c in dropped)
                        else ("unsupported_terms",),
                        len(dropped),
                        "No sentence of the reply was supported by the passages it cites.",
                    )
                )
                return OutputVerdict(
                    text,
                    False,
                    True,
                    "no sentence of it is supported by the passages it cites. Use only what "
                    "the passages state, and do not describe the passages themselves",
                    "",
                    tuple(decisions),
                )
            if dropped:
                text = keep_grounded(text, checks)
                kinds = sorted(
                    {"about_sources" if c.about_sources else "unsupported_terms" for c in dropped}
                )
                decisions.append(
                    GuardDecision(
                        "output_grounding",
                        "output",
                        "drop_sentences",
                        tuple(kinds),
                        len(dropped),
                        f"Left out {len(dropped)} of {len(checks)} sentences.",
                    )
                )
            else:
                decisions.append(GuardDecision("output_grounding", "output", "pass"))

        return OutputVerdict(text, False, False, "", "", tuple(decisions))


def fired(decisions: Iterable[GuardDecision]) -> list[GuardDecision]:
    return [decision for decision in decisions if decision.fired]
