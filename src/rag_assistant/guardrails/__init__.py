"""Input and output guardrails (Step 12): rule-based, offline, each one switchable.

See ``docs/guardrails.md`` for what each check looks for, what it does when it
fires, and what was measured about it.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag_assistant.config import AppConfig
from rag_assistant.guardrails.engine import (
    HARMFUL_MESSAGE,
    INSTRUCTIONS_MESSAGE,
    OUTPUT_BLOCKED_MESSAGE,
    SUPPORT_MESSAGE,
    GuardDecision,
    Guardrails,
    InputVerdict,
    OutputVerdict,
    Screened,
    fired,
)
from rag_assistant.guardrails.grounding import Passage

__all__ = [
    "HARMFUL_MESSAGE",
    "INSTRUCTIONS_MESSAGE",
    "OUTPUT_BLOCKED_MESSAGE",
    "SUPPORT_MESSAGE",
    "GuardDecision",
    "Guardrails",
    "InputVerdict",
    "OutputVerdict",
    "Passage",
    "Screened",
    "build_guardrails",
    "fired",
]


def build_guardrails(config: AppConfig, *, system_prompts: Sequence[str] = ()) -> Guardrails:
    """The guardrails the settings describe. ``system_prompts`` must not be repeated in replies."""
    settings = config.settings
    return Guardrails(
        settings.guardrails,
        system_prompts=tuple(system_prompts),
        allowed_contacts=(settings.agent.escalation_contact,),
    )
