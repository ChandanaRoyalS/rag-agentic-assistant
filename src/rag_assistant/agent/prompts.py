"""The agent's system prompt, stored as a versioned file like the answer prompt."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from rag_assistant.rag.prompts import PromptError


@dataclass(frozen=True)
class AgentPrompt:
    version: str
    system: str


def agent_prompt_path(prompts_dir: Path, version: str) -> Path:
    return prompts_dir / f"agent.{version}.yaml"


def load_agent_prompt(prompts_dir: Path, version: str) -> AgentPrompt:
    path = agent_prompt_path(prompts_dir, version)
    if not path.is_file():
        raise PromptError(f"No agent prompt {version!r}: {path} does not exist.")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise PromptError(f"{path}: not valid YAML") from exc
    if not isinstance(data, dict) or set(data) != {"system"}:
        raise PromptError(f"{path}: expected exactly one key, system")
    system = data["system"]
    if not isinstance(system, str) or not system.strip():
        raise PromptError(f"{path}: system must be non-empty text")
    return AgentPrompt(version=version, system=system.strip())
