"""Promptfoo provider: each query goes through this project's own answer pipeline.

The work is in rag_assistant.evals.provider, where it is type-checked and tested.
Promptfoo runs this file with the Python named by PROMPTFOO_PYTHON, which
`rag-assistant eval prompts` sets to the project's own interpreter.
"""

from rag_assistant.evals.provider import call_api

__all__ = ["call_api"]
