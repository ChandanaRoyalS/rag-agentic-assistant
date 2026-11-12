"""LangSmith tracing, switched on by this project's settings and nothing else.

With ``tracing.provider: langsmith`` and ``LANGSMITH_API_KEY`` set, every agent
question is sent to LangSmith as one trace: a root run named ``support-agent``
with the LangGraph nodes, the model calls and the tool calls nested under it.
With ``tracing.provider: none`` tracing is switched off for the agent's runs
even if ``LANGSMITH_TRACING`` happens to be set in the environment, so nothing
is sent that these settings did not ask for.

Checked 2026-11-12 against ``langsmith`` 0.14.17 and its documentation:
``tracing_context(enabled=..., client=..., project_name=...)`` scopes tracing to
a block of code, ``trace(...)`` opens a run that LangChain and LangGraph runs
started inside it attach to, and ``Client(hide_inputs=..., hide_outputs=...)``
keeps text out of what is sent.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import langsmith as ls
from langsmith import utils as ls_utils
from langsmith.run_trees import RunTree

from rag_assistant.config import AppConfig

ROOT_RUN_NAME = "support-agent"
_CONNECT_TIMEOUT_MS = 5_000
_READ_TIMEOUT_MS = 15_000
_FLUSH_TIMEOUT_SECONDS = 20.0
SKIPPED = "not tried again after the earlier failure in this session"


class TracingError(RuntimeError):
    """LangSmith tracing is selected but cannot be set up."""


def describe_failure(error: Exception, endpoint: str) -> str:
    """One short line on why LangSmith did not take the data. Never includes the key."""
    if isinstance(error, ls_utils.LangSmithConnectionError):
        return f"could not reach {endpoint}"
    if isinstance(error, ls_utils.LangSmithAuthError):
        return "the API key was not accepted (check LANGSMITH_API_KEY and the region endpoint)"
    if isinstance(error, ls_utils.LangSmithRateLimitError):
        return "rate limited, or the monthly trace allowance is used up"
    text = " ".join(str(error).split())
    text = text.split(" API Key:")[0]  # the SDK appends a masked key to its messages
    return f"{type(error).__name__}: {text}"[:160]


ERROR_WITHOUT_TEXT = "error (text not sent)"
PAUSE_WITHOUT_TEXT = "GraphInterrupt (text not sent)"


def _error_without_text(error: Any) -> Any:
    """What is sent in place of a run's error message when text is kept back."""
    if not error:
        return error
    # LangGraph pauses a node by raising; the message would repeat the pending tool calls.
    return PAUSE_WITHOUT_TEXT if str(error).startswith("GraphInterrupt") else ERROR_WITHOUT_TEXT


class TextFreeClient(ls.Client):
    """A LangSmith client for ``tracing.send_content: false``.

    ``hide_inputs`` and ``hide_outputs`` strip what goes into and comes out of every
    run. Two more fields can carry text and are handled here: a run's error message
    (a failed tool's reply, or the tool calls a pause is waiting on) and its events.
    Every run reaches LangSmith through these two methods, whether LangChain,
    LangGraph or this project created it.
    """

    def create_run(self, name: str, inputs: dict[str, Any], run_type: Any, **kwargs: Any) -> None:
        super().create_run(name, inputs, run_type, **self._without_text(kwargs))

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        super().update_run(run_id, **self._without_text(kwargs))

    @staticmethod
    def _without_text(fields: dict[str, Any]) -> dict[str, Any]:
        if "error" in fields:
            fields["error"] = _error_without_text(fields["error"])
        if fields.get("events"):
            fields["events"] = [
                {key: event[key] for key in ("name", "time") if key in event}
                for event in fields["events"]
            ]
        return fields


class Segment:
    """The root run of one stretch of work: a question up to its answer or its pause."""

    def __init__(self, run: RunTree | None) -> None:
        self._run = run

    def finish(
        self, *, outputs: Mapping[str, Any], tags: Sequence[str], metadata: Mapping[str, Any]
    ) -> None:
        """Attach what is only known at the end (the route, the outcome) and close the run."""
        if self._run is None:
            return
        self._run.add_tags(list(tags))
        self._run.add_metadata(dict(metadata))
        self._run.end(outputs=dict(outputs))


class LangSmithTracing:
    """Sends agent runs to one LangSmith project through one client."""

    def __init__(self, client: ls.Client, *, project: str) -> None:
        self._client = client
        self.project = project
        self.available = True
        self._errors: list[str] = []

    def note_error(self, error: Exception) -> None:
        """Called by the client's background sender when LangSmith does not accept data."""
        self._errors.append(describe_failure(error, self._client.api_url))

    @contextmanager
    def segment(
        self,
        *,
        inputs: Mapping[str, Any],
        tags: Sequence[str],
        metadata: Mapping[str, Any],
    ) -> Iterator[Segment]:
        with (
            ls.tracing_context(enabled=True, client=self._client, project_name=self.project),
            ls.trace(
                ROOT_RUN_NAME,
                run_type="chain",
                inputs=dict(inputs),
                tags=list(tags),
                metadata=dict(metadata),
                client=self._client,
                project_name=self.project,
            ) as run,
        ):
            yield Segment(run)

    def flush(self) -> str:
        """Wait for everything queued to be sent. Returns ``""`` or why it was not.

        After a failure ``available`` is false and the caller stops tracing for the
        rest of the session: an unreachable LangSmith costs several seconds of
        retries, which one question may pay but every question should not.
        """
        self._errors.clear()
        problem = ""
        try:
            self._client.flush(timeout=_FLUSH_TIMEOUT_SECONDS)
        except Exception as exc:  # tracing must never take the answer down with it
            problem = describe_failure(exc, self._client.api_url)
        problem = problem or (self._errors[0] if self._errors else "")
        if problem:
            self.available = False
        return problem


@contextmanager
def tracing_off() -> Iterator[Segment]:
    """Run a block with LangSmith tracing off, whatever the environment says."""
    with ls.tracing_context(enabled=False):
        yield Segment(None)


def build_langsmith(config: AppConfig) -> LangSmithTracing | None:
    """The LangSmith connection the settings ask for, or ``None`` when they ask for none."""
    settings = config.settings.tracing
    if settings.provider != "langsmith":
        return None
    key = config.secrets.langsmith_api_key
    if key is None:
        raise TracingError("LANGSMITH_API_KEY is not set. Add it to .env (see .env.example).")
    tracing: LangSmithTracing
    client_type = ls.Client if settings.send_content else TextFreeClient
    client = client_type(
        api_key=key.get_secret_value(),
        api_url=settings.endpoint or "https://api.smith.langchain.com",
        timeout_ms=(_CONNECT_TIMEOUT_MS, _READ_TIMEOUT_MS),
        hide_inputs=not settings.send_content,
        hide_outputs=not settings.send_content,
        tracing_error_callback=lambda error: tracing.note_error(error),
    )
    tracing = LangSmithTracing(client, project=settings.project)
    return tracing
