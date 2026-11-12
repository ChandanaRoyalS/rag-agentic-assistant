"""Scores answer samples with RAGAS. Runs in its own environment, not the project's.

RAGAS 0.4.3 cannot be installed next to this project's dependencies (see
evals/ragas/requirements.in), so the project writes the samples to a file, starts
this script with the interpreter of ``.venv-ragas``, and reads the scores back.
`rag-assistant eval ragas` does all three; this file is not meant to be run by hand.

The script imports nothing from the project. Everything that needs RAGAS is
imported inside functions, so the helpers at the top (the stand-in judge's
replies, the stand-in embedding) can be tested without it.

Judges
    ``stub``    answers RAGAS's prompts from word overlap. No model, no key, no
                meaning: it exists so the whole path can be run offline.
    ``claude``  a Claude model through the ``anthropic`` SDK.

Each sample: ``id``, ``user_input``, ``response``, ``retrieved_contexts``,
``reference``, ``answered``. Faithfulness and answer relevancy are scored for
answered samples only (a refusal has no claims to check); context precision and
context recall for every sample.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # RAGAS's usage analytics: off

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
GENERATION_METRICS = ("faithfulness", "answer_relevancy")
RAGAS_NAMES = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "llm_context_precision_with_reference": "context_precision",
    "context_recall": "context_recall",
}
SCORES_FORMAT = 1
STUB_OVERLAP = 0.6  # share of a statement's words that must appear in the context
STUB_DIMENSION = 256

# --------------------------------------------------------------------------- #
# Helpers that need nothing but the standard library
# --------------------------------------------------------------------------- #

_WORD = re.compile(r"[a-z0-9$€£%]+(?:[.,-][a-z0-9%]+)*")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_MARKER = re.compile(r"\s*\[\d+\]")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "what",
        "when",
        "which",
        "who",
        "with",
        "you",
        "your",
    ]
)


def words(text: str) -> list[str]:
    return [word for word in _WORD.findall(text.lower()) if word not in _STOP]


def sentences(text: str) -> list[str]:
    cleaned = _MARKER.sub("", text)
    return [part.strip() for part in _SENTENCE_END.split(cleaned) if part.strip()]


def overlap(statement: str, context: str) -> float:
    """Share of the statement's words that the context contains."""
    wanted = set(words(statement))
    return len(wanted & set(words(context))) / len(wanted) if wanted else 0.0


def schema_title(prompt: str) -> str:
    """Name of the answer type a RAGAS prompt asks for, read from its JSON schema."""
    start = prompt.find("JSON Schema:")
    if start < 0:
        return ""
    try:
        schema, _ = json.JSONDecoder().raw_decode(prompt[start:].split("\n", 1)[1].lstrip())
    except (IndexError, json.JSONDecodeError):
        return ""
    return str(schema.get("title", "")) if isinstance(schema, dict) else ""


def prompt_input(prompt: str) -> dict[str, Any]:
    """The input object at the end of a RAGAS prompt."""
    start = prompt.rfind("\ninput: ")
    if start < 0:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(prompt[start + len("\ninput: ") :].lstrip())
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def stub_reply(prompt: str) -> str:
    """What the stand-in judge answers to a RAGAS prompt: valid JSON, decided by word overlap."""
    title, given = schema_title(prompt), prompt_input(prompt)
    if title == "StatementGeneratorOutput":
        reply: dict[str, Any] = {"statements": sentences(str(given.get("answer", "")))}
    elif title == "NLIStatementOutput":
        context = str(given.get("context", ""))
        reply = {
            "statements": [
                {
                    "statement": statement,
                    "reason": "word overlap with the context",
                    "verdict": int(overlap(statement, context) >= STUB_OVERLAP),
                }
                for statement in given.get("statements", [])
            ]
        }
    elif title == "ResponseRelevanceOutput":
        response = str(given.get("response", ""))
        first = (sentences(response) or [""])[0].rstrip(".")
        reply = {
            "question": f"What is true about this: {first}?",
            "noncommittal": int("enough information" in response.lower()),
        }
    elif title == "Verification":
        useful = overlap(str(given.get("answer", "")), str(given.get("context", "")))
        reply = {
            "reason": "word overlap with the reference",
            "verdict": int(useful >= STUB_OVERLAP),
        }
    elif title == "ContextRecallClassifications":
        context = str(given.get("context", ""))
        reply = {
            "classifications": [
                {
                    "statement": statement,
                    "reason": "word overlap with the context",
                    "attributed": int(overlap(statement, context) >= STUB_OVERLAP),
                }
                for statement in sentences(str(given.get("answer", "")))
            ]
        }
    elif title == "StringIO":  # RAGAS asking for an earlier reply to be repaired
        reply = {"text": str(given.get("output_string", ""))}
    else:
        reply = {}
    return json.dumps(reply)


def stub_embedding(text: str) -> list[float]:
    """A bag-of-words vector by hashing. Deterministic; similar texts get similar vectors."""
    vector = [0.0] * STUB_DIMENSION
    for word in words(text):
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        vector[int.from_bytes(digest[:4], "big") % STUB_DIMENSION] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector] if norm else [1.0] + [0.0] * (STUB_DIMENSION - 1)


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0
    embedding_requests: int = 0
    embedding_tokens: int = 0


class FatalJudgeError(RuntimeError):
    """The judge cannot work at all (bad key, no credit, unknown model). Not retried."""


class RetryableJudgeError(RuntimeError):
    """A rate limit, timeout or server error. RAGAS retries these."""


def read_samples(path: Path) -> list[dict[str, Any]]:
    samples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        sample = json.loads(line)
        missing = [
            key
            for key in ("id", "user_input", "response", "retrieved_contexts", "reference")
            if key not in sample
        ]
        if missing:
            raise ValueError(f"{path}, line {number}: missing {', '.join(missing)}.")
        samples.append(sample)
    return samples


def clean(value: Any) -> float | None:
    """A score as a plain number, or None when RAGAS could not compute it."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else round(number, 4)


# --------------------------------------------------------------------------- #
# The parts that need RAGAS
# --------------------------------------------------------------------------- #


def build_judge(args: argparse.Namespace, usage: Usage) -> Any:
    from langchain_core.outputs import Generation, LLMResult
    from ragas.llms import BaseRagasLLM

    @dataclass
    class StubJudge(BaseRagasLLM):
        fatal: str = ""

        def generate_text(self, prompt: Any, n: int = 1, temperature: float = 0.01,
                          stop: Any = None, callbacks: Any = None) -> Any:  # fmt: skip
            usage.calls += n
            text = stub_reply(prompt.to_string())
            return LLMResult(generations=[[Generation(text=text) for _ in range(n)]])

        async def agenerate_text(self, prompt: Any, n: int = 1, temperature: Any = 0.01,
                                 stop: Any = None, callbacks: Any = None) -> Any:  # fmt: skip
            return self.generate_text(prompt, n)

        def is_finished(self, response: Any) -> bool:
            return True

    if args.judge == "stub":
        return StubJudge()

    import anthropic

    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise FatalJudgeError("ANTHROPIC_API_KEY is not set.")
    client = anthropic.AsyncAnthropic(api_key=key, max_retries=2, timeout=120.0)
    request: dict[str, Any] = {"model": args.model, "max_tokens": args.max_tokens}
    if args.effort:
        request["output_config"] = {"effort": args.effort}

    @dataclass
    class ClaudeJudge(BaseRagasLLM):
        """Claude as the judge. No sampling parameter is sent: this model takes none."""

        fatal: str = ""
        _calls: list[Any] = field(default_factory=list, repr=False)

        async def _one(self, text: str) -> Any:
            if self.fatal:
                raise FatalJudgeError(self.fatal)
            usage.calls += 1
            try:
                reply = await client.messages.create(
                    messages=[{"role": "user", "content": text}], **request
                )
            except (
                anthropic.AuthenticationError,
                anthropic.PermissionDeniedError,
                anthropic.NotFoundError,
                anthropic.BadRequestError,
            ) as exc:
                self.fatal = f"The Claude API refused the judge's request: {type(exc).__name__}"
                detail = getattr(exc, "message", "")
                if detail and "key" not in detail.lower():
                    self.fatal += f" ({detail[:200]})"
                raise FatalJudgeError(self.fatal) from exc
            except anthropic.APIStatusError as exc:
                if exc.status_code in (402, 403):
                    self.fatal = f"The Claude API refused the judge's request ({exc.status_code})."
                    raise FatalJudgeError(self.fatal) from exc
                usage.retries += 1
                raise RetryableJudgeError(f"{type(exc).__name__} {exc.status_code}") from exc
            except anthropic.APIError as exc:  # connection errors and timeouts
                usage.retries += 1
                raise RetryableJudgeError(type(exc).__name__) from exc
            usage.input_tokens += int(getattr(reply.usage, "input_tokens", 0) or 0)
            usage.output_tokens += int(getattr(reply.usage, "output_tokens", 0) or 0)
            written = "".join(
                block.text for block in reply.content if getattr(block, "type", "") == "text"
            )
            return Generation(text=written, generation_info={"stop_reason": reply.stop_reason})

        async def agenerate_text(self, prompt: Any, n: int = 1, temperature: Any = 0.01,
                                 stop: Any = None, callbacks: Any = None) -> Any:  # fmt: skip
            text = prompt.to_string()
            generations = await asyncio.gather(*(self._one(text) for _ in range(n)))
            return LLMResult(generations=[list(generations)])

        def generate_text(self, prompt: Any, n: int = 1, temperature: float = 0.01,
                          stop: Any = None, callbacks: Any = None) -> Any:  # fmt: skip
            return asyncio.run(self.agenerate_text(prompt, n))

        def is_finished(self, response: Any) -> bool:
            return all(
                (generation.generation_info or {}).get("stop_reason") != "max_tokens"
                for generation in response.generations[0]
            )

    return ClaudeJudge()


def build_embeddings(args: argparse.Namespace, usage: Usage) -> Any:
    from ragas.embeddings import BaseRagasEmbeddings

    class StubEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return stub_embedding(text)

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [stub_embedding(text) for text in texts]

        async def aembed_query(self, text: str) -> list[float]:
            return stub_embedding(text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return [stub_embedding(text) for text in texts]

    if args.embeddings == "stub":
        return StubEmbeddings()

    import pinecone

    key = os.environ.get("PINECONE_API_KEY", "")
    if not key:
        raise FatalJudgeError("PINECONE_API_KEY is not set.")
    client = pinecone.Pinecone(api_key=key)

    class PineconeEmbeddings(BaseRagasEmbeddings):
        """The question and the questions RAGAS writes back from an answer, embedded alike."""

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            usage.embedding_requests += 1
            response = client.inference.embed(
                model=args.embedding_model,
                inputs=list(texts),
                parameters={"input_type": "query", "truncate": "END"},
            )
            usage.embedding_tokens += int(
                getattr(getattr(response, "usage", None), "total_tokens", 0) or 0
            )
            return [list(item.values) for item in response.data]

        def embed_query(self, text: str) -> list[float]:
            return self.embed_documents([text])[0]

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    return PineconeEmbeddings()


def score(samples: list[dict[str, Any]], args: argparse.Namespace, usage: Usage) -> dict[str, Any]:
    """Run RAGAS over the samples. Returns {sample id: {metric: score or None}}."""
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    embeddings = build_embeddings(args, usage)
    run_config = RunConfig(
        timeout=180,
        max_retries=4,
        max_wait=30,
        max_workers=args.workers,
        exception_types=(RetryableJudgeError,),
    )
    scores: dict[str, dict[str, float | None]] = {
        sample["id"]: dict.fromkeys(METRICS) for sample in samples
    }

    def run(group: list[dict[str, Any]], metrics: list[Any]) -> None:
        if not group:
            return
        # A judge of its own for each evaluation: RAGAS starts a new event loop every
        # time, and the connections an async client opened belong to the loop it used.
        judge = build_judge(args, usage)
        dataset = EvaluationDataset.from_list(
            [
                {
                    "user_input": sample["user_input"],
                    "response": sample["response"],
                    "retrieved_contexts": list(sample["retrieved_contexts"]),
                    "reference": sample["reference"],
                }
                for sample in group
            ]
        )
        result = evaluate(
            dataset,
            metrics=metrics,
            llm=judge,
            embeddings=embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=False,
        )
        if getattr(judge, "fatal", ""):
            raise FatalJudgeError(judge.fatal)
        for sample, row in zip(group, result.scores, strict=True):
            for ragas_name, value in row.items():
                if ragas_name in RAGAS_NAMES:
                    scores[sample["id"]][RAGAS_NAMES[ragas_name]] = clean(value)

    with_context = [sample for sample in samples if sample["retrieved_contexts"]]
    answered = [sample for sample in with_context if sample.get("answered", True)]
    refused = [sample for sample in with_context if not sample.get("answered", True)]
    run(
        answered,
        [
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
    )
    run(refused, [LLMContextPrecisionWithReference(), LLMContextRecall()])
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge", choices=("stub", "claude"), default="stub")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--effort", default="")
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--embeddings", choices=("stub", "pinecone"), default="stub")
    parser.add_argument("--embedding-model", default="llama-text-embed-v2")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore")
    try:
        import ragas
    except ImportError as exc:
        print(f"RAGAS is not installed in this environment: {exc}", file=sys.stderr)
        return 3

    usage = Usage()
    try:
        samples = read_samples(args.samples)
        scores = score(samples, args, usage)
    except FatalJudgeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    wanted = sum(
        len(METRICS) if sample.get("answered", True) else len(METRICS) - len(GENERATION_METRICS)
        for sample in samples
        if sample["retrieved_contexts"]
    )
    computed = sum(1 for row in scores.values() for value in row.values() if value is not None)
    result = {
        "format": SCORES_FORMAT,
        "ragas": ragas.__version__,
        "judge": args.judge,
        "judge_model": args.model if args.judge == "claude" else "stub-overlap-v1",
        "judge_effort": args.effort if args.judge == "claude" else "",
        "embeddings": args.embeddings,
        "embedding_model": args.embedding_model
        if args.embeddings == "pinecone"
        else "stub-hash-v1",
        "scores_wanted": wanted,
        "scores_computed": computed,
        "usage": vars(usage),
        "scores": scores,
    }
    args.output.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
