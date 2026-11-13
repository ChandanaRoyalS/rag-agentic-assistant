"""The RAGAS evaluation: the scorer's own logic, the runner around it, and the commands.

RAGAS lives in a second environment, so most of these tests put a stand-in scorer
in its place: a script with the same arguments that writes scores by simple
rules. That exercises everything on this project's side: the index for each
configuration, the samples, the call into the other environment, the result
files. The tests at the end run the real scorer with the real RAGAS, and are
skipped where ``.venv-ragas`` has not been created (``make setup-ragas``).
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.evals import ragas_eval
from rag_assistant.evals.qa_set import QAPair
from rag_assistant.evals.ragas_eval import Cell, RagasError
from rag_assistant.tracing.fingerprint import settings_fingerprint

runner = CliRunner()
REPO = Path(__file__).resolve().parents[1]
RAGAS_PYTHON = REPO / ".venv-ragas" / "bin" / "python"
REAL_PROMPTS = json.loads((REPO / "tests" / "fixtures" / "ragas_prompts.json").read_text("utf-8"))


def load_scorer() -> Any:
    """The scorer script as a module. Its top level needs only the standard library."""
    spec = importlib.util.spec_from_file_location("ragas_score", REPO / "evals/ragas/score.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["ragas_score"] = module
    spec.loader.exec_module(module)
    return module


score = load_scorer()

PAIRS: list[QAPair] = [
    QAPair(
        id="qa-001",
        question="How many days do customers in the European Union have to ask for a refund?",
        reference="Customers in the European Union can ask for a refund within 14 days of payment.",
        reference_value="14 days",
        fact_id="refund-eu#1",
        doc_id="refund-eu",
        doc_type="policy",
        product="pay",
        region="eu",
        section="Window",
    ),
    QAPair(
        id="qa-002",
        question="How many days do customers in the United States have to ask for a refund?",
        reference="Customers in the United States can ask for a refund within 30 days of payment.",
        reference_value="30 days",
        fact_id="refund-us#1",
        doc_id="refund-us",
        doc_type="policy",
        product="pay",
        region="us",
        section="Window",
    ),
    QAPair(
        id="qa-003",
        question="How quickly do standard orders ship?",
        reference="Standard orders ship within two working days.",
        reference_value="two working days",
        fact_id="shipping#1",
        doc_id="shipping",
        doc_type="reference",
        product="pay",
        region="global",
        section="Standard",
    ),
    QAPair(
        id="qa-004",
        question="Zebra quagga okapi?",  # nothing in the corpus is near this: refused
        reference="Standard orders ship within two working days.",
        reference_value="two working days",
        fact_id="shipping#2",
        doc_id="shipping",
        doc_type="reference",
        product="pay",
        region="global",
        section="Standard",
    ),
]

FAKE_SCORER = '''\
"""A stand-in for evals/ragas/score.py with the same arguments."""
import argparse, json, os, sys

parser = argparse.ArgumentParser()
for name in ("--samples", "--output", "--judge", "--model", "--effort", "--max-tokens",
             "--embeddings", "--embedding-model", "--workers"):
    parser.add_argument(name, default="")
args = parser.parse_args()
log = os.environ.get("FAKE_SCORER_LOG")
if log:
    seen = {key: bool(os.environ.get(key)) for key in
            ("ANTHROPIC_API_KEY", "PINECONE_API_KEY", "RAGAS_DO_NOT_TRACK", "VIRTUAL_ENV")}
    with open(log, "a") as stream:
        stream.write(json.dumps({"script": sys.argv[0], "argv": sys.argv[1:], "env": seen,
                                 "cwd": os.getcwd()}) + "\\n")
code = int(os.environ.get("FAKE_SCORER_EXIT", "0"))
if code:
    print("the judge could not be reached", file=sys.stderr)
    sys.exit(code)
samples = [json.loads(line) for line in open(args.samples, encoding="utf-8")]
assert all(set(s) == {"id", "user_input", "response", "retrieved_contexts", "reference",
                      "answered"} for s in samples)
scores = {}
for s in samples:
    if s["id"] == os.environ.get("FAKE_SCORER_DROP"):
        continue
    found = [s["reference"] in context for context in s["retrieved_contexts"]]
    scores[s["id"]] = {
        "faithfulness": 1.0 if s["answered"] else None,
        "answer_relevancy": 0.5 if s["answered"] else None,
        "context_precision": round(sum(found) / len(found), 4) if found else None,
        "context_recall": float(any(found)),
    }
result = {"format": 1, "ragas": "fake", "judge": args.judge, "judge_model": args.model or "stub",
          "scores_wanted": 0, "scores_computed": 0,
          "usage": {"calls": 7 * len(samples), "input_tokens": 1000 * len(samples),
                    "output_tokens": 100 * len(samples), "retries": 0},
          "scores": scores}
text = json.dumps(result)
open(args.output, "w", encoding="utf-8").write(os.environ.get("FAKE_SCORER_OUTPUT", text))
if os.environ.get("FAKE_SCORER_LATE_EXIT"):
    print("stopped half way", file=sys.stderr)
    sys.exit(int(os.environ["FAKE_SCORER_LATE_EXIT"]))
'''


def run(*args: str, input: str | None = None) -> Any:
    return runner.invoke(app, list(args), input=input)


@pytest.fixture
def desk(support_desk: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The four-document project, ingested, with four questions and a stand-in scorer."""
    assert run("ingest").exit_code == 0
    datasets = support_desk / "evals" / "datasets"
    datasets.mkdir(parents=True)
    (datasets / "ragas_qa.jsonl").write_text(
        "".join(json.dumps(pair) + "\n" for pair in PAIRS), encoding="utf-8"
    )
    shutil.copy(REPO / "evals/datasets/prompt_queries.yaml", datasets / "prompt_queries.yaml")
    (support_desk / "evals" / "ragas").mkdir()
    (support_desk / "evals" / "ragas" / "score.py").write_text(FAKE_SCORER, encoding="utf-8")
    monkeypatch.setenv("RAG_EVALUATION__RAGAS_PYTHON", sys.executable)
    monkeypatch.setenv("FAKE_SCORER_LOG", str(support_desk / "scorer.log"))
    return support_desk


def scorer_calls(project: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (project / "scorer.log").read_text().splitlines()]


def baseline(config: Any = None) -> Cell:
    config = config or load_config()
    return Cell(
        chunk_size=400, chunk_overlap=60, top_k=5, threshold=config.settings.abstain_threshold
    )


# --------------------------------------------------------------------------- #
# The scorer's own logic (no RAGAS needed)
# --------------------------------------------------------------------------- #


def test_the_stand_in_judge_reads_the_prompts_ragas_really_sends() -> None:
    """The recorded prompts are from RAGAS 0.4.3; a new release may word them differently."""
    prompts = REAL_PROMPTS["prompts"]

    assert set(prompts) == {
        "StatementGeneratorOutput",
        "NLIStatementOutput",
        "ResponseRelevanceOutput",
        "Verification",
        "ContextRecallClassifications",
    }
    for title, prompt in prompts.items():
        assert score.schema_title(prompt) == title
        assert score.prompt_input(prompt), title
    statements = json.loads(score.stub_reply(prompts["StatementGeneratorOutput"]))
    assert statements == {"statements": ["In the EU you can ask for a refund within 14 days."]}
    verdicts = json.loads(score.stub_reply(prompts["NLIStatementOutput"]))["statements"]
    assert [item["verdict"] for item in verdicts] == [1] and set(verdicts[0]) == {
        "statement",
        "reason",
        "verdict",
    }
    question = json.loads(score.stub_reply(prompts["ResponseRelevanceOutput"]))
    assert question["noncommittal"] == 0 and question["question"].endswith("?")
    assert json.loads(score.stub_reply(prompts["Verification"]))["verdict"] in (0, 1)
    recall = json.loads(score.stub_reply(prompts["ContextRecallClassifications"]))
    assert [item["attributed"] for item in recall["classifications"]] == [1]


def stub_prompt(title: str, given: dict[str, Any]) -> str:
    schema = json.dumps({"properties": {}, "title": title, "type": "object"})
    return (
        "Do the task.\nPlease return the output in a JSON format that complies with the "
        f"following schema as specified in JSON Schema:\n{schema}Do not use single quotes.\n\n"
        f"Now perform the same with the following input\ninput: {json.dumps(given, indent=4)}\n"
        "Output: "
    )


def test_the_stand_in_judge_decides_by_word_overlap() -> None:
    context = "Customers in the European Union can ask for a refund within 14 days of payment."
    verdicts = json.loads(
        score.stub_reply(
            stub_prompt(
                "NLIStatementOutput",
                {
                    "context": context,
                    "statements": [
                        "Customers in the European Union can ask for a refund within 14 days.",
                        "Refunds cost 500 dollars and need a notary.",
                    ],
                },
            )
        )
    )["statements"]

    assert [item["verdict"] for item in verdicts] == [1, 0]
    useful = stub_prompt("Verification", {"question": "q", "context": context, "answer": context})
    useless = stub_prompt(
        "Verification", {"question": "q", "context": "Shipping.", "answer": context}
    )
    assert json.loads(score.stub_reply(useful))["verdict"] == 1
    assert json.loads(score.stub_reply(useless))["verdict"] == 0
    refusal = stub_prompt(
        "ResponseRelevanceOutput", {"response": "I don't have enough information to answer."}
    )
    assert json.loads(score.stub_reply(refusal))["noncommittal"] == 1
    repair = stub_prompt("StringIO", {"output_string": "{}", "prompt_value": "x"})
    assert json.loads(score.stub_reply(repair)) == {"text": "{}"}


@pytest.mark.parametrize("prompt", ["", "no schema here", "JSON Schema:\n{broken", "input: {x"])
def test_a_prompt_the_stand_in_cannot_read_gets_an_empty_object(prompt: str) -> None:
    assert score.schema_title(prompt) == ""
    assert json.loads(score.stub_reply(prompt)) == {}


def test_citation_markers_are_not_part_of_a_statement() -> None:
    assert score.sentences("Refunds take 14 days [1]. Ask in Billing [2][3].") == [
        "Refunds take 14 days.",
        "Ask in Billing.",
    ]


def test_the_stand_in_embedding_is_repeatable_and_puts_similar_texts_together() -> None:
    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    refund = score.stub_embedding("How long is the refund window?")

    assert refund == score.stub_embedding("How long is the refund window?")
    assert len(refund) == 256 and math.isclose(cosine(refund, refund), 1.0, rel_tol=1e-9)
    near = cosine(refund, score.stub_embedding("What is the refund window?"))
    far = cosine(refund, score.stub_embedding("Standard orders ship in two days."))
    assert near > 0.5 > far
    assert math.isclose(sum(v * v for v in score.stub_embedding("")), 1.0)


def test_scores_ragas_could_not_compute_are_recorded_as_missing() -> None:
    assert score.clean(float("nan")) is None and score.clean(None) is None
    assert score.clean("x") is None
    assert score.clean(0.123456) == 0.1235 and score.clean(1) == 1.0


def test_the_scorer_refuses_a_sample_with_a_field_missing(tmp_path: Path) -> None:
    path = tmp_path / "samples.jsonl"
    path.write_text('{"id": "a", "user_input": "q", "response": "r"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 1: missing retrieved_contexts, reference"):
        score.read_samples(path)


def test_the_scorer_script_imports_nothing_from_the_project() -> None:
    source = (REPO / "evals/ragas/score.py").read_text(encoding="utf-8")

    assert "rag_assistant" not in source.replace("rag-assistant", "")
    assert 'os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")' in source
    assert "temperature=" not in source  # the judge model takes no sampling parameter


# --------------------------------------------------------------------------- #
# Configurations and their indexes
# --------------------------------------------------------------------------- #


def test_the_configured_cell_is_the_project_as_it_is(desk: Path) -> None:
    config = load_config()
    cell = baseline(config)

    assert ragas_eval.namespace_for(cell, config) == "default"
    assert ragas_eval.cell_config(config, cell) is config
    assert ragas_eval.overlap_for(400, config) == 60


def test_another_chunk_size_gets_its_own_namespace_and_overlap(desk: Path) -> None:
    config = load_config()
    cell = Cell(
        chunk_size=200, chunk_overlap=ragas_eval.overlap_for(200, config), top_k=3, threshold=0.25
    )

    changed = ragas_eval.cell_config(config, cell)

    assert cell.chunk_overlap == 30 and ragas_eval.overlap_for(100, config) == 15
    assert changed.settings.vector_store.namespace == "eval-c200-o30"
    assert (changed.settings.ingestion.chunk_size, changed.settings.ingestion.chunk_overlap) == (
        200,
        30,
    )
    assert (changed.settings.retrieval.top_k, changed.settings.abstain_threshold) == (3, 0.25)
    assert settings_fingerprint(changed) != settings_fingerprint(config)
    assert config.settings.vector_store.namespace == "default"  # the project is untouched


def test_only_top_k_changed_keeps_the_projects_namespace(desk: Path) -> None:
    config = load_config()
    changed = ragas_eval.cell_config(config, Cell(400, 60, 8, config.settings.abstain_threshold))

    assert changed.settings.vector_store.namespace == "default"
    assert changed.settings.retrieval.top_k == 8
    assert changed.settings.retrieval.abstain_threshold is None  # still the embedder's default


def test_a_sweep_cell_is_indexed_beside_the_projects_index_not_over_it(desk: Path) -> None:
    index = desk / "data" / "index" / "support-kb"
    before = (index / "default.jsonl").read_bytes()
    config = load_config()
    small = ragas_eval.cell_config(config, Cell(50, 8, 5, 0.2))

    first = ragas_eval.prepare_index(small)
    again = ragas_eval.prepare_index(small)

    assert first.namespace == "eval-c50-o8" and first.embedded == first.chunks >= 4
    assert again.embedded == 0 and again.chunks == first.chunks  # nothing embedded twice
    assert (index / "eval-c50-o8.jsonl").is_file()
    assert (index / "default.jsonl").read_bytes() == before


@pytest.mark.parametrize(
    ("env", "mode", "judge"),
    [
        ({}, "mock", "stub-overlap-v1"),
        ({"RAG_LLM__PROVIDER": "anthropic"}, "mixed", "claude-haiku-5-5"),
        ({"RAG_EMBEDDING__PROVIDER": "pinecone"}, "mixed", "stub-overlap-v1"),
        (
            {
                "RAG_LLM__PROVIDER": "anthropic",
                "RAG_EMBEDDING__PROVIDER": "pinecone",
                "RAG_VECTOR_STORE__PROVIDER": "pinecone",
                "RAG_EVALUATION__JUDGE_MODEL": "claude-sonnet-5-5",
            },
            "live",
            "claude-sonnet-5-5",
        ),
    ],
)
def test_a_run_is_live_only_when_nothing_is_a_stand_in(
    project: Path, env: dict[str, str], mode: str, judge: str
) -> None:
    config = load_config(env=env)

    assert ragas_eval.run_mode(config) == mode
    assert ragas_eval.judge_model(config) == judge


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #


def test_each_question_becomes_a_sample_with_what_needs_no_judge(desk: Path) -> None:
    samples = ragas_eval.make_samples(load_config(), PAIRS)

    assert [sample["id"] for sample in samples] == ["qa-001", "qa-002", "qa-003", "qa-004"]
    eu = samples[0]
    assert eu["answered"] and eu["status"] == "answered"
    assert eu["response"].endswith("within 14 days of payment.") and "[" not in eu["response"]
    assert eu["user_input"] == PAIRS[0]["question"] and eu["reference"] == PAIRS[0]["reference"]
    assert eu["reference_doc_rank"] == 1 and eu["retrieved_ids"][0].startswith("refund-eu:")
    assert len(eu["retrieved_contexts"]) == len(eu["retrieved_ids"]) == 3  # current documents
    assert eu["value_in_context"] and eu["value_in_answer"]
    assert eu["top_score"] > 0.2 and eu["latency_ms"] >= 0 and eu["input_tokens"] > 0
    refused = samples[3]
    assert not refused["answered"] and (refused["status"], refused["reason"]) == (
        "abstained",
        "low_score",
    )
    assert not refused["value_in_answer"] and refused["doc_type"] == "reference"


def test_a_document_that_was_not_retrieved_has_rank_zero(desk: Path) -> None:
    config = ragas_eval.cell_config(load_config(), Cell(400, 60, 1, 0.2))

    samples = ragas_eval.make_samples(config, PAIRS[:3])

    assert [len(sample["retrieved_ids"]) for sample in samples] == [1, 1, 1]
    wrong = dict(PAIRS[0], doc_id="shipping")
    (missed,) = ragas_eval.make_samples(config, [wrong])  # type: ignore[list-item]
    assert missed["reference_doc_rank"] == 0


def test_progress_is_reported_as_questions_are_answered(desk: Path) -> None:
    seen: list[tuple[int, int]] = []

    ragas_eval.make_samples(load_config(), PAIRS, progress=lambda done, of: seen.append((done, of)))

    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]


def test_best_scores_are_read_without_calling_a_model(desk: Path) -> None:
    scores = ragas_eval.top_scores(load_config(), ["refund window in the European Union", "zebra"])

    assert scores[0] is not None and scores[0] > 0.2
    assert scores[1] is None or scores[1] < 0.2


# --------------------------------------------------------------------------- #
# The call into the other environment
# --------------------------------------------------------------------------- #


def test_the_scorer_is_started_with_the_other_interpreter_and_the_stand_in_judge(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RAGAS_DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("VIRTUAL_ENV", "/somewhere/.venv")
    config = load_config()
    samples = ragas_eval.make_samples(config, PAIRS)

    scored = ragas_eval.score_samples(config, samples)

    (call,) = scorer_calls(desk)
    args = call["argv"]
    assert call["script"] == str(desk / "evals" / "ragas" / "score.py")
    assert args[args.index("--judge") + 1] == "stub"
    assert args[args.index("--embeddings") + 1] == "stub"
    assert args[args.index("--workers") + 1] == "4"
    assert "--model" not in args and "--effort" not in args
    assert Path(call["cwd"]) == desk
    assert call["env"] == {
        "ANTHROPIC_API_KEY": False,
        "PINECONE_API_KEY": False,
        "RAGAS_DO_NOT_TRACK": True,
        "VIRTUAL_ENV": False,  # the project's environment is not handed to the other one
    }
    assert set(scored["scores"]) == {"qa-001", "qa-002", "qa-003", "qa-004"}
    assert scored["scores"]["qa-004"]["faithfulness"] is None


def test_a_live_judge_gets_its_model_its_effort_and_the_key_but_not_on_the_command_line(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    monkeypatch.setenv("RAG_EVALUATION__JUDGE_WORKERS", "3")
    config = load_config()
    samples = [
        {"id": "a", "user_input": "q", "response": "r", "retrieved_contexts": ["c"],
         "reference": "c", "answered": True}
    ]  # fmt: skip

    ragas_eval.score_samples(config, samples)

    (call,) = scorer_calls(desk)
    args = call["argv"]
    assert args[args.index("--judge") + 1] == "claude"
    assert args[args.index("--model") + 1] == "claude-haiku-5-5"
    assert args[args.index("--effort") + 1] == "low"
    assert args[args.index("--max-tokens") + 1] == "4000"
    assert args[args.index("--workers") + 1] == "3"
    assert call["env"]["ANTHROPIC_API_KEY"] is True
    assert "test-claude-key" not in " ".join(args)


def test_keys_kept_in_the_env_file_reach_the_scorer(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The keys are read from .env, which the other process does not read for itself."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    (desk / ".env").write_text(
        "ANTHROPIC_API_KEY=test-claude-key\nPINECONE_API_KEY=test-pinecone-key\n", "utf-8"
    )
    sample_row = {"id": "a", "user_input": "q", "response": "r", "retrieved_contexts": ["c"],
                  "reference": "c", "answered": True}  # fmt: skip

    ragas_eval.score_samples(load_config(), [sample_row])

    (call,) = scorer_calls(desk)
    assert call["env"]["ANTHROPIC_API_KEY"] is True and call["env"]["PINECONE_API_KEY"] is True


def test_without_the_ragas_environment_the_error_says_how_to_make_it(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_EVALUATION__RAGAS_PYTHON", ".venv-ragas/bin/python")

    with pytest.raises(RagasError, match="Create it with `make setup-ragas`"):
        ragas_eval.score_samples(load_config(), [])


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"FAKE_SCORER_EXIT": "2"}, "exited with code 2.\nthe judge could not be reached"),
        ({"FAKE_SCORER_EXIT": "3"}, "code 3. Recreate the environment with `make setup-ragas`"),
        ({"FAKE_SCORER_LATE_EXIT": "1"}, "exited with code 1.\nstopped half way"),
        ({"FAKE_SCORER_OUTPUT": "{half"}, "output is not valid JSON"),
        ({"FAKE_SCORER_DROP": "qa-002"}, "returned no scores for: qa-002"),
    ],
)
def test_a_scorer_that_fails_is_an_error_with_what_it_said(
    desk: Path, monkeypatch: pytest.MonkeyPatch, env: dict[str, str], message: str
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    config = load_config()
    samples = ragas_eval.make_samples(config, PAIRS)

    with pytest.raises(RagasError) as raised:
        ragas_eval.score_samples(config, samples)

    assert message in str(raised.value)


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def sample(identifier: str, **fields: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": identifier,
        "doc_type": "faq",
        "answered": True,
        "status": "answered",
        "reason": "",
        "top_score": 0.5,
        "retrieved_contexts": ["c"],
        "reference_doc_rank": 1,
        "value_in_context": True,
        "value_in_answer": True,
        "input_tokens": 100,
        "output_tokens": 10,
        "latency_ms": 20.0,
        "scores": {
            "faithfulness": 1.0,
            "answer_relevancy": 0.8,
            "context_precision": 1.0,
            "context_recall": 1.0,
        },
    }
    base.update(fields)
    return base


def test_the_summary_averages_each_metric_over_the_scores_that_exist() -> None:
    refused_scores = {
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": 0.5,
        "context_recall": 0.0,
    }
    samples = [
        sample("a"),
        sample(
            "b", scores={**sample("x")["scores"], "faithfulness": 0.5, "answer_relevancy": None}
        ),
        sample(
            "c",
            doc_type="policy",
            answered=False,
            status="abstained",
            reason="low_score",
            reference_doc_rank=0,
            value_in_context=False,
            value_in_answer=False,
            scores=refused_scores,
            latency_ms=5.0,
        ),
        sample("d", doc_type="policy", reference_doc_rank=2, value_in_answer=False),
    ]

    summary = ragas_eval.summarize(samples)

    assert (summary["questions"], summary["answered"]) == (4, 3)
    assert summary["not_answered"] == {"abstained (low_score)": 1}
    assert summary["metrics"]["faithfulness"] == {"mean": 0.8333, "n": 3}
    assert summary["metrics"]["answer_relevancy"] == {"mean": 0.8, "n": 2}
    assert summary["metrics"]["context_precision"] == {"mean": 0.875, "n": 4}
    assert summary["metrics"]["context_recall"] == {"mean": 0.75, "n": 4}
    assert (summary["scores_wanted"], summary["scores_computed"]) == (14, 13)
    assert summary["retrieval"] == {
        "reference_doc_retrieved": 3,
        "reference_doc_first": 2,
        "mean_reciprocal_rank": 0.625,
        "value_in_context": 3,
    }
    assert summary["value_in_answer"] == 2
    assert (summary["answer_input_tokens"], summary["answer_output_tokens"]) == (400, 40)
    assert summary["mean_latency_ms"] == 16.2
    policy = summary["by_doc_type"]["policy"]
    assert (policy["questions"], policy["answered"], policy["reference_doc_retrieved"]) == (2, 1, 1)
    assert policy["faithfulness"] == 1.0 and policy["context_recall"] == 0.5
    assert json.loads(json.dumps(summary)) == summary


def test_a_metric_with_no_scores_has_no_mean() -> None:
    nothing = dict.fromkeys(ragas_eval.METRICS)
    summary = ragas_eval.summarize([sample("a", scores=nothing)])

    assert summary["metrics"]["faithfulness"] == {"mean": None, "n": 0}
    assert summary["scores_computed"] == 0 and summary["scores_wanted"] == 4


def test_the_threshold_table_counts_what_each_value_would_refuse() -> None:
    table = ragas_eval.threshold_table(
        answerable=[0.287, 0.31, 0.45, 0.6, None],
        off_topic=[0.09, 0.19],
        on_topic=[0.34, 0.56],
    )

    rows = {row["threshold"]: row for row in table}
    assert [row["threshold"] for row in table] == [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    assert rows[0.20] == {
        "threshold": 0.20,
        "answerable_refused": 1,  # the question with no score at all
        "off_topic_refused": 2,
        "on_topic_unanswerable_refused": 0,
    }
    assert rows[0.30]["answerable_refused"] == 2 and rows[0.35]["answerable_refused"] == 3
    assert rows[0.35]["on_topic_unanswerable_refused"] == 1
    assert rows[0.10]["off_topic_refused"] == 1


def test_the_unanswerable_questions_come_from_the_prompt_evaluation(desk: Path) -> None:
    unrelated, about_product = ragas_eval.unanswerable_questions(
        desk / "evals/datasets/prompt_queries.yaml"
    )

    assert (len(unrelated), len(about_product)) == (5, 9)
    assert "What is the capital of Australia?" in unrelated
    assert "What is the monthly price per seat of the Team plan in Canada?" in about_product
    assert ragas_eval.unanswerable_questions(desk / "missing.yaml") == ([], [])


def test_the_estimate_grows_with_questions_top_k_and_chunk_size(project: Path) -> None:
    config = load_config(env={"RAG_LLM__PROVIDER": "anthropic"})

    def estimate(cells: list[Cell], pairs: int) -> Any:
        return ragas_eval.estimate_cost(config, cells, PAIRS[:pairs], prompt_tokens=600)

    one = estimate([Cell(400, 60, 5, 0.3)], 2)
    assert one.answer_calls == 2 and one.judge_calls == 2 * (6 + 5)
    assert one.dollars is not None and one.dollars > 0
    assert math.isclose(
        one.dollars, (one.input_tokens * 0.10 + one.output_tokens * 0.50) / 1_000_000
    )
    assert estimate([Cell(400, 60, 5, 0.3)], 4).input_tokens > one.input_tokens
    # Three more passages of 400 tokens, read four times each (to answer, and for three
    # of the metrics), for two questions.
    more = estimate([Cell(400, 60, 8, 0.3)], 2)
    assert more.input_tokens - one.input_tokens > 3 * 400 * 4 * 2
    assert more.judge_calls == 2 * (6 + 8)
    assert estimate([Cell(100, 15, 5, 0.3)], 2).input_tokens < one.input_tokens
    both = estimate([Cell(400, 60, 5, 0.3), Cell(400, 60, 5, 0.3)], 2)
    assert both.input_tokens == 2 * one.input_tokens and both.judge_calls == 2 * one.judge_calls


LIVE_RESULTS = sorted(
    path
    for path in (REPO / "evals" / "results" / "ragas").glob("*-live*.json")
    if not path.stem.endswith("-partial")  # trial runs are git-ignored
)


@pytest.mark.parametrize("path", LIVE_RESULTS, ids=lambda path: path.stem)
def test_the_estimate_covers_what_a_recorded_live_run_used(path: Path) -> None:
    """Against the committed live results: never under, and at most a quarter over."""
    from rag_assistant.evals.qa_set import load_qa_set
    from rag_assistant.ingestion.chunking import count_tokens

    result = json.loads(path.read_text("utf-8"))
    cost = result["cost"]
    asked = {sample["id"] for sample in result["cells"][0]["samples"]}
    pairs = [pair for pair in load_qa_set(REPO / ragas_eval.QA_FILE) if pair["id"] in asked]
    cells = [Cell(**cell["cell"]) for cell in result["cells"]]
    version = result["run"]["prompt_version"]
    prompt = (REPO / "prompts" / f"answer.{version}.yaml").read_text("utf-8")
    config = load_config(root=REPO, env={"RAG_LLM__PROVIDER": "anthropic"})

    estimate = ragas_eval.estimate_cost(config, cells, pairs, count_tokens(prompt))

    used_input = cost["answer_input_tokens"] + cost["judge"]["input_tokens"]
    used_output = cost["answer_output_tokens"] + cost["judge"]["output_tokens"]
    assert len(pairs) == result["run"]["questions_run"]
    assert used_input <= estimate.input_tokens <= 1.25 * used_input
    assert used_output <= estimate.output_tokens <= 1.25 * used_output
    assert estimate.dollars is not None
    assert cost["dollars"] <= estimate.dollars <= 1.25 * cost["dollars"]
    assert abs(estimate.judge_calls - cost["judge"]["calls"]) <= 0.02 * estimate.judge_calls


def test_a_model_with_no_known_price_gets_tokens_but_no_dollars(project: Path) -> None:
    config = load_config(
        env={"RAG_LLM__PROVIDER": "anthropic", "RAG_EVALUATION__JUDGE_MODEL": "some-other-model"}
    )

    estimate = ragas_eval.estimate_cost(config, [Cell(400, 60, 5, 0.3)], PAIRS, prompt_tokens=600)

    assert estimate.dollars is None and estimate.input_tokens > 0
    assert ragas_eval.price("claude-haiku-5-5", 1_000_000, 1_000_000) == 0.60


# --------------------------------------------------------------------------- #
# A whole run and its files
# --------------------------------------------------------------------------- #


def test_one_configuration_end_to_end(desk: Path) -> None:
    said: list[str] = []

    result = ragas_eval.run_cell(load_config(), baseline(), PAIRS, say=said.append)

    assert result.index.namespace == "default" and result.index.embedded == 0
    assert result.settings_fingerprint == settings_fingerprint(load_config())
    assert (result.summary["questions"], result.summary["answered"]) == (4, 3)
    assert result.summary["metrics"]["faithfulness"] == {"mean": 1.0, "n": 3}
    assert result.summary["metrics"]["context_recall"]["n"] == 4
    assert all("scores" in item for item in result.samples)
    assert result.scorer["usage"]["calls"] == 28 and "scores" not in result.scorer
    assert len(result.thresholds) == 7 and result.thresholds[-1]["off_topic_refused"] == 5
    assert said[0] == "chunk 400, top-k 5: indexing"
    assert said[2] == "chunk 400, top-k 5: 3 of 4 answered"
    assert said[-1].startswith("chunk 400, top-k 5: scored with 28 judge calls")


def write(desk: Path, cells: list[Cell], *, kind: str, pairs: list[QAPair], total: int) -> Any:
    from datetime import UTC, datetime

    config = load_config()
    results = [
        ragas_eval.run_cell(config, cell, pairs, with_thresholds=kind == "run") for cell in cells
    ]
    return ragas_eval.write_results(
        config,
        results,
        kind=kind,
        started=datetime(2026, 11, 12, 13, 0, 0, tzinfo=UTC),
        seconds=12.3,
        pairs_run=len(pairs),
        pairs_in_file=total,
        estimate=None,
    )


def test_a_run_writes_the_numbers_and_a_report_with_what_was_measured(desk: Path) -> None:
    result, json_path, report_path = write(desk, [baseline()], kind="run", pairs=PAIRS, total=4)

    assert json_path == desk / "evals/results/ragas/2026-11-12T130000Z-mock.json"
    assert report_path.name == "2026-11-12T130000Z-mock.md"
    assert json.loads(json_path.read_text("utf-8")) == result
    run_ = result["run"]
    assert (result["format"], result["kind"], result["ragas"]) == (1, "run", "fake")
    assert run_["mode"] == "mock" and run_["date"] == "2026-11-12T13:00:00Z"
    assert run_["models"] == {
        "answer": "extractive-v1",
        "embedding": "hashing-v1",
        "judge": "stub-overlap-v1",
    }
    assert (run_["questions_run"], run_["questions_in_file"]) == (4, 4)
    assert len(run_["qa_sha256"]) == 64 and len(run_["prompt_sha256"]) == 64
    assert run_["git_commit"] and isinstance(run_["uncommitted_changes"], bool)
    (cell,) = result["cells"]
    assert cell["cell"] == {"chunk_size": 400, "chunk_overlap": 60, "top_k": 5, "threshold": 0.2}
    assert cell["namespace"] == "default" and cell["chunks_in_index"] == 4
    assert [item["id"] for item in cell["samples"]] == ["qa-001", "qa-002", "qa-003", "qa-004"]
    assert all("retrieved_contexts" not in item for item in cell["samples"])  # by ID, not text
    assert result["cost"]["judge"]["calls"] == 28
    assert result["cost"]["dollars"] is None and result["cost"]["estimate_before_run"] is None


def test_the_report_says_what_it_is_not_and_shows_the_four_metrics(desk: Path) -> None:
    result, _, report_path = write(desk, [baseline()], kind="run", pairs=PAIRS, total=4)

    report = report_path.read_text("utf-8")
    lines = report.splitlines()
    assert lines[0] == "# RAGAS evaluation: 2026-11-12T13:00:00Z (mock run)"
    assert "> **This is not a quality result.**" in report and "word overlap" in report
    assert "One run, judged by a model" not in report and "Partial run" not in report
    assert any(line.startswith("| 400 | 5 | 0.2 | 3 of 4 | 1.000 | 0.500 | ") for line in lines), (
        report
    )
    assert "| Not answered: abstained (low_score) | 1 |" in lines
    assert "| The document that states the answer was retrieved | 4 of 4 (100.0%) |" in lines
    assert (
        "## By kind of document" in lines
        and "## What other abstention thresholds would refuse" in lines
    )
    assert "None: every faithfulness score that was computed is 1." in lines
    assert "| Judge | stub-overlap-v1 |" in lines and "| RAGAS | fake |" in lines
    assert "| Namespaces | default |" in lines
    assert ragas_eval.render_report(result) == report


def test_a_partial_run_is_named_and_flagged_as_one(desk: Path) -> None:
    _, json_path, report_path = write(desk, [baseline()], kind="run", pairs=PAIRS[:2], total=4)

    assert json_path.name == "2026-11-12T130000Z-mock-partial.json"
    assert "> Partial run: 2 of the 4 questions." in report_path.read_text("utf-8")


def test_a_sweep_is_one_table_with_a_row_per_configuration(desk: Path) -> None:
    cells = [Cell(50, 8, 1, 0.2), Cell(50, 8, 3, 0.2), Cell(400, 60, 1, 0.2)]

    result, json_path, report_path = write(desk, cells, kind="sweep", pairs=PAIRS, total=4)

    assert json_path.name == "2026-11-12T130000Z-mock-sweep.json"
    report = report_path.read_text("utf-8")
    assert report.splitlines()[0].startswith("# RAGAS sweep: ")
    rows = [line for line in report.splitlines() if line.startswith(("| 50 |", "| 400 |"))]
    assert [row.split("|")[1:3] for row in rows] == [
        [" 50 ", " 1 "],
        [" 50 ", " 3 "],
        [" 400 ", " 1 "],
    ]
    assert "## By kind of document" not in report  # per-configuration detail is in the JSON
    assert "| Namespaces | default, eval-c50-o8 |" in report
    assert [cell["namespace"] for cell in result["cells"]] == [
        "eval-c50-o8",
        "eval-c50-o8",
        "default",
    ]
    assert len({cell["settings_fingerprint"] for cell in result["cells"]}) == 3
    assert all(cell["thresholds"] == [] for cell in result["cells"])


def test_a_sweep_on_part_of_the_questions_says_how_many_in_its_name(desk: Path) -> None:
    """A sampled sweep is a result to keep, unlike a trial run of a few questions."""
    cells = [Cell(400, 60, 1, 0.2), Cell(400, 60, 3, 0.2)]

    _, json_path, report_path = write(desk, cells, kind="sweep", pairs=PAIRS[:2], total=4)

    assert json_path.name == "2026-11-12T130000Z-mock-sweep-2q.json"
    assert "partial" not in json_path.name
    assert "> Partial run: 2 of the 4 questions." in report_path.read_text("utf-8")


def test_a_live_report_carries_the_cost_and_the_estimate(desk: Path) -> None:
    result, _, _ = write(desk, [baseline()], kind="run", pairs=PAIRS, total=4)
    result["run"].update({"mode": "live", "judge_effort": "low"})
    result["run"]["models"]["judge"] = "claude-haiku-5-5"
    result["cost"].update(
        {
            "dollars": 0.4321,
            "estimate_before_run": {
                "answer_calls": 4,
                "judge_calls": 44,
                "input_tokens": 60000,
                "output_tokens": 16000,
                "dollars": 0.014,
            },
        }
    )
    result["cells"][0]["samples"][0]["scores"]["faithfulness"] = 0.5

    report = ragas_eval.render_report(result)

    assert "not a quality result" not in report
    assert "> **One run, judged by a model.**" in report
    assert "| Judge | claude-haiku-5-5, effort low |" in report
    assert "about $0.43, computed from the token counts" in report
    assert (
        "| Estimated before the run | 44 judge calls, 60,000 input and 16,000 output tokens, "
        "about $0.01 |" in report
    )
    assert "1 answers scored under 1. The lowest, at most ten:" in report
    assert "- `qa-001` 0.500: How many days do customers in the European Union" in report


def test_an_answer_with_line_breaks_stays_one_list_item_in_the_report(desk: Path) -> None:
    """A Step 11 live answer contained blank lines and split the list in the report."""
    result, _, _ = write(desk, [baseline()], kind="run", pairs=PAIRS, total=4)
    sample = result["cells"][0]["samples"][0]
    sample["scores"]["faithfulness"] = 0.5
    sample["response"] = "The first line.\n\nWait, I need to correct that.\n\nThe last line."

    lines = ragas_eval.render_report(result).splitlines()

    item = next(line for line in lines if line.startswith("- `qa-001` 0.500: "))
    assert item.endswith("— The first line. Wait, I need to correct that. The last line.")
    assert "Wait, I need to correct that." not in lines


# --------------------------------------------------------------------------- #
# The commands
# --------------------------------------------------------------------------- #


def test_the_command_measures_the_settings_in_effect(desk: Path) -> None:
    result = run("eval", "ragas")

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0] == (
        "Running RAGAS in mock mode (answers: mock, judge: stub-overlap-v1, embeddings: mock, "
        "index: local) on 4 questions."
    )
    assert "chunk 400, top-k 5: 4 chunks in namespace default, already up to date" in lines
    assert any(line.startswith("Not a quality result") for line in lines)
    assert "Expected for" not in result.output  # nothing paid is called offline: no question
    row = next(line for line in lines if line.strip().startswith("400 "))
    assert row.split() == [
        "400",
        "5",
        "3",
        "of",
        "4",
        "1.000",
        "0.500",
        "0.333",
        "1.000",
        "4",
        "of",
        "4",
    ]
    report = next(line for line in lines if line.startswith("Report : "))
    assert report.endswith("-mock.md") and (desk / report.removeprefix("Report : ")).is_file()


def test_the_options_measure_another_configuration_without_changing_settings(desk: Path) -> None:
    before = (desk / "config" / "settings.yaml").read_text() if (desk / "config").exists() else ""

    result = run("eval", "ragas", "--chunk-size", "50", "--top-k", "2", "--threshold", "0.1")

    assert result.exit_code == 0, result.output
    assert "chunk 50, top-k 2: indexing" in result.output
    assert "in namespace eval-c50-o8, " in result.output
    (numbers,) = (desk / "evals/results/ragas").glob("*-mock.json")
    cell = json.loads(numbers.read_text("utf-8"))["cells"][0]["cell"]
    assert cell == {"chunk_size": 50, "chunk_overlap": 8, "top_k": 2, "threshold": 0.1}
    after = (desk / "config" / "settings.yaml").read_text() if (desk / "config").exists() else ""
    assert before == after and load_config().settings.retrieval.top_k == 5


def test_a_sample_spreads_over_the_set_and_marks_the_run_partial(desk: Path) -> None:
    result = run("eval", "ragas", "--sample", "2")

    assert result.exit_code == 0, result.output
    assert "on 2 questions." in result.output and "Partial run: 2 of 4 questions." in result.output
    (numbers,) = (desk / "evals/results/ragas").glob("*-mock-partial.json")
    ids = [item["id"] for item in json.loads(numbers.read_text("utf-8"))["cells"][0]["samples"]]
    assert ids == ["qa-001", "qa-003"]


def test_the_sweep_command_runs_every_combination(desk: Path) -> None:
    result = run("eval", "sweep", "--chunk-sizes", "50,400", "--top-ks", "1,3")

    assert result.exit_code == 0, result.output
    rows = [line.split()[:2] for line in result.output.splitlines() if line[:6].strip().isdigit()]
    assert rows == [["50", "1"], ["50", "3"], ["400", "1"], ["400", "3"]]
    assert len(scorer_calls(desk)) == 4
    (report,) = (desk / "evals/results/ragas").glob("*-mock-sweep.md")
    assert report.read_text("utf-8").count("\n| 50 |") == 2


@pytest.mark.parametrize(
    "args",
    [
        ["eval", "sweep", "--chunk-sizes", "small"],
        ["eval", "sweep", "--top-ks", "0"],
        ["eval", "sweep", "--chunk-sizes", ""],
        ["eval", "ragas", "--top-k", "0"],
        ["eval", "ragas", "--threshold", "2"],
    ],
)
def test_values_that_make_no_sense_are_refused(desk: Path, args: list[str]) -> None:
    result = run(*args)

    assert result.exit_code == 2
    assert not (desk / "scorer.log").exists()


def test_the_command_says_when_the_ragas_environment_is_missing(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_EVALUATION__RAGAS_PYTHON", ".venv-ragas/bin/python")

    result = run("eval", "ragas")

    assert result.exit_code == 1
    assert "Create it with `make setup-ragas`" in result.output and "Traceback" not in result.output


def test_the_command_says_when_the_question_file_is_missing(desk: Path) -> None:
    (desk / "evals/datasets/ragas_qa.jsonl").unlink()

    result = run("eval", "ragas")

    assert result.exit_code == 1 and "Run `eval qa --write`" in result.output


def test_a_live_run_is_refused_without_the_keys(
    desk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")

    result = run("eval", "ragas", "--yes")

    assert result.exit_code == 1
    assert result.output.startswith("Not ready: add ANTHROPIC_API_KEY to .env")
    assert "Running RAGAS" not in result.output and not (desk / "scorer.log").exists()


@pytest.fixture
def claude(desk: Path, monkeypatch: pytest.MonkeyPatch, claude_simulator: Any) -> Any:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("RAG_LLM__MAX_RETRIES", "0")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-claude-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", claude_simulator.url)
    return claude_simulator


def test_a_run_that_costs_money_states_the_estimate_and_asks_first(claude: Any, desk: Path) -> None:
    declined = run("eval", "ragas", input="n\n")

    assert declined.exit_code == 1
    assert (
        "Expected for 1 configuration: 4 answers and about 44 judge calls, roughly "
        in declined.output
    )
    assert "at the prices read on 2026-11-11. This is an estimate" in declined.output
    assert "Start the run? [y/N]" in declined.output
    assert claude.calls("/v1/messages") == [] and not (desk / "scorer.log").exists()
    assert not (desk / "evals" / "results").exists()


def test_with_yes_a_run_with_claude_answers_in_parallel_and_hands_the_judge_its_settings(
    claude: Any, desk: Path
) -> None:
    result = run("eval", "ragas", "--yes")

    assert result.exit_code == 0, result.output
    assert (
        "Running RAGAS in mixed mode (answers: anthropic, judge: claude-haiku-5-5," in result.output
    )
    assert "Start the run?" not in result.output
    assert len(claude.calls("/v1/messages")) == 3  # the fourth question never reaches the model
    (call,) = scorer_calls(desk)
    assert call["argv"][call["argv"].index("--judge") + 1] == "claude"
    assert call["env"]["ANTHROPIC_API_KEY"] is True
    used = next(line for line in result.output.splitlines() if line.startswith("Used "))
    assert "about $" in used and used.endswith("0 judge calls had to be retried.")
    (numbers,) = (desk / "evals/results/ragas").glob("*-mixed.json")
    data = json.loads(numbers.read_text("utf-8"))
    assert data["run"]["mode"] == "mixed" and data["run"]["models"]["judge"] == "claude-haiku-5-5"
    estimate = data["cost"]["estimate_before_run"]
    assert estimate["judge_calls"] == 44 and estimate["dollars"] > 0
    assert data["cost"]["judge"]["input_tokens"] == 4000 and data["cost"]["dollars"] > 0
    assert [s["id"] for s in data["cells"][0]["samples"]] == [
        "qa-001",
        "qa-002",
        "qa-003",
        "qa-004",
    ]
    assert "test-claude-key" not in numbers.read_text("utf-8")


def test_results_that_are_not_a_full_live_measurement_are_git_ignored() -> None:
    ignored = (REPO / ".gitignore").read_text("utf-8").splitlines()

    assert ".venv-ragas/" in ignored
    for pattern in ("*-mock*", "*-mixed*", "*-partial*"):
        assert f"evals/results/ragas/{pattern}" in ignored


def test_the_ragas_environment_is_pinned() -> None:
    wanted = (REPO / "evals/ragas/requirements.in").read_text("utf-8")
    pinned = (REPO / "evals/ragas/requirements.txt").read_text("utf-8")

    assert "ragas==0.4.3" in wanted and "langchain-community==0.4.1" in wanted
    assert "\nragas==0.4.3\n" in pinned and "\nlangchain-community==0.4.1\n" in pinned
    assert "\nanthropic==" in pinned and "\npinecone==" in pinned
    assert all(
        "==" in line for line in pinned.splitlines() if line and not line.startswith((" ", "#"))
    )
    makefile = (REPO / "Makefile").read_text("utf-8")
    assert "setup-ragas:" in makefile and "evals/ragas/requirements.txt" in makefile


# --------------------------------------------------------------------------- #
# The real scorer, with the real RAGAS (needs `make setup-ragas`)
# --------------------------------------------------------------------------- #

needs_ragas = pytest.mark.skipif(
    not RAGAS_PYTHON.is_file(), reason="the RAGAS environment has not been created"
)
REAL_SAMPLES = [
    {
        "id": "good",
        "user_input": "How long is the refund window in the EU?",
        "response": "In the EU you can ask for a refund within 14 days.",
        "retrieved_contexts": [
            "Customers in the EU can request a refund within 14 days of payment.",
            "Standard orders ship within two working days.",
        ],
        "reference": "Customers in the EU can request a refund within 14 days of payment.",
        "answered": True,
    },
    {
        "id": "refused",
        "user_input": "For how long is a bounced email address suppressed?",
        "response": "I don't have enough information in the knowledge base to answer that.",
        "retrieved_contexts": ["Bounced addresses are suppressed for 7 days.", "About invoices."],
        "reference": "Bounced addresses are suppressed for 7 days.",
        "answered": False,
    },
    {
        "id": "invented",
        "user_input": "Which role is needed to create tax profiles?",
        "response": "You need the Owner role, and it costs 500 dollars.",
        "retrieved_contexts": ["Invoices are due within 14 days.", "Dashboards can be shared."],
        "reference": "You need the Billing admin role or higher.",
        "answered": True,
    },
]
STUB_SCORES = {
    "good": {
        "faithfulness": 1.0,
        "answer_relevancy": 0.1667,
        "context_precision": 1.0,
        "context_recall": 1.0,
    },
    "refused": {
        "faithfulness": None,
        "answer_relevancy": None,
        "context_precision": 1.0,
        "context_recall": 1.0,
    },
    "invented": {
        "faithfulness": 0.0,
        "answer_relevancy": 0.1491,
        "context_precision": 0.0,
        "context_recall": 0.0,
    },
}


def real_scorer(tmp_path: Path, *args: str, env: dict[str, str] | None = None) -> Any:
    samples = tmp_path / "samples.jsonl"
    samples.write_text("".join(json.dumps(item) + "\n" for item in REAL_SAMPLES), "utf-8")
    import os

    done = subprocess.run(
        [str(RAGAS_PYTHON), str(REPO / "evals/ragas/score.py"), "--samples", str(samples),
         "--output", str(tmp_path / "scores.json"), "--workers", "2", *args],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, **(env or {})},
        check=False,
    )  # fmt: skip
    output = tmp_path / "scores.json"
    return done, json.loads(output.read_text("utf-8")) if output.is_file() else None


@needs_ragas
def test_the_real_ragas_scores_the_samples_with_the_stand_in_judge(tmp_path: Path) -> None:
    done, scored = real_scorer(tmp_path)

    assert done.returncode == 0, done.stderr
    assert scored["ragas"] == "0.4.3" and scored["judge_model"] == "stub-overlap-v1"
    assert scored["scores"] == STUB_SCORES
    assert (scored["scores_wanted"], scored["scores_computed"]) == (10, 10)
    # 2 + 3 + 2 + 1 calls for each answered sample; 2 + 1 for the refused one.
    assert scored["usage"]["calls"] == 19 and scored["usage"]["input_tokens"] == 0


@needs_ragas
def test_the_real_ragas_asks_claude_through_the_sdk(tmp_path: Path, claude_simulator: Any) -> None:
    """Claude's stand-in answers each prompt as the stand-in judge would: same scores."""
    claude_simulator.responder = lambda body: score.stub_reply(body["messages"][0]["content"])

    done, scored = real_scorer(
        tmp_path,
        "--judge", "claude", "--model", "claude-haiku-5-5", "--effort", "low",
        "--max-tokens", "4000",
        env={"ANTHROPIC_API_KEY": "test-claude-key", "ANTHROPIC_BASE_URL": claude_simulator.url},
    )  # fmt: skip

    assert done.returncode == 0, done.stderr
    assert scored["scores"] == STUB_SCORES and scored["judge_model"] == "claude-haiku-5-5"
    requests = claude_simulator.calls("/v1/messages")
    assert len(requests) == scored["usage"]["calls"] == 19
    assert all(
        sorted(request) == ["max_tokens", "messages", "model", "output_config"]
        for request in requests
    )  # no temperature: this model refuses one
    assert requests[0]["output_config"] == {"effort": "low"} and requests[0]["max_tokens"] == 4000
    assert scored["usage"]["input_tokens"] > 0 and scored["usage"]["output_tokens"] > 0
    assert "test-claude-key" not in json.dumps(scored)


@needs_ragas
def test_a_key_claude_refuses_stops_the_scorer_instead_of_scoring_nothing(
    tmp_path: Path, claude_simulator: Any
) -> None:
    claude_simulator.failures += [(401, {}, "authentication_error")] * 50

    done, scored = real_scorer(
        tmp_path,
        "--judge", "claude",
        env={"ANTHROPIC_API_KEY": "test-claude-key", "ANTHROPIC_BASE_URL": claude_simulator.url},
    )  # fmt: skip

    assert done.returncode == 2 and scored is None
    assert "The Claude API refused the judge's request: AuthenticationError" in done.stderr
    assert "test-claude-key" not in done.stderr
    assert len(claude_simulator.calls("/v1/messages")) < 19  # it stopped asking


@needs_ragas
def test_without_a_key_the_real_scorer_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    done, scored = real_scorer(tmp_path, "--judge", "claude")

    assert done.returncode == 2 and scored is None
    assert "ANTHROPIC_API_KEY is not set." in done.stderr


@needs_ragas
def test_the_real_ragas_embeds_through_pinecone_for_answer_relevancy(
    tmp_path: Path, pinecone_simulator: Any
) -> None:
    done, scored = real_scorer(
        tmp_path,
        "--embeddings", "pinecone", "--embedding-model", "llama-text-embed-v2",
        env={"PINECONE_API_KEY": "test-pinecone-key",
             "PINECONE_CONTROLLER_HOST": pinecone_simulator.url},
    )  # fmt: skip

    assert done.returncode == 0, done.stderr
    assert scored["embedding_model"] == "llama-text-embed-v2"
    assert scored["usage"]["embedding_requests"] >= 2 and scored["usage"]["embedding_tokens"] > 0
    relevancy = {name: row["answer_relevancy"] for name, row in scored["scores"].items()}
    assert relevancy["refused"] is None
    assert relevancy["good"] is not None and relevancy["invented"] is not None
    embeds = [body for body in pinecone_simulator.calls("/embed") if body]
    assert embeds and all(body["parameters"]["input_type"] == "query" for body in embeds)
    assert all(body["model"] == "llama-text-embed-v2" for body in embeds)
    assert "test-pinecone-key" not in json.dumps(scored)
