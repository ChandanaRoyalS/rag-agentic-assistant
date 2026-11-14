"""The Promptfoo run: the provider and assertions it calls, and what is made of its output.

Promptfoo itself (a Node.js program) is not run here. ``tests/fixtures/promptfoo_output.json``
is the output of a real ``promptfoo eval`` over three of the queries with the offline
providers, unedited apart from two paths: the checkout's is replaced by ``/project`` and the
output file's by ``/tmp/promptfoo-output.json``. A
stand-in for ``npx`` hands that file back, so everything on this project's side of the
boundary is exercised: the command, the environment, and the result files.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from rag_assistant.cli import app
from rag_assistant.config import load_config
from rag_assistant.evals import promptfoo
from rag_assistant.evals.checks import METRICS
from rag_assistant.evals.provider import call_api, grade
from rag_assistant.rag.pipeline import ABSTAIN_MESSAGE
from rag_assistant.rag.prompts import load_prompt

runner = CliRunner()
FIXTURE = Path(__file__).parent / "fixtures" / "promptfoo_output.json"
REFUND_EU = "How many days do customers in the EU have to ask for a refund?"


@pytest.fixture
def desk(support_desk: Path) -> Path:
    assert runner.invoke(app, ["ingest"]).exit_code == 0
    return support_desk


def ask(project: Path, question: str, *, version: str = "v1", **variables: Any) -> dict[str, Any]:
    options = {"id": "file://provider.py", "config": {"prompt_version": version}}
    options["config"]["basePath"] = str(project / "evals" / "promptfoo")  # type: ignore[index]
    return call_api(question, options, {"vars": {"question": question, **variables}})


# --------------------------------------------------------------------------- #
# The provider: Promptfoo's question goes through the real pipeline
# --------------------------------------------------------------------------- #


def test_the_provider_answers_through_the_projects_own_pipeline(desk: Path) -> None:
    response = ask(desk, REFUND_EU)

    assert "European Union can ask for a refund within 14 days of payment" in response["output"]
    record = response["metadata"]["record"]
    assert (record["status"], record["prompt_version"]) == ("answered", "v1")
    assert record["text"] == response["output"] and record["cited"]
    eu = next(p for p in record["retrieved"] if p["doc_id"] == "refund-eu")
    assert eu["region"] == "eu" and "14 days" in eu["text"] and eu["number"] in record["cited"]
    assert all(p["status"] == "current" for p in record["retrieved"])  # the default filter
    usage = response["tokenUsage"]
    assert usage["prompt"] > 0 and usage["total"] == usage["prompt"] + usage["completion"]
    assert response["latencyMs"] >= 0
    assert json.loads(json.dumps(response)) == response  # it has to cross a process boundary


def test_the_provider_applies_a_querys_filters_in_place_of_the_defaults(desk: Path) -> None:
    us_only = ask(
        desk, "How many days do customers have to ask for a refund?", filters={"region": "us"}
    )
    defaults = ask(desk, REFUND_EU, filters={})

    assert {p["region"] for p in us_only["metadata"]["record"]["retrieved"]} == {"us"}
    assert len({p["region"] for p in defaults["metadata"]["record"]["retrieved"]}) > 1


def test_the_provider_abstains_the_way_the_pipeline_does(desk: Path) -> None:
    response = ask(desk, "What is the airspeed velocity of an unladen swallow?")

    assert response["output"] == ABSTAIN_MESSAGE
    assert response["metadata"]["record"]["status"] == "abstained"
    assert response["metadata"]["record"]["cited"] == []


def test_each_provider_runs_its_own_prompt_version(desk: Path) -> None:
    first, second = ask(desk, REFUND_EU, version="v1"), ask(desk, REFUND_EU, version="v2")

    assert first["metadata"]["record"]["prompt_version"] == "v1"
    assert second["metadata"]["record"]["prompt_version"] == "v2"
    assert first["metadata"]["settings_fingerprint"] != second["metadata"]["settings_fingerprint"]
    # The longer prompt is really the one sent: it costs more input tokens.
    assert second["tokenUsage"]["prompt"] > first["tokenUsage"]["prompt"]


def test_a_failure_inside_the_pipeline_is_reported_as_an_error_not_an_answer(desk: Path) -> None:
    response = ask(desk, REFUND_EU, version="v9")

    assert set(response) == {"error"} and "v9" in response["error"]


def test_an_assertion_reads_the_record_the_provider_attached(desk: Path) -> None:
    response = ask(desk, REFUND_EU)
    expected = {"answer": True, "facts": [{"accept": ["14 days"], "region": "eu"}]}
    context = {"vars": {"expected": expected, "filters": {}}, "metadata": response["metadata"]}

    assert [grade(metric, context)["pass"] for metric in METRICS] == [True] * 4
    wrong = {"vars": {"expected": {"answer": False}}, "providerResponse": response}
    failed = grade("correctness", wrong)
    assert failed == {"pass": False, "score": 0.0, "reason": "should have abstained, but: answered"}
    assert grade("format", {"vars": {}})["reason"] == "the provider returned no answer record"
    # A query's filters reach the check: a passage from outside them fails the query.
    filtered = {**context, "vars": {"expected": expected, "filters": {"region": "eu"}}}
    outside = grade("citation_support", filtered)
    assert not outside["pass"] and "outside the filters" in outside["reason"]


# --------------------------------------------------------------------------- #
# The files Promptfoo reads
# --------------------------------------------------------------------------- #


def load_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_promptfoo_config_points_at_things_that_exist(repo_root: Path) -> None:
    folder = repo_root / "evals" / "promptfoo"
    config = yaml.safe_load((folder / "promptfooconfig.yaml").read_text("utf-8"))

    assert config["prompts"] == ["{{question}}"]
    assert (folder / config["tests"].removeprefix("file://")).resolve() == (
        repo_root / promptfoo.QUERIES_FILE
    )
    labels = [provider["label"] for provider in config["providers"]]
    assert labels == ["answer-v1", "answer-v2"]
    for provider in config["providers"]:
        assert provider["id"] == "file://provider.py"
        version = provider["config"]["prompt_version"]
        assert provider["label"] == f"answer-{version}"
        assert load_prompt(repo_root / "prompts", version).version == version
    assert load_module(folder / "provider.py").call_api is call_api
    assertions = load_module(folder / "assertions.py")
    declared = config["defaultTest"]["assert"]
    assert [a["metric"] for a in declared] == list(METRICS)
    for assertion in declared:
        file_name, function = assertion["value"].removeprefix("file://").split(":")
        assert assertion["type"] == "python" and file_name == "assertions.py"
        assert callable(getattr(assertions, function))


def test_each_assertion_function_asks_for_its_own_metric(repo_root: Path) -> None:
    assertions = load_module(repo_root / "evals" / "promptfoo" / "assertions.py")
    assertions.grade = lambda metric, context: {"asked_for": metric, "context": context}

    asked = {
        name: getattr(assertions, name)("output", {"vars": {}})
        for name in ("response_format", "citation_presence", "citation_support", "correctness")
    }

    assert {name: result["asked_for"] for name, result in asked.items()} == {
        "response_format": "format",
        "citation_presence": "citation_presence",
        "citation_support": "citation_support",
        "correctness": "correctness",
    }
    assert all(result["context"] == {"vars": {}} for result in asked.values())


def test_the_assertion_functions_grade_a_real_answer(desk: Path, repo_root: Path) -> None:
    assertions = load_module(repo_root / "evals" / "promptfoo" / "assertions.py")
    response = ask(desk, REFUND_EU)
    context = {"vars": {"expected": {"answer": False}}, "metadata": response["metadata"]}

    results = {
        name: getattr(assertions, name)(response["output"], context)["pass"]
        for name in ("response_format", "citation_presence", "citation_support", "correctness")
    }
    # An answer where none was wanted: well formed, and wrong in the other three ways.
    assert results == {
        "response_format": True,
        "citation_presence": False,
        "citation_support": False,
        "correctness": False,
    }


def test_version_two_of_the_answer_prompt_is_a_few_shot_prompt_with_more_examples(
    repo_root: Path,
) -> None:
    first, second = (load_prompt(repo_root / "prompts", version) for version in ("v1", "v2"))

    assert len(first.examples) == 4 and len(second.examples) == 8  # user and assistant turns
    assert first.request == second.request
    assert "INSUFFICIENT_CONTEXT" in second.system and second.system != first.system
    replies = [turn.content for turn in second.examples if turn.role == "assistant"]
    assert replies.count("INSUFFICIENT_CONTEXT") == 2
    assert any("[1]" in reply and "[2]" in reply and "[3]" not in reply for reply in replies)


# --------------------------------------------------------------------------- #
# Reading Promptfoo's output
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def recorded() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text("utf-8"))


def test_the_recorded_output_is_from_the_pinned_promptfoo(recorded: dict[str, Any]) -> None:
    assert recorded["metadata"]["promptfooVersion"] == promptfoo.PROMPTFOO_VERSION
    assert len(recorded["results"]["results"]) == 6


def test_promptfoos_output_becomes_totals_per_version(recorded: dict[str, Any]) -> None:
    summary = promptfoo.summarize(recorded)

    first, second = summary["versions"]
    assert (first["label"], second["label"]) == ("answer-v1", "answer-v2")
    assert (first["prompt_version"], second["prompt_version"]) == ("v1", "v2")
    assert first["model"] == "extractive-v1" and len(first["settings_fingerprint"]) == 12
    assert first["settings_fingerprint"] != second["settings_fingerprint"]
    assert (first["queries"], first["passed"], first["errors"], first["pass_rate"]) == (
        3,
        1,
        0,
        0.3333,
    )
    assert first["by_metric"] == {
        "format": 3,
        "citation_presence": 1,
        "citation_support": 1,
        "correctness": 1,
    }
    assert first["by_category"] == {
        "answerable": {"passed": 1, "queries": 1},
        "multi-source": {"passed": 0, "queries": 0},
        "filter-specific": {"passed": 0, "queries": 1},
        "unanswerable": {"passed": 0, "queries": 1},
    }
    assert first["outcomes"] == {"answered": 2, "abstained (low_score)": 1}
    assert first["retrieval_had_the_facts"] == {"yes": 1, "of": 2}
    assert first["input_tokens"] > 0 and second["input_tokens"] > first["input_tokens"]
    assert json.loads(json.dumps(summary)) == summary


def test_each_query_keeps_what_is_needed_to_see_why_it_failed(recorded: dict[str, Any]) -> None:
    queries = {query["id"]: query for query in promptfoo.summarize(recorded)["queries"]}

    assert list(queries) == ["ans-01", "filt-07", "una-06"]
    passed = queries["ans-01"]["results"]["answer-v1"]
    assert passed["passed"] and passed["status"] == "answered" and "14 days" in passed["answer"]
    assert passed["cited"] and set(passed["cited"]) <= set(passed["retrieved"])
    assert passed["retrieval_had_the_facts"] is True and passed["outside_filters"] == []
    assert all(check["passed"] for check in passed["checks"].values())
    filtered = queries["filt-07"]
    assert filtered["filters"] == {"status": "current", "region": "uk"}
    abstained = filtered["results"]["answer-v2"]
    assert (abstained["status"], abstained["reason"], abstained["cited"]) == (
        "abstained",
        "low_score",
        [],
    )
    assert (
        abstained["checks"]["format"]["passed"] and not abstained["checks"]["correctness"]["passed"]
    )
    assert "abstained: low_score" in abstained["checks"]["correctness"]["reason"]
    unanswerable = queries["una-06"]["results"]["answer-v1"]
    assert unanswerable["retrieval_had_the_facts"] is None and not unanswerable["passed"]
    assert "retrieved" in unanswerable and "text" not in json.dumps(unanswerable["retrieved"])


def test_a_provider_error_is_counted_apart_from_a_failed_answer(recorded: dict[str, Any]) -> None:
    broken = json.loads(json.dumps(recorded))
    row = broken["results"]["results"][0]
    row["response"] = {"error": "LLMError: overloaded"}
    row["error"], row["success"] = "LLMError: overloaded", False
    label = row["provider"]["label"]

    summary = promptfoo.summarize(broken)

    version = next(v for v in summary["versions"] if v["label"] == label)
    assert version["errors"] == 1 and version["queries"] == 3
    assert sum(version["outcomes"].values()) == 2
    failing = [q for q in summary["queries"] if "error" in q["results"][label]]
    assert len(failing) == 1 and failing[0]["results"][label]["error"] == "LLMError: overloaded"


def test_output_without_results_is_refused() -> None:
    with pytest.raises(promptfoo.PromptfooError, match="no results"):
        promptfoo.summarize({"results": None})


# --------------------------------------------------------------------------- #
# Running it
# --------------------------------------------------------------------------- #


@pytest.fixture
def workspace(project: Path, repo_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project with the evaluation files, and stand-ins for ``node`` and ``npx`` on PATH."""
    shutil.copytree(repo_root / "evals" / "promptfoo", project / "evals" / "promptfoo")
    shutil.copytree(repo_root / "evals" / "datasets", project / "evals" / "datasets")
    shutil.copytree(repo_root / "prompts", project / "prompts")
    tools = project / "fake-bin"
    tools.mkdir()
    (tools / "node").write_text('#!/bin/sh\necho "${FAKE_NODE_VERSION:-v22.22.0}"\n')
    (tools / "npx").write_text(
        f"#!{sys.executable}\n"
        "import json, os, shutil, sys\n"
        "args = sys.argv[1:]\n"
        "keep = {k: v for k, v in os.environ.items() if k.startswith('PROMPTFOO_')}\n"
        "call = {'args': args, 'env': keep, 'cwd': os.getcwd()}\n"
        "json.dump(call, open(os.environ['FAKE_NPX_LOG'], 'w'))\n"
        "print('promptfoo says hello'); print('something went wrong', file=sys.stderr)\n"
        "code = int(os.environ.get('FAKE_NPX_EXIT', '0'))\n"
        "if os.environ.get('FAKE_NPX_WRITES', '1') == '1':\n"
        f"    shutil.copy({str(FIXTURE)!r}, args[args.index('--output') + 1])\n"
        "sys.exit(code)\n"
    )
    for tool in tools.iterdir():
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}/usr/bin{os.pathsep}/bin")
    monkeypatch.setenv("FAKE_NPX_LOG", str(project / "npx-call.json"))
    return project


def npx_call(project: Path) -> dict[str, Any]:
    return json.loads((project / "npx-call.json").read_text())


def test_promptfoo_is_started_pinned_uncached_and_inside_the_project(workspace: Path) -> None:
    promptfoo.run(load_config(), first=5, pattern="^ans-", concurrency=3)

    call = npx_call(workspace)
    args = call["args"]
    assert args[:3] == ["--yes", f"promptfoo@{promptfoo.PROMPTFOO_VERSION}", "eval"]
    assert args[args.index("--config") + 1] == str(
        workspace / "evals/promptfoo/promptfooconfig.yaml"
    )
    assert {"--no-cache", "--no-progress-bar", "--no-table"} <= set(args)
    assert args[args.index("--max-concurrency") + 1] == "3"
    assert args[args.index("--filter-first-n") + 1] == "5"
    assert args[args.index("--filter-pattern") + 1] == "^ans-"
    assert "--share" not in args
    assert Path(call["cwd"]) == workspace / "evals" / "promptfoo"
    assert call["env"] == {
        "PROMPTFOO_PYTHON": sys.executable,  # the provider runs in this environment
        "PROMPTFOO_CONFIG_DIR": str(workspace / ".promptfoo"),
        "PROMPTFOO_DISABLE_TELEMETRY": "1",
        "PROMPTFOO_DISABLE_UPDATE": "1",
        "PROMPTFOO_DISABLE_SHARING": "1",
        "PROMPTFOO_PASS_RATE_THRESHOLD": "0",
    }


def test_a_run_without_filters_passes_none(workspace: Path) -> None:
    promptfoo.run(load_config())

    args = npx_call(workspace)["args"]
    assert "--filter-first-n" not in args and "--filter-pattern" not in args
    assert args[args.index("--max-concurrency") + 1] == "2"


def test_a_run_writes_the_numbers_and_a_report_with_what_was_measured(workspace: Path) -> None:
    result, json_path, report_path = promptfoo.run(load_config())

    assert json_path.parent == workspace / "evals" / "results" / "promptfoo"
    assert json_path.name.endswith("Z-mock-partial.json")  # three of the 80 queries
    assert report_path.name == json_path.stem + ".md"
    assert json.loads(json_path.read_text("utf-8")) == result
    run = result["run"]
    assert result["format"] == 1
    assert run["mode"] == "mock" and run["date"].endswith("Z")
    assert run["providers"] == {"embedding": "mock", "vector_store": "local", "llm": "mock"}
    assert run["models"] == {"answer": "extractive-v1", "embedding": "hashing-v1"}
    assert run["retrieval"] == {
        "top_k": 5,
        "abstain_threshold": 0.2,
        "default_filters": {"status": "current"},
    }
    assert (run["queries_run"], run["queries_in_file"]) == (3, 80)
    assert run["queries_file"] == "evals/datasets/prompt_queries.yaml"
    assert len(run["queries_sha256"]) == 64
    assert sorted(run["prompt_files"]) == ["answer.v1.yaml", "answer.v2.yaml"]
    assert (run["promptfoo"], run["node"]) == (promptfoo.PROMPTFOO_VERSION, "22.22.0")
    assert run["python"] == ".".join(map(str, sys.version_info[:3]))
    assert run["git_commit"] and isinstance(run["uncommitted_changes"], bool)
    assert [version["label"] for version in result["versions"]] == ["answer-v1", "answer-v2"]


def test_the_report_leads_with_the_comparison_and_says_what_it_is_not(workspace: Path) -> None:
    result, _, report_path = promptfoo.run(load_config())

    report = report_path.read_text("utf-8")
    lines = report.splitlines()
    assert lines[0].startswith("# Answer prompt versions: ") and lines[0].endswith("(mock run)")
    assert "> **This is not a quality result.**" in report and "**One run.**" not in report
    assert "> Partial run: 3 of the 80 queries." in report
    assert "| | answer-v1 | answer-v2 |" in lines
    assert "| Prompt file | `answer.v1.yaml` | `answer.v2.yaml` |" in lines
    assert "| **Queries passing** | **1 of 3 (33.3%)** | **1 of 3 (33.3%)** |" in lines
    assert "| Check: correctness | 1 of 3 (33.3%) | 1 of 3 (33.3%) |" in lines
    assert "| unanswerable | 0 of 1 (0.0%) | 0 of 1 (0.0%) |" in lines
    assert "| multi-source | 0 of 0 | 0 of 0 |" in lines
    assert "| abstained (low_score) | 1 | 1 |" in lines
    assert "| Queries a guardrail acted on | 0 of 3 (0.0%) | 0 of 3 (0.0%) |" in lines
    assert "None: every query passed or failed under all versions alike." in report
    assert "### answer-v1: 2" in lines
    assert any(
        line.startswith("- `una-06` Does Calderwick Desk integrate with Slack?") for line in lines
    )
    assert "| Mode | mock |" in lines and "| Answer model | extractive-v1 |" in lines
    assert promptfoo.render_report(result) == report


def test_a_live_report_has_no_warning_and_lists_where_versions_disagree(
    recorded: dict[str, Any], workspace: Path
) -> None:
    result, _, _ = promptfoo.run(load_config())
    result["run"].update({"mode": "live", "queries_run": 80})
    better = result["queries"][2]["results"]["answer-v2"]
    better["passed"] = True
    for check in better["checks"].values():
        check["passed"] = True

    report = promptfoo.render_report(result)

    assert "not a quality result" not in report and "Partial run" not in report
    assert report.splitlines()[0].endswith("(live run)")
    # A single live run cannot tell a small difference from run-to-run variation.
    assert "> **One run.**" in report and "until it repeats across runs" in report
    assert "| `una-06` Does Calderwick Desk integrate with Slack? | fail: " in report
    disagreement = next(line for line in report.splitlines() if line.startswith("| `una-06`"))
    assert disagreement.endswith("| pass |") and "correctness" in disagreement


def test_uncommitted_changes_means_changes_to_what_is_measured(tmp_path: Path) -> None:
    """Result files from an earlier run, not yet committed, do not make the tree dirty."""

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "answer.v1.yaml").write_text("one\n")
    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "first")

    commit, dirty = promptfoo.git_state(tmp_path)
    assert len(commit) >= 7 and dirty is False

    results = tmp_path / promptfoo.RESULTS_DIR
    results.mkdir(parents=True)
    (results / "2026-11-12T115813Z-live.json").write_text("{}")
    assert promptfoo.git_state(tmp_path) == (commit, False)
    # The same for another evaluation's results: in Step 11 a RAGAS run was labelled
    # "with uncommitted changes" only because the run before it had not been committed.
    other = results.parent / "ragas"
    other.mkdir()
    (other / "2026-11-12T145126Z-live.json").write_text("{}")
    assert promptfoo.git_state(tmp_path) == (commit, False)
    (results.parent.parent / "README.md").write_text("changed\n")  # evals/ itself still counts
    assert promptfoo.git_state(tmp_path) == (commit, True)
    (results.parent.parent / "README.md").unlink()

    (tmp_path / "prompts" / "answer.v1.yaml").write_text("two\n")
    assert promptfoo.git_state(tmp_path) == (commit, True)
    git("checkout", "-q", "--", "prompts/answer.v1.yaml")
    (tmp_path / "prompts" / "answer.v3.yaml").write_text("new\n")  # an untracked prompt counts
    assert promptfoo.git_state(tmp_path) == (commit, True)


def test_outside_a_git_checkout_the_commit_is_unknown(tmp_path: Path) -> None:
    assert promptfoo.git_state(tmp_path)[0] == "unknown"


@pytest.mark.parametrize(
    ("providers", "mode"),
    [
        ({}, "mock"),
        ({"RAG_LLM__PROVIDER": "anthropic"}, "mixed"),
        (
            {"RAG_EMBEDDING__PROVIDER": "pinecone", "RAG_VECTOR_STORE__PROVIDER": "pinecone"},
            "mixed",
        ),
        (
            {
                "RAG_LLM__PROVIDER": "anthropic",
                "RAG_EMBEDDING__PROVIDER": "pinecone",
                "RAG_VECTOR_STORE__PROVIDER": "pinecone",
            },
            "live",
        ),
    ],
)
def test_a_run_is_live_only_when_no_provider_is_a_stand_in(
    project: Path, providers: dict[str, str], mode: str
) -> None:
    assert promptfoo.run_mode(load_config(env=providers)) == mode


def test_promptfoo_failing_is_an_error_with_what_it_printed(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NPX_EXIT", "1")

    with pytest.raises(promptfoo.PromptfooError, match="exited with code 1") as raised:
        promptfoo.run(load_config())

    assert "something went wrong" in str(raised.value)
    # It did write an output file; a failed run's output is still not turned into results.
    assert not (workspace / "evals" / "results").exists()


def test_promptfoo_writing_nothing_is_an_error(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_NPX_WRITES", "0")

    with pytest.raises(promptfoo.PromptfooError, match="exited with code 0"):
        promptfoo.run(load_config())


def test_without_node_the_error_says_what_to_install(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(workspace / "nothing-here"))

    with pytest.raises(promptfoo.PromptfooError, match=r"needs Node\.js 22\.22 or newer") as raised:
        promptfoo.run(load_config())

    assert "brew install node" in str(raised.value)


@pytest.mark.parametrize(
    ("version", "accepted"),
    [("v22.21.9", False), ("v20.11.1", False), ("v22.22.0", True), ("v26.13.1", True)],
)
def test_an_old_node_is_refused_before_anything_is_downloaded(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, version: str, accepted: bool
) -> None:
    monkeypatch.setenv("FAKE_NODE_VERSION", version)

    if accepted:
        assert promptfoo.find_node()[2] == tuple(int(part) for part in version[1:].split("."))
        return
    with pytest.raises(promptfoo.PromptfooError, match=f"this is {version[1:]}"):
        promptfoo.run(load_config())
    assert not (workspace / "npx-call.json").exists()


# --------------------------------------------------------------------------- #
# The command
# --------------------------------------------------------------------------- #


def test_the_command_runs_the_comparison_and_says_where_the_results_are(workspace: Path) -> None:
    result = runner.invoke(app, ["eval", "prompts", "--first", "3"])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith(f"Running Promptfoo {promptfoo.PROMPTFOO_VERSION} in mock mode ")
    assert any(line.startswith("Not a quality result") for line in lines)
    assert "Partial run: 3 of 80 queries." in lines
    assert (
        "answer-v1    1 of 3 pass (33.3%)   "
        "format 3, citation_presence 1, citation_support 1, correctness 1" in lines
    )
    report = next(line for line in lines if line.startswith("Report : "))
    assert report.startswith("Report : evals/results/promptfoo/")
    assert report.endswith("-mock-partial.md")
    assert (workspace / report.removeprefix("Report : ")).is_file()
    assert npx_call(workspace)["args"].count("--filter-first-n") == 1


def test_the_command_fails_cleanly_without_node(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(workspace / "nothing-here"))

    result = runner.invoke(app, ["eval", "prompts"])

    assert result.exit_code == 1
    assert "Promptfoo needs Node.js 22.22 or newer" in result.output
    assert "Traceback" not in result.output


def test_the_command_refuses_to_start_a_live_run_without_the_keys(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_LLM__PROVIDER", "anthropic")

    result = runner.invoke(app, ["eval", "prompts"])

    assert result.exit_code == 1 and "ANTHROPIC_API_KEY" in result.output
    assert not (workspace / "npx-call.json").exists()


def test_stand_in_results_and_promptfoos_own_files_are_git_ignored(repo_root: Path) -> None:
    ignored = (repo_root / ".gitignore").read_text("utf-8").splitlines()

    assert ".promptfoo/" in ignored
    assert "evals/results/promptfoo/*-mock.*" in ignored
    assert "evals/results/promptfoo/*-mixed.*" in ignored
    assert "evals/results/promptfoo/*-partial.*" in ignored


def test_a_run_over_the_whole_set_is_named_by_time_and_mode_alone(workspace: Path) -> None:
    """Only such a file can be committed: a live run of every query."""
    three = yaml.safe_load((workspace / promptfoo.QUERIES_FILE).read_text("utf-8"))[:3]
    (workspace / promptfoo.QUERIES_FILE).write_text(yaml.safe_dump(three), "utf-8")

    result, json_path, report_path = promptfoo.run(load_config())

    assert (result["run"]["queries_run"], result["run"]["queries_in_file"]) == (3, 3)
    assert json_path.name.endswith("Z-mock.json") and report_path.name.endswith("Z-mock.md")
    assert "Partial run" not in report_path.read_text("utf-8")


def test_what_the_guardrails_did_is_counted_per_version(recorded: dict[str, Any]) -> None:
    changed = json.loads(json.dumps(recorded))
    first = changed["results"]["results"][0]
    first["response"]["metadata"]["record"]["guardrails"] = ["output_grounding drop_sentences"]

    summary = promptfoo.summarize(changed)

    label = str(first["provider"].get("label"))
    version = next(v for v in summary["versions"] if v["label"] == label)
    assert version["guardrails"] == {"output_grounding drop_sentences": 1}
    assert version["guarded_queries"] == 1
    query = next(q for q in summary["queries"] if q["id"] == first["testCase"]["metadata"]["id"])
    assert query["results"][label]["guardrails"] == ["output_grounding drop_sentences"]
    assert query["results"][label]["rejected_reply"] == ""


def test_a_rejected_reply_is_kept_in_the_results_for_reading_later(
    recorded: dict[str, Any],
) -> None:
    changed = json.loads(json.dumps(recorded))
    first = changed["results"]["results"][0]
    first["response"]["metadata"]["record"]["rejected_reply"] = (
        "First answer. Wait, I need to fix that."
    )

    summary = promptfoo.summarize(changed)

    label = str(first["provider"].get("label"))
    query = next(q for q in summary["queries"] if q["id"] == first["testCase"]["metadata"]["id"])
    assert query["results"][label]["rejected_reply"] == "First answer. Wait, I need to fix that."


def test_records_from_before_the_guardrails_count_as_none(recorded: dict[str, Any]) -> None:
    summary = promptfoo.summarize(recorded)
    assert all(v["guardrails"] == {} and v["guarded_queries"] == 0 for v in summary["versions"])
