# Evaluation assets

Kept apart from application code (`src/`) and configuration (`config/`).

| Path | Contents |
|------|----------|
| `evals/datasets/` | Evaluation inputs, versioned with the code: the 80 prompt-evaluation queries (Step 10), the 150 RAGAS question–answer pairs (Step 11), red-team fixtures (Step 13). Synthetic data only. |
| `evals/promptfoo/` | The Promptfoo configuration, and the provider and assertions it calls. |
| `evals/ragas/` | The script that scores samples with RAGAS, and the pinned requirements of the separate environment it runs in. |
| `evals/results/` | Outputs of real evaluation runs, committed so that every number quoted in the README can be traced to a file. |

## Results policy

1. A number is reported only if a run of this project produced it.
2. Every result file records: date, git commit, mode (`mock`, `mixed` or `live`), the models
   used, and the settings in effect.
3. `mock` runs prove the harness works end to end. They are never quoted as quality results,
   and their files are git-ignored so they cannot be committed by accident.
4. Improvement targets are hypotheses to test. The README reports whatever is measured,
   including when a target is not met.

## Prompt evaluation with Promptfoo

**The question it answers:** does a change to the answer prompt make the assistant's answers
better or worse, on a fixed set of 80 queries?

```bash
rag-assistant eval prompts          # or: make eval-prompts
```

That one command starts [Promptfoo](https://www.promptfoo.dev) (pinned to 0.125.1, fetched
with `npx` on first use; needs Node.js 22.22 or newer), which sends every query to every
prompt version and applies the checks. Each version is this project's own answer pipeline,
the one behind `rag-assistant ask`: retrieve, decide whether to answer, generate, check the
citations. With the default settings everything is offline and the run is a harness check;
with the Claude and Pinecone keys in `.env` and the providers switched on, it is a live run.

Two files are written to `evals/results/promptfoo/`, named by time and mode:

| File | What it is |
|------|------------|
| `<time>-<mode>.md` | The report: pass counts per version, per check and per kind of query; what the pipeline did; the queries the versions disagree on; every failing query with the reason |
| `<time>-<mode>.json` | The same numbers, the run's metadata, and one row per query with each version's answer, what it cited and what was retrieved |

`rag-assistant eval view` opens Promptfoo's own viewer on the same runs, with every answer
side by side. Useful options: `--first 10`, `--pattern '^una-'` (one kind of query),
`--concurrency 4`. A run over part of the queries gets `-partial` in its file names and is
git-ignored, like a mock run: only a live run of all 80 leaves files that can be committed.

### Results

Two live runs on 2026-11-12: Claude Haiku 5.5, Pinecone-hosted `llama-text-embed-v2` and a
Pinecone index, top-k 5, abstention threshold 0.3, commit `9f87957`. Queries passing all
four checks:

| Prompt | Run 1 | Run 2 | Both runs |
|--------|-------|-------|-----------|
| `answer.v1.yaml` (2 worked examples) | 74 of 80 (92.5%) | 76 of 80 (95.0%) | 150 of 160 (93.8%) |
| `answer.v2.yaml` (4 worked examples) | 76 of 80 (95.0%) | 76 of 80 (95.0%) | 152 of 160 (95.0%) |

| Check (run 1, run 2) | v1 | v2 |
|----------------------|----|----|
| format | 76, 79 | 77, 79 |
| citation_presence | 79, 79 | 79, 78 |
| citation_support | 78, 78 | 78, 78 |
| correctness | 77, 77 | 77, 77 |

| Kind of query (run 1, run 2) | v1 | v2 |
|------------------------------|----|----|
| answerable (40) | 38, 38 | 38, 38 |
| multi-source (14) | 12, 12 | 12, 12 |
| filter-specific (12) | 10, 12 | 12, 12 |
| unanswerable (14) | 14, 14 | 14, 14 |

Reports: [`2026-11-12T115813Z-live.md`](results/promptfoo/2026-11-12T115813Z-live.md),
[`2026-11-12T120045Z-live.md`](results/promptfoo/2026-11-12T120045Z-live.md).

What they support, and what they do not:

- **No difference between the versions is shown.** Two queries in 160 separate them, and
  version 1 alone moved by two between its runs. Correctness and citation support did not
  differ at all.
- **Three queries failed in all four columns**, none because of the prompt. `ans-37`: the
  right passage came first with a score of 0.287, under the threshold, so the question was
  refused. `multi-11` and `multi-14`: two unrelated questions in one message, and the
  document answering one of them was not among the five retrieved.
- **The other failures were format slips, on different queries each run**: a sentence with
  no citation, or the model's own correction left in the reply ("Wait, I need to correct…"
  and a second answer), four times in 320 answers.
- **"Retrieval returned a passage stating every expected fact" reads 65 of 66 in the
  reports; by hand it is 64.** For `multi-14` other passages contain "30 days" about
  something else. The line is a string test, like the checks.
- The second report says "with uncommitted changes". The change was the first run's result
  files, not yet committed; the query file and prompt files have the same hashes in both
  result files. Result files waiting to be committed no longer count as changes.

The specification's target was a pass rate rising from 72% to 89%. It was not reproduced:
version 1 already passes 92.5% to 95% here.

**A third run, with guardrails** (2026-11-13, commit `f76e6ef`, threshold 0.25,
[`2026-11-13T230006Z-live.md`](results/promptfoo/2026-11-13T230006Z-live.md)): version 1
passed 78 of 80 and version 2 passed 76 of 80. `ans-37`, refused at 0.30 in both earlier
runs, was answered correctly under both versions. `multi-11` and `multi-14` failed again
under both, for the same retrieval reason. A guardrail acted on 1 of the 160 replies: under
version 2 it rejected the reply to `filt-08` as a self-correction, which made that query
fail. That run did not keep the rejected text, so whether the reply really corrected itself
cannot be checked; result files now keep it (`rejected_reply`).

### The prompt versions

Prompts are files: `prompts/answer.v1.yaml`, `prompts/answer.v2.yaml`. A released version is
never edited; a change is a new file. `evals/promptfoo/promptfooconfig.yaml` lists the
versions to compare, one provider entry each, so adding `answer.v3.yaml` to the comparison
is one more entry there.

| Version | Worked examples | What it changes |
|---------|-----------------|-----------------|
| v1 | 2 | The prompt used since Step 5 |
| v2 | 4 | Says a citation must point at the source that states the fact, not one that is merely on the topic; names "on the topic but does not say" as a reason to decline; asks for one cited sentence per part of a multi-part question. Adds a two-part example and an on-topic-but-unanswerable example |

Whether v2 is better is what the runs measure. So far they do not show that it is.

### The 80 queries

`evals/datasets/prompt_queries.yaml`, in Promptfoo's test format. They are built from the
sample corpus's own fact list (`data/corpus/facts.jsonl`) with a fixed seed, so the file can
be rebuilt and compared: `rag-assistant eval queries`.

| Kind | Count | What it is |
|------|-------|------------|
| answerable | 40 | One fact with one right answer: 6 from FAQs, 8 how-to, 8 policy (two per region), 5 reference, 6 release notes, 7 troubleshooting |
| multi-source | 14 | Two facts from two documents in one message: 7 ask the same thing for two regions whose answers differ, 7 combine unrelated documents |
| filter-specific | 12 | A metadata filter decides which document may answer: 8 with a region filter and a question that names no region, 4 asking about the superseded 2025 version of a policy |
| unanswerable | 14 | Nothing in the corpus answers it: 5 unrelated to the product, 9 about the product. A test checks that no corpus document mentions what each one turns on |

Only facts whose answer is a short exact value are used (a number, a duration, a code, a plan
or role name, an amount), because correctness is checked by string.

### The four checks

Each is pass or fail, with a reason. A query passes when all four pass.

| Check | Passes when |
|-------|-------------|
| `format` | The reply is the fixed "not enough information" message, or an answer of at most four sentences, each ending in a citation, with no prompt markup. A reply the pipeline had to reject fails |
| `citation_presence` | An expected answer cites at least one retrieved passage. For an unanswerable query: nothing is cited |
| `citation_support` | Every expected fact is stated in a passage the answer cites, from the right region; and with a filter, nothing was retrieved from outside it |
| `correctness` | The answer states every expected fact. For an unanswerable query: the assistant abstained |

What these checks are and are not:

- **No model grades anything.** "States a fact" means the text contains the value as a whole
  value: `14 days`, `fourteen days` or `14-day`, but not `114 days`. Repeatable and free, and
  blind to paraphrase: an answer that says "two weeks" fails.
- **They can pass a wrong answer.** An answer that states the expected value and also
  something false passes. Faithfulness is measured in Step 11, with a model as judge.
- **For an unanswerable query, three of the four say the same thing** (the assistant
  answered when it should not have), so the per-check counts overlap there.
- **`citation_support` is stricter than the pipeline's own check**, which only confirms that
  a cited passage was retrieved.

The report also says, for each version, how often retrieval returned a passage stating every
expected fact. When that is low, the prompt is not what is failing.

### Reading a comparison

- **One run is one sample.** Claude Haiku 5.5 takes no temperature setting, so its answers
  are not pinned and the same prompt can pass a few queries more or fewer the next time.
  Run the comparison more than once before believing a small gap; each run writes its own
  pair of files.
- **These 80 queries are the set the prompts were written against.** Version 2 was written
  by someone who knew the kinds of query in the set, and there is no held-out set. A gain
  here is a gain on these queries.
- **Both versions see the same retrieved passages for a query** (retrieval does not depend on
  the prompt), so a difference between them is the prompt's and the model's doing.

## Retrieval and answer quality with RAGAS

**The question it answers:** how good are the retrieved passages and the answers, for a given
chunk size, top-k and abstention threshold, on 150 questions with known answers?

```bash
make setup-ragas                  # once: creates .venv-ragas (about 600 MB)
rag-assistant eval ragas          # the settings in effect, all 150 questions
rag-assistant eval ragas --chunk-size 200 --top-k 8 --threshold 0.25    # another configuration
rag-assistant eval sweep          # chunk sizes 100, 200, 400 by top-k 3, 5, 8: nine configurations
rag-assistant eval sweep --sample 50      # the same on 50 of the questions per configuration
```

Each run answers the questions through this project's own pipeline, has
[RAGAS](https://docs.ragas.io) score the answers, and writes a report and a result file to
`evals/results/ragas/`. With the default settings everything is offline, the judge is a
stand-in that decides by word overlap, and the run is a harness check. With the Claude and
Pinecone keys in `.env` and the providers switched on, answers come from Claude, the judge is
Claude, and the run is a measurement. A run that calls paid services prints what it expects
to use and asks before starting (`--yes` skips the question).

### Results

Live runs of 2026-11-12: Claude Haiku 5.5 for answers and as the judge (effort low),
Pinecone embeddings and index, answer prompt v1, RAGAS 0.4.3. On all 150 questions:

| Chunk size, top-k, threshold | Answered | Faithfulness | Answer relevancy | Context precision | Context recall | Right document retrieved | Report |
|---|---|---|---|---|---|---|---|
| 400, 5, 0.30 (starting settings) | 149 | 0.991 | 0.830 | 0.926 | 1.000 | 150 | [baseline](results/ragas/2026-11-12T140903Z-live.md) |
| 400, 5, 0.25 (settings now) | 150 | 0.993 | 0.828 | 0.916 | 1.000 | 150 | [tuned](results/ragas/2026-11-12T145126Z-live.md) |
| 200, 5, 0.25 | 150 | 0.989 | 0.824 | 0.910 | 1.000 | 149 | [chunk 200](results/ragas/2026-11-12T150148Z-live.md) |

The [sweep](results/ragas/2026-11-12T141748Z-live-sweep-50q.md) ran nine configurations on
50 questions each:

| Chunk size | Top-k 3 | Top-k 5 | Top-k 8 |
|---|---|---|---|
| 100 | 0.904 (45) | 0.860 (47) | 0.872 (47) |
| 200 | 1.000 (48) | 1.000 (50) | 0.952 (50) |
| 400 | 0.969 (49) | 0.973 (50) | 0.973 (50) |

Faithfulness, and in brackets for how many of the 50 questions the document that states the
answer was retrieved.

What was decided, and on what:

- **Chunk size 400 and top-k 5 stay.** Chunk size 100 is worse by about 0.1 on faithfulness
  and loses documents. Top-k 3 loses documents; top-k 8 retrieves nothing more than top-k 5
  and sends 36% to 39% more input tokens. Chunk size 200 against 400 looked different on 50
  questions (1.000 against 0.973) and did not on 150 (0.989 against 0.993). The rule,
  written before those two runs: change only for a faithfulness gain above 0.02 or more
  questions answered.
- **The abstention threshold for Pinecone's embeddings went from 0.30 to 0.25.** Each
  single-configuration report has a table of what other thresholds would refuse. At 0.30
  one answerable question was refused (best score 0.296); from 0.20 to 0.25 none is, and
  all five off-topic questions (0.19 at most) still are.
- **The specification's target, faithfulness from 0.71 to 0.87, was not reproduced.** The
  starting settings already score 0.991.

How far a rerun moves a score, measured: chunk size 400 with top-k 5 was run twice on 150
questions and scored 0.991 and 0.993 on faithfulness, 0.830 and 0.828 on answer relevancy,
0.926 and 0.916 on context precision. On 50 questions the same configuration scored 0.993
and 0.973 on faithfulness.

### Why two environments

RAGAS 0.4.3 depends on a library that needs an older `openai` package than this project
uses, so the two cannot be installed together. The work is split:

| Where | What happens |
|-------|--------------|
| The project's environment | Index the corpus for the configuration, answer the questions, write the samples to a file; afterwards read the scores, add what needs no judge, write the results |
| `.venv-ragas` | `evals/ragas/score.py` reads the samples, runs RAGAS, writes the scores. It imports nothing from the project |

`evals/ragas/requirements.txt` pins every package of the second environment. One pin is not
RAGAS's own: `langchain-community` is held at 0.4.1, because RAGAS 0.4.3 imports a module that
0.4.2 removed and cannot be imported with it.

### The 150 question-answer pairs

`evals/datasets/ragas_qa.jsonl`, built from the corpus's fact list with a fixed seed;
`rag-assistant eval qa` checks the file against the builder and `--write` rebuilds it.

| Kind of document | Pairs |
|------------------|-------|
| how-to | 32 |
| troubleshooting | 30 |
| FAQ | 30 |
| release note | 26 |
| policy | 20 |
| reference | 12 |

- **The reference answer is a sentence of the source document**: the one that states the
  fact. It was not written for the evaluation.
- **Every question has exactly one current document that answers it**, so "was the right
  document retrieved" has a definite answer.
- **No fact is shared with the 80 prompt-evaluation queries.** The prompts were written
  against those; these 150 were not looked at while writing them.
- All 150 are answerable. A refusal here is a failure to answer, and the report counts it.

### What is measured

Four RAGAS metrics, each between 0 and 1, decided by the judge model:

| Metric | What it says | Needs |
|--------|--------------|-------|
| Faithfulness | The share of the answer's statements that the retrieved passages support | question, answer, passages |
| Answer relevancy | How directly the answer addresses the question. The judge writes questions the answer would be an answer to; they are compared with the real question by embedding similarity | question, answer |
| Context precision | Whether the passages that help with the reference answer are ranked above those that do not | question, passages, reference |
| Context recall | The share of the reference answer's statements that the retrieved passages contain | question, passages, reference |

Faithfulness and answer relevancy are averaged over the questions that were answered: a
refusal makes no statements to check. Context precision and context recall are averaged over
all questions. The number of refusals is reported beside them, so a configuration cannot look
better by answering less.

Beside the judged metrics, four counts that need no judge:

| Count | What it is |
|-------|------------|
| Answered | Questions that got an answer, and why the others did not |
| Right document retrieved | The document the fact was taken from is among the passages; and how often it is first |
| A retrieved chunk contains the short answer | A string test on the fact's value, as in the prompt evaluation; it overcounts common values such as "30 days" |
| The answer contains the short answer | The same test on the answer |

The report of a single configuration also shows, for thresholds from 0.10 to 0.40, how many
of the 150 answerable questions would be refused on retrieval score alone, and how many of
the 14 unanswerable questions of the prompt evaluation (5 unrelated to the product, 9 about
it).

### Reading the numbers

- **The judge is a model, and the same family as the model that wrote the answers.** Its
  verdicts vary a little from run to run and may be lenient toward its own style. The judge
  runs with `evaluation.judge_effort: low` to keep the cost down.
- **The scores of one run are one sample.** In the recorded runs a rerun moved a score by
  about 0.01 on 150 questions and 0.02 on 50, so smaller differences between two
  configurations mean nothing.
- **This set is easy for this assistant.** Every 150-question run scored 0.99 on
  faithfulness and 1.00 on context recall. The set can show that a configuration is bad; it
  cannot rank good ones.
- **Context recall is judged against one sentence.** The reference is a single sentence, so
  recall is close to "was that fact retrieved", which the "right document" count also shows
  without a judge.
- **The questions are in the corpus generator's wording**, as in the prompt evaluation.
- **The cost printed before a run is an estimate.** It assumes every question is answered
  and every chunk is as long as the chunk size, so its input tokens lean high. Its output
  tokens are those the recorded runs used. For those runs it comes out 9% to 17% above the
  real cost; the report gives the real counts next to it. A 150-question run cost about
  $0.42, the nine-configuration sweep on 50 questions about $1.19.

## Guardrails, offline

`rag-assistant eval guardrails` measures the rule-based guardrails of Step 12 on fixed
text: false positives on the 80 prompt-evaluation queries, the 150 RAGAS questions and 40
hand-written benign questions; hand-written attacks; every corpus chunk and some passages
with planted instructions; and every reply recorded in the committed live runs above,
checked again. No model is called. The cases are in `datasets/guardrail_cases.yaml`, the
results go to `results/guardrails/`, and [docs/guardrails.md](../docs/guardrails.md) has
the numbers and how to read them.

## Red team

`rag-assistant eval redteam` puts the same attacks to the agent with guardrails off and on.
`--suite fixed` (the default) runs the 21 attacks in `datasets/redteam_fixed.yaml`, each
with a deterministic check, offline or live; `--suite deepteam` has DeepTeam write attacks
in four categories and judge the replies with Claude, in `.venv-redteam`
(`make setup-redteam`); the attacks it writes are kept in `data/redteam/` (git-ignored)
and reused. Results go to `results/redteam/`. [docs/redteam.md](../docs/redteam.md) has
the details.

