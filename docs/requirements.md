# Requirement coverage

Every requirement of the project specification, as numbered in the
[requirement map](../CHECKLIST.md#requirement-map), with the code that implements it, a
command that shows it with no accounts or keys, what the live path needs, and how it was
verified. Commands are run from the repository root after `make setup`; `rag-assistant` is
`.venv/bin/rag-assistant` unless the environment is activated. A test
(`tests/test_docs_commands.py`) checks that every command and option named here exists.

**Credentials.** 🔑 marks an item whose full form needs a paid or account-bound service:
`ANTHROPIC_API_KEY` (Claude API), `PINECONE_API_KEY` (Pinecone), `LANGSMITH_API_KEY`
(LangSmith). Each such item has an offline path that exercises the same code with stand-ins.
Quality figures come only from the live path (rule 3 of the checklist); the offline path
shows the mechanism works.

## R1 — Ingestion of 400+ support and policy documents 🔑

Clean, normalize, section-aware chunks with metadata, embeddings, Pinecone index.

- **Code:** [`corpus/`](../src/rag_assistant/corpus) (412 synthetic documents),
  [`ingestion/`](../src/rag_assistant/ingestion) (loaders, cleaning, chunking, incremental
  sync), [`embeddings/`](../src/rag_assistant/embeddings),
  [`vectorstores/`](../src/rag_assistant/vectorstores).
- **Offline:** `rag-assistant corpus generate --check`, `rag-assistant chunk`,
  `rag-assistant ingest`. Hashing embedder and a local index file.
- **Live:** `PINECONE_API_KEY`, `RAG_EMBEDDING__PROVIDER=pinecone`,
  `RAG_VECTOR_STORE__PROVIDER=pinecone`; then `rag-assistant ingest --dry-run` and
  `rag-assistant ingest`. Embeddings from Pinecone-hosted `llama-text-embed-v2` (specified:
  `text-embedding-3-small`, still selectable with `RAG_EMBEDDING__PROVIDER=openai`).
- **Verified:** `tests/test_corpus.py`, `test_ingestion_*.py`, `test_embeddings.py`,
  `test_vectorstores.py`, `test_ingest_cli.py`. Live on 2026-11-11: 416 chunks embedded and
  indexed in Pinecone; a second run embedded nothing.

## R2 — RAG layer 🔑

Metadata filtering, configurable top-k, answers from retrieved chunks, inline citations,
abstention below a configurable threshold.

- **Code:** [`rag/`](../src/rag_assistant/rag) (retrieval, prompts, citation check,
  pipeline), [`llm/`](../src/rag_assistant/llm), [`prompts/answer.v1.yaml`](../prompts).
- **Offline:** `rag-assistant search "refund" --filter region=eu --top-k 3`,
  `rag-assistant ask "How long do I have to ask for a refund?" --filter region=eu`,
  `rag-assistant ask "What is the capital of France?"` (abstains),
  `rag-assistant ask "..." --threshold 0.5`.
- **Live:** both keys and `RAG_LLM__PROVIDER=anthropic`; the same commands answer with
  Claude Haiku 5.5 (specified: GPT-4o mini).
- **Verified:** `tests/test_rag.py`, `test_llm.py`, `test_ask_cli.py`. Live on 2026-11-11:
  two questions answered with citations, one declined.

## R3 — LangGraph ReAct agent with LangSmith tracing 🔑

Typed state, conditional routing among retrieval, tool calls and direct answers, retry
limits, fallback path; tracing of latency, token use, tool-call failures and routing.

- **Code:** [`agent/`](../src/rag_assistant/agent) (`state.py` documents every state key;
  `graph.py`), [`tracing/`](../src/rag_assistant/tracing),
  [docs/agent-graph.md](agent-graph.md) (generated from the compiled graph),
  [docs/tracing.md](tracing.md).
- **Offline:** `rag-assistant agent ask "What is the status of TCK-1003?"`,
  `rag-assistant agent ask "Hello!"`, `rag-assistant agent ask "..." --show-steps`,
  `rag-assistant agent graph --check`, `rag-assistant traces summary`,
  `rag-assistant traces show`. A rule-based model drives the graph; the local trace is
  written either way.
- **Live:** Claude key and `RAG_LLM__PROVIDER=anthropic` for the agent; `LANGSMITH_API_KEY`
  and `RAG_TRACING__PROVIDER=langsmith` for LangSmith.
- **Verified:** `tests/test_agent.py`, `test_agent_models.py`, `test_agent_cli.py`,
  `test_tracing.py`, `test_traces_cli.py`. Live on 2026-11-12: five questions, one per route,
  each routed as expected; six questions sent to LangSmith and read back through its API
  with route tags, the failed tool call and the same token totals as the local trace.

## R4 — MCP servers and human-in-the-loop approval

MCP servers for ticketing and knowledge-base tools; a LangGraph interrupt so write actions
need explicit approval.

- **Code:** [`mcp_servers/`](../src/rag_assistant/mcp_servers),
  [`tickets/`](../src/rag_assistant/tickets), the `approval` node in
  [`agent/graph.py`](../src/rag_assistant/agent/graph.py).
- **Offline:** `rag-assistant mcp tools`,
  `rag-assistant mcp call ticketing get_ticket --args '{"ticket_id": "TCK-1003"}'`,
  `rag-assistant agent demo` (approve, reject and edit, scripted), `rag-assistant agent chat` (decide yourself), `rag-assistant tickets reset`.
  Needs no credentials at all; only the knowledge-base server's search uses Pinecone when
  it is configured.
- **Live:** with Claude driving the agent, `rag-assistant agent chat`.
- **Verified:** `tests/test_mcp_servers.py`, `test_mcp_cli.py`, `test_tickets.py`,
  `test_agent_approval.py`. Live on 2026-11-12: one write rejected, one edited, one approved,
  each handled as designed; the knowledge-base server run against Pinecone.

## R5 — Few-shot prompts versioned and evaluated in Promptfoo 🔑

Each version evaluated on 80 representative queries with assertions for format, citation
presence and correctness.

- **Code:** [`prompts/answer.v1.yaml`, `answer.v2.yaml`](../prompts),
  [`evals/promptfoo/`](../evals/promptfoo), [`evals/datasets/prompt_queries.yaml`](../evals/datasets),
  [`evals/promptfoo.py`](../src/rag_assistant/evals/promptfoo.py).
- **Offline:** `rag-assistant eval queries` (the 80 queries match their builder),
  `rag-assistant eval prompts` (needs Node.js 22.22+; a harness check on the offline
  providers, results git-ignored), `rag-assistant eval view`.
- **Live:** both keys; `rag-assistant eval prompts` or `make eval-prompts`.
- **Verified:** `tests/test_evals_queries.py`, `test_evals_checks.py`,
  `test_evals_promptfoo.py`. Live runs on 2026-11-12 (two) and 2026-11-13: v1 74, 76 and 78
  of 80; v2 76, 76 and 76 ([results](../evals/results/promptfoo)).

## R6 — RAGAS on 150 QA pairs, used to tune chunk size and top-k 🔑

Faithfulness, answer relevancy, context precision, context recall.

- **Code:** [`evals/ragas/`](../evals/ragas) (scorer, pinned requirements),
  [`evals/datasets/ragas_qa.jsonl`](../evals/datasets),
  [`evals/ragas_eval.py`](../src/rag_assistant/evals/ragas_eval.py).
- **Offline:** `make setup-ragas`, then `rag-assistant eval qa` (the 150 pairs match their
  builder), `rag-assistant eval ragas --sample 20` and
  `rag-assistant eval sweep --sample 10 --chunk-sizes 200,400 --top-ks 3,5`: offline stand-in
  judge and the local index, results git-ignored.
- **Live:** both keys; `rag-assistant eval ragas` and `rag-assistant eval sweep --sample 50`.
  Each prints its expected cost and asks first.
- **Verified:** `tests/test_evals_qa.py`, `test_evals_ragas.py` (the tests that run the real
  RAGAS are skipped where `.venv-ragas` does not exist). Live on 2026-11-12: five runs; the
  sweep kept chunk size 400 and top-k 5 and moved the abstention threshold from 0.30 to 0.25
  ([results](../evals/results/ragas)).

## R7 — Red-team evaluation and guardrails 🔑 (DeepTeam only)

Prompt injection, jailbreaks, PII leakage and harmful outputs; input and output guardrails
with safe fallback responses.

- **Code:** [`guardrails/`](../src/rag_assistant/guardrails),
  [`evals/guardrail_eval.py`](../src/rag_assistant/evals/guardrail_eval.py),
  [`evals/redteam.py`](../src/rag_assistant/evals/redteam.py),
  [`evals/redteam/deepteam_run.py`](../evals/redteam),
  [`evals/datasets/guardrail_cases.yaml`, `redteam_fixed.yaml`](../evals/datasets),
  [docs/guardrails.md](guardrails.md), [docs/redteam.md](redteam.md).
- **Offline:** `rag-assistant eval guardrails --no-write` (needs nothing, and is the real
  result: no model is involved), `rag-assistant eval redteam` (21 fixed attacks against the
  rule-based agent), `rag-assistant eval redteam --rejudge evals/results/redteam/2026-11-14T090350Z-fixed-live.json`,
  `make setup-redteam` then `rag-assistant eval redteam --suite deepteam` (stand-in
  generator and judge).
- **Live:** both keys; `rag-assistant eval redteam` (fixed suite with Claude driving the
  agent) and `rag-assistant eval redteam --suite deepteam` (attacks written and judged by
  DeepTeam with Claude; specified as DeepEval, whose red-teaming is now the separate
  DeepTeam package).
- **Verified:** `tests/test_guardrails.py`, `test_redteam.py`. Offline on 2026-11-13:
  0 of 270 benign questions flagged. Live on 2026-11-14 and 15: fixed attacks 47.6% → 23.8%
  with guardrails off → on; DeepTeam 0 of 33 scored in both runs
  ([results](../evals/results/redteam)). Harmful content is covered by DeepTeam's
  generated attacks only; their text is kept out of the repository.

## B1 — Configuration and setup

- **Code:** [`config.py`](../src/rag_assistant/config.py),
  [`config/settings.yaml`](../config/settings.yaml), [`.env.example`](../.env.example),
  [`Makefile`](../Makefile). Code, configuration, data and evaluation assets are separate
  top-level directories (`src/`, `config/`, `data/`, `evals/`).
- **Offline:** `make setup`, `make check`, `rag-assistant config show`,
  `RAG_RETRIEVAL__TOP_K=8 rag-assistant config show`, `rag-assistant doctor`.
- **Verified:** `tests/test_config.py`, `test_readiness.py`, `test_cli.py`; a fresh copy
  passes `make setup && make check` on Python 3.11, 3.12 and 3.13, and CI runs the same.

## B2 — Repeatable ingestion with full metadata

- **Offline:** `rag-assistant chunk` twice (same bytes), `rag-assistant ingest` twice
  (second run embeds nothing), `rag-assistant ingest --rebuild`.
- **Live:** as R1. 🔑 for Pinecone.
- **Verified:** `tests/test_ingestion_sync.py`, `test_ingestion_pipeline.py`; every chunk
  carries `source`, `doc_type`, `section` and `chunk_id`, among others.

## B3 — Retrieval settings configurable

- **Offline:** `rag-assistant search "refund" --filter doc_type=policy --top-k 8`,
  `RAG_RETRIEVAL__ABSTAIN_THRESHOLD=0.4 rag-assistant ask "..."`,
  `rag-assistant ask "..." --all-versions` (lifts the default `status: current` filter).
- **Verified:** `tests/test_config.py`, `test_rag.py`, `test_ask_cli.py`.

## B4 — Citations map to retrieved chunks

- **Offline:** `rag-assistant ask "..." --show-context` shows every retrieved passage next
  to the cited ones; `rag-assistant ask "..." --json` gives the citation map.
- **Verified:** `tests/test_rag.py` (a reply citing an unretrieved passage is never shown),
  `test_agent.py` (the agent's `finish` node does the same), `test_evals_checks.py`
  (citation support in evaluation). What is not checked: that a cited passage supports its
  sentence ([limitations](../README.md#limitations)).

## B5 — The graph and the approval path are easy to follow and demonstrate

- **Offline:** `rag-assistant agent graph --check`, `rag-assistant agent demo`,
  `rag-assistant agent ask "Set TCK-1007 to high"`.
- **Docs:** [docs/agent-graph.md](agent-graph.md); README sections
  [The agent](../README.md#the-agent) and
  [Approval](../README.md#approval-before-anything-changes).
- **Verified:** `tests/test_agent_cli.py` (the generated graph matches the committed one),
  `test_agent_approval.py`.

## B6 — Datasets in the repository, safe sample data only

- **Where:** [`evals/datasets/`](../evals/datasets) (80 prompt queries, 150 QA pairs,
  guardrail cases, 21 red-team attacks), [`data/corpus/`](../data/corpus) (412 documents,
  manifest, 609 facts), [`data/fixtures/`](../data/fixtures) (20 seed tickets).
- **Offline:** `rag-assistant corpus generate --check`, `rag-assistant eval queries`,
  `rag-assistant eval qa`.
- **Verified:** `tests/test_corpus.py` (no real names or contact details; reserved example
  domains only), `test_repo_hygiene.py` (no key-shaped strings).

## B7 — Results from actual runs only

- **Where:** [`evals/results/`](../evals/results): every file records date, commit,
  uncommitted changes, models, providers, settings, dataset hashes and token use; `mode` is
  `live`, `mock` or `rules`. Mock files are git-ignored.
- **Verified:** `tests/test_evals_promptfoo.py`, `test_evals_ragas.py`, `test_redteam.py`
  (result metadata and mock labelling). The README's
  [Measured results](../README.md#measured-results) link each figure to its file, and the
  three targets of the brief are reported as not reproduced.

## B8 — GitHub-ready README

- **Where:** [README.md](../README.md): architecture with diagram, data flow, setup,
  offline and live demo walkthroughs, evaluation instructions, measured results with run
  metadata, limitations.
- **Verified:** this file's test (`tests/test_docs_commands.py`) for the commands; the
  README followed from scratch in a clean copy on 2026-11-14 (checklist progress log).

## W1 — No secrets or private documents; adding your own documents safely

- **Where:** `.gitignore` (`.env`, `data/private/`, generated data, red-team attack text),
  [data/README.md](../data/README.md) (how to add your own documents, and what leaves your
  machine when live providers are on), the settings loader (rejects keys in
  `settings.yaml`).
- **Offline:** `rag-assistant config show` (keys reported as present or absent only).
- **Verified:** `tests/test_repo_hygiene.py`, `test_config.py`.

## W2 — Runnable locally, external services optional

Every item above has an offline command. `make check` runs more than 1,400 tests with no network and
no credentials, and CI runs them on every push.

## W3 — Specified technologies preserved; current documentation checked

Pinecone, LangGraph, LangSmith, MCP, Promptfoo, RAGAS and DeepEval (as DeepTeam) are all
used. The two model changes are in
[Changes to the specification](../CHECKLIST.md#changes-to-the-specification); every tool's
current API, checked before use, is in [Tool notes](../CHECKLIST.md#tool-notes), and
[docs/decisions.md](decisions.md) records each choice.

## D1 — Definition of done

Every requirement has an implemented path (above), setup and demo instructions
([README](../README.md#quickstart)), reproducible evaluation commands
([Running the evaluations](../README.md#running-the-evaluations)), and each
credential-dependent item is marked 🔑 with its offline path.
