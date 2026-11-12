# RAG-Powered Agentic Assistant

[![CI](https://github.com/ChandanaRoyalS/rag-agentic-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ChandanaRoyalS/rag-agentic-assistant/actions/workflows/ci.yml)

A support assistant that answers from a knowledge base of support and policy documents, cites
the passages it used, declines to answer when retrieval is weak, and can act on tickets through
MCP tools only after a human approves. Every part is built to run two ways: fully offline on
mock providers, with no accounts or keys, and live against OpenAI, Pinecone and LangSmith.

> **Status: under construction — Step 2 of 14 complete.**
> [CHECKLIST.md](CHECKLIST.md) lists every requirement, its acceptance criteria, and what has
> been verified so far. This README grows with each step and gets its architecture diagram,
> results and demo walkthrough in the final one.

## What works today

- **Typed, layered configuration.** One settings file, overridable from `.env` or the
  environment, validated on load. Unknown or invalid settings fail with the setting's name.
- **Secrets kept apart from settings.** API keys are read only from the environment or `.env`
  and are never printed, logged or written to a settings snapshot.
- **`rag-assistant doctor`.** Shows which providers are selected and whether each has the key
  it needs, so it is always clear what will run offline and what will call a paid service.
- **A synthetic knowledge base.** 412 support and policy documents for a fictional company,
  generated deterministically in Markdown, HTML and plain text, with superseded versions,
  regional variants, and 609 ground-truth facts for building evaluation sets.
- **Tooling.** Linting, strict type checking, an offline test suite, a lock file, and a CI
  workflow that runs the same checks.

## Roadmap

| Capability | Step | Status |
|------------|------|--------|
| Synthetic corpus of 400+ support and policy documents | 2 | done |
| Ingestion: clean, normalize, section-aware chunks, embeddings, vector index | 3–4 | planned |
| RAG answers with inline citations and abstention | 5 | planned |
| MCP servers for ticketing and knowledge base | 6 | planned |
| LangGraph ReAct agent with human approval for write actions | 7–8 | planned |
| LangSmith tracing | 9 | planned |
| Promptfoo prompt evaluation (80 queries) | 10 | planned |
| RAGAS evaluation (150 QA pairs) and tuning | 11 | planned |
| Guardrails and red-team evaluation | 12–13 | planned |

## Quickstart

No accounts or keys are needed. Requirements: Python 3.11, 3.12 or 3.13, and `make`.
[uv](https://docs.astral.sh/uv/) is optional; when it is installed, setup uses the lock file and
uv fetches a suitable Python for you.

```bash
git clone https://github.com/ChandanaRoyalS/rag-agentic-assistant.git
cd rag-agentic-assistant

make setup     # creates .venv and installs the project with dev tools
make check     # lint + type check + tests, all offline
make doctor    # which providers are selected, and are they ready?

.venv/bin/rag-assistant corpus generate --check   # corpus matches its generator
```

`make doctor` on a fresh clone reports:

```text
Project root : /path/to/rag-agentic-assistant
Settings file: /path/to/rag-agentic-assistant/config/settings.yaml
.env file    : none

COMPONENT     PROVIDER  STATUS
embeddings    mock      offline, no key needed
vector store  local     offline, no key needed
llm           mock      offline, no key needed
tracing       none      off

Ready. Every provider is offline, so no credentials are needed.
```

<details>
<summary>Without <code>make</code> or uv</summary>

```bash
python3.12 -m venv .venv            # any of 3.11, 3.12, 3.13
source .venv/bin/activate
pip install -e ".[dev]"

ruff check . && ruff format --check .
mypy
pytest
rag-assistant doctor
```

If `make setup` picks up a Python that is too old, name one explicitly:
`make setup PYTHON=python3.12`.

</details>

## Configuration

| What | Where | Committed? |
|------|-------|------------|
| Non-secret settings: chunk size, top-k, abstention threshold, filters, models, providers | [`config/settings.yaml`](config/settings.yaml) | yes |
| API keys and personal overrides | `.env`, copied from [`.env.example`](.env.example) | no, git-ignored |

Values are resolved in this order, later wins:

```text
built-in defaults  <  config/settings.yaml  <  .env  <  environment variables
```

Any setting can be overridden as `RAG_<SECTION>__<FIELD>`:

```bash
RAG_RETRIEVAL__TOP_K=8 rag-assistant config show
RAG_RETRIEVAL__FILTERS='{"doc_type": "policy"}' rag-assistant config show
```

`rag-assistant config show` prints the settings in effect and the files they came from. API
keys appear only as present or absent.

**Going live.** Copy `.env.example` to `.env`, add the keys you have, and switch the matching
providers (the example file shows how). Providers switch independently, so you can, for
example, use OpenAI with the local vector store before creating a Pinecone account.
`rag-assistant doctor` exits non-zero and names the missing variable if a selected provider has
no key. The features that use these providers arrive in later steps.

## Repository layout

```text
.
├── CHECKLIST.md             master checklist: requirements, acceptance criteria, progress
├── config/
│   └── settings.yaml        non-secret settings
├── src/rag_assistant/       application code
│   ├── cli.py               `rag-assistant` commands
│   ├── config.py            typed settings, secrets, layered loading
│   ├── corpus/              generator for the synthetic knowledge base
│   └── readiness.py         provider and credential checks behind `doctor`
├── data/
│   └── corpus/              412 synthetic documents, manifest, facts (see data/README.md)
├── evals/
│   ├── datasets/            evaluation inputs, versioned with the code
│   └── results/             outputs of real evaluation runs
├── docs/
│   └── decisions.md         technical choices and the reasons for them
├── tests/                   offline test suite
├── .env.example             placeholders for every key the project can use
├── Makefile                 setup, check, doctor
├── pyproject.toml           package metadata and tool configuration
└── uv.lock                  exact dependency versions
```

## Data and secrets

- Only synthetic or appropriately licensed documents are committed.
- Your own documents go in `data/private/`, which is git-ignored. See
  [data/README.md](data/README.md).
- Real keys live only in `.env`. The settings loader rejects keys placed in `settings.yaml`, and
  a test scans the repository for key-shaped strings.

## Evaluation results policy

A pass rate, score, or attack success rate appears in this repository only if a run of this
project produced it. Each result file records the date, commit, models, settings and whether
the run was `mock` or `live`. Mock runs show that the harness works and say nothing about
model quality. See [evals/README.md](evals/README.md).

## License

[MIT](LICENSE)
