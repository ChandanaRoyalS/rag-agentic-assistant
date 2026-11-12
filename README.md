# RAG-Powered Agentic Assistant

[![CI](https://github.com/ChandanaRoyalS/rag-agentic-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ChandanaRoyalS/rag-agentic-assistant/actions/workflows/ci.yml)

A support assistant that answers from a knowledge base of support and policy documents, cites
the passages it used, declines to answer when retrieval is weak, and can act on tickets through
MCP tools only after a human approves. Every part is built to run two ways: fully offline on
mock providers, with no accounts or keys, and live against the Claude API, Pinecone and
LangSmith.

> **Status: under construction — Step 4 of 14 complete.**
> [CHECKLIST.md](CHECKLIST.md) lists every requirement, its acceptance criteria, and what has
> been verified so far. This README grows with each step and gets its architecture diagram,
> results and demo walkthrough in the final one.
>
> **Models.** The project was specified with GPT-4o mini and OpenAI embeddings. It now uses
> Claude Haiku 5.5 for answers (from Step 5) and a Pinecone-hosted embedding model; the
> checklist records the change and the reasons.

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
- **Loading, cleaning and chunking.** `rag-assistant chunk` reads Markdown, HTML and plain
  text, removes markup and page furniture, normalizes the text, and writes section-aware
  chunks with metadata and stable, content-based IDs. Running it again on unchanged files
  writes the same bytes.
- **Embedding and indexing, safe to re-run.** `rag-assistant ingest` embeds the chunks and
  loads them into a vector index. Run it again and only what changed is embedded; chunks that
  no longer exist are removed. Offline it uses a deterministic embedder and an index in one
  local file; with a Pinecone key it uses Pinecone for both: the hosted embedding model
  `llama-text-embed-v2` and a Pinecone index. Verified against the real service on
  2026-11-11: 416 chunks embedded and indexed, and nothing re-sent on the second run.
- **`rag-assistant search`.** Shows the chunks closest to a question, with scores and
  optional metadata filters. Retrieval only; answers arrive in Step 5.
- **Tooling.** Linting, strict type checking, an offline test suite, a lock file, and a CI
  workflow that runs the same checks.

## Roadmap

| Capability | Step | Status |
|------------|------|--------|
| Synthetic corpus of 400+ support and policy documents | 2 | done |
| Ingestion: clean, normalize, section-aware chunks with metadata | 3 | done |
| Ingestion: embeddings and vector index, safe to re-run | 4 | done |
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
.venv/bin/rag-assistant ingest                    # chunk, embed and index it (offline)
.venv/bin/rag-assistant search "how long do I have to ask for a refund" --filter region=eu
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

## Ingestion: from files to chunks

```bash
rag-assistant chunk                                      # the sample corpus, default settings
rag-assistant chunk --chunk-size 200 --chunk-overlap 40  # try other sizes
rag-assistant chunk --source data/private                # your own folder (git-ignored)
rag-assistant chunk --dry-run                            # summary only, write nothing
```

On the sample corpus with the default settings this prints:

```text
Source   : data/corpus
Settings : chunk_size=400, chunk_overlap=60 (tokens are estimated: estimate-v1)
Documents: 412
Chunks   : 416 from 2144 sections (0 sections split for length)
Tokens   : min 66, median 225, p95 296, max 398 per chunk
Removed  : 510 boilerplate lines or blocks
Skipped  : 0
Wrote data/processed/chunks.jsonl and data/processed/chunk_report.json.
```

What happens to each file:

1. **Load.** Markdown, HTML and plain text are parsed with the standard library into a title,
   a heading path and blocks: paragraphs, list items, table rows, notes and code.
2. **Clean.** Scripts, styles, navigation, cookie banners, footers, front matter, export
   headers and "Was this helpful?" lines are dropped. Unicode is normalized, odd spaces and
   curly quotes become plain ones, and whitespace is collapsed. Table rows are rewritten as
   `Plan: Team | Window: 14 days`, so a row still makes sense on its own.
3. **Chunk.** Whole sections are packed into a chunk until the size limit is reached, so
   breaks fall between sections. Only a section longer than the limit is split, between
   paragraphs, list items, table rows or lines of code, with the configured overlap between
   its parts.
4. **Label.** Each chunk records its document, source path, type, product, region, status,
   version and dates, the section headings it contains, its position, an estimated token
   count and a content hash. The chunk ID is the document ID plus the start of that hash, so
   it changes only when the chunk's text changes.

One line of `data/processed/chunks.jsonl`, shortened:

```json
{"chunk_id": "ts-dsk-4402:37a87882dbc3", "doc_id": "ts-dsk-4402",
 "source": "data/corpus/docs/troubleshooting/ts-dsk-4402.txt",
 "title": "DSK-4402: The routing rule could not be saved", "doc_type": "troubleshooting",
 "product": "desk", "region": "global", "status": "current", "version": "1",
 "section": "Symptoms", "sections": ["Symptoms", "Cause", "Resolution", "..."],
 "chunk_index": 0, "part": 1, "parts": 1, "token_count": 204,
 "content_hash": "37a87882dbc3ee5d...", "text": "Calderwick Desk shows error DSK-4402 ..."}
```

Two things to know about the numbers. Token counts come from a built-in estimate, not a
model's tokenizer, so that chunking works offline. The estimate runs low: Pinecone's embedding
model counted about 1.16 times as many tokens on the sample corpus. And at
the default size nearly every sample article fits in one chunk; whether smaller chunks retrieve
better is measured in Step 11, not assumed.

## Ingestion: from chunks to a searchable index

```bash
rag-assistant ingest --dry-run   # the plan and a token count; sends and writes nothing
rag-assistant ingest             # chunk, embed what changed, update the index
rag-assistant ingest             # again: nothing to do
rag-assistant search "error DSK-4402 routing rule" --top-k 3
rag-assistant search "refund window" --filter region=eu,uk --filter status=current
```

A first run on the sample corpus, offline:

```text
Embeddings  : mock (hashing-v1, 512 values per vector)
Vector store: local (data/index/support-kb/default.jsonl), cosine similarity
Plan
  new       : 416 chunks to embed and add
  changed   : 0 chunks to embed again and replace
  unchanged : 0 chunks left as they are
  removed   : 0 chunks to delete from the index
  to embed  : 416 chunks, about 92,903 tokens (estimated), offline, no requests
Wrote data/processed/chunks.jsonl and data/processed/chunk_report.json.
Embedded 416 chunks offline.
Wrote 416 chunks, deleted 0.
Index now holds 416 chunks; the corpus has 416.
```

The second run ends with `Index is up to date: nothing embedded, nothing written.`

**How re-runs stay cheap.** Each stored chunk carries a fingerprint of its text, its metadata
and the embedding model. `ingest` reads the fingerprints from the index and compares:

| Chunk is | Meaning | What happens |
|----------|---------|--------------|
| new | not in the index | embedded and added |
| changed | same ID, different fingerprint: its metadata or the embedding model changed | embedded again and replaced |
| unchanged | same ID and fingerprint | nothing: no embedding call, no write |
| removed | in the index, no longer in the corpus | deleted |

A chunk's ID comes from its text, so an edited chunk appears as one removed and one new. The
index itself is the record of what was ingested; there is no state file to lose or to drift.
New chunks are written before stale ones are deleted, and work is saved batch by batch, so an
interrupted run continues where it stopped.

**Two interchangeable pairs.**

| | Offline (default) | Live |
|---|-------------------|------|
| Embeddings | `mock`: words and word pairs hashed into 512 values. Deterministic, no download. Matches on shared vocabulary, not on meaning | `pinecone`: `llama-text-embed-v2`, hosted by Pinecone, 1,024 values, same key as the index. Or `openai`: `text-embedding-3-small`, 1,536 values. Both batched, and retried with backoff on rate limits, timeouts and server errors |
| Vector store | `local`: one file under `data/index/`, exact cosine search | `pinecone`: index created on first write, its vector length and metric checked on every run |

Both stores apply the same filter rules. A filter is `field=value`, or `field=a,b` for any-of;
several filters must all match. Filterable fields: `doc_id`, `doc_type`, `product`, `region`,
`source`, `status`, `version`.

Scores are cosine similarity. The offline embedder's scores say how many words two texts
share, so they show that the pipeline works, not how well a real model retrieves.

### Going live

Needs one Pinecone API key; the free Starter plan is enough for the sample corpus. The key
goes in `.env` only.

```bash
cp .env.example .env    # add PINECONE_API_KEY; uncomment RAG_EMBEDDING__PROVIDER=pinecone
                        # and RAG_VECTOR_STORE__PROVIDER=pinecone
rag-assistant doctor            # key found for both?
rag-assistant ingest --dry-run  # what would be sent: chunk count and estimated tokens
rag-assistant ingest            # creates the index "support-kb" if needed, embeds, writes
rag-assistant ingest            # should report: nothing embedded, nothing written
rag-assistant search "how long do I have to ask for a refund" --filter region=eu
```

- The dry run reads the index's stored IDs to build its plan. It sends no document text and
  creates nothing.
- A live run prints the token count the provider reports next to the offline estimate. On
  the sample corpus Pinecone counted 107,694 tokens against an estimate of 92,903.
- Pinecone's free plan allows 5,000,000 embedding tokens a month per model and 250,000 a
  minute for stored text. The sample corpus is about 93,000 estimated tokens. A run that
  hits a limit waits and retries, then stops with a message.
- The providers switch independently. To use hosted embeddings with the local index, switch
  only the embedding provider and run `rag-assistant ingest --rebuild`: the local index was
  built for 512-value vectors and has to be recreated for 1,024.
- `--rebuild` empties the configured namespace and ingests everything again.
- A new Pinecone index is created in `vector_store.cloud` / `vector_store.region`
  (`aws` / `us-east-1` by default; the free plan was limited to that region when this was
  written).
- To use OpenAI embeddings instead, set `RAG_EMBEDDING__PROVIDER=openai` and add
  `OPENAI_API_KEY`. An index holds vectors of one length, so give it its own
  `vector_store.index_name`.

## Configuration

| What | Where | Committed? |
|------|-------|------------|
| Non-secret settings: chunk size, embedding batch size, index name, top-k, abstention threshold, filters, models, providers | [`config/settings.yaml`](config/settings.yaml) | yes |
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
example, keep the offline embedder while trying the Pinecone index, or the reverse.
`rag-assistant doctor` exits non-zero and names the missing variable if a selected provider has
no key. Ingestion and search use the embedding and vector-store providers today; the model and
tracing providers come into use in later steps.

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
│   ├── ingestion/           loaders, cleaning, section-aware chunking, incremental sync
│   ├── embeddings/          embedder interface: offline hashing, Pinecone-hosted, OpenAI
│   ├── vectorstores/        vector-store interface: local file, Pinecone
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
