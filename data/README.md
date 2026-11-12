# Data

| Path | Contents | In git? |
|------|----------|---------|
| `data/corpus/` | Synthetic sample knowledge base: 412 support and policy documents | yes |
| `data/private/` | **Your own documents.** Create this folder yourself | **no, ignored** |
| `data/processed/` | `chunks.jsonl` and `chunk_report.json`, written by `rag-assistant chunk` | no, regenerated |
| `data/index/` | Local vector index, written by `rag-assistant ingest` | no, regenerated |
| `data/fixtures/tickets.seed.json` | 20 synthetic support tickets the ticket store starts from | yes |
| `data/tickets/` | Working ticket store: the seed plus whatever the ticketing tools changed. `rag-assistant tickets reset` restores the seed | no, ignored |
| `data/traces/` | `agent.jsonl`: one line per question the agent handled, with the question, the answer, timings, tokens, tool calls and route. `rag-assistant traces clear` deletes it | no, ignored |

## The sample corpus

Everything in `data/corpus/` is synthetic. It describes **Calderwick**, a company that does not
exist, and was produced by the generator in `src/rag_assistant/corpus/`. No text was copied
from a real help center. It is released under the same MIT license as the code.

| File | What it is |
|------|------------|
| `docs/<type>/<id>.md`, `.html`, `.txt` | The documents |
| `manifest.jsonl` | One line per document: ID, title, type, product, region, status, version, dates, format, path, checksum |
| `facts.jsonl` | 609 question–answer pairs, each with the document and section that states it |

| Document type | Count | Examples |
|---------------|-------|----------|
| How-to | 100 | Create a routing rule; set up single sign-on |
| Troubleshooting | 100 | One article per error code; sign-in, billing and import problems |
| Policy | 62 | Refunds, SLA, support, security, billing, per region |
| FAQ | 60 | Per feature and per region |
| Release note | 60 | Twelve monthly releases per product |
| Reference | 30 | Limits by plan, error codes, API rate limits, pricing |

It is built to be hard in the ways real knowledge bases are:

- **Three formats with realistic noise.** HTML pages carry navigation, scripts, a cookie
  banner and a footer. Markdown comes with or without front matter and in two heading styles.
  Plain text is hard-wrapped with page headers. Some files use curly quotes and non-breaking
  spaces.
- **Regional variants.** Each policy exists for four regions with different terms, so a
  question such as "how long do I have to ask for a refund?" has four correct answers.
- **Superseded versions.** 14 policies also exist as an archived 2025 version that contradicts
  the current one. `status` in the manifest tells them apart.
- **Repetition.** The same fact appears in a how-to article, an FAQ and a reference table.

Contact details cannot reach anyone: every address uses the reserved `.example` domain and
every phone number is in the 555-01xx range reserved for fiction. A test enforces this.

### The seed tickets

`data/fixtures/tickets.seed.json` holds 20 tickets written for the same fictional company:
customers at made-up organizations asking about the products, limits and error codes the
corpus documents. Requester addresses use the reserved `.example` domain and a test enforces
it. One ticket, TCK-1012, deliberately contains text that tries to give the assistant
instructions; it is there for the guardrail and red-team steps.

The file is edited by hand. Keep it synthetic: do not paste real tickets into it. To try the
tools on your own tickets, point `paths.tickets_seed` at a file outside the repository or
under `data/private/`.

### Regenerate or verify

```bash
rag-assistant corpus generate           # rewrite data/corpus/ (deterministic)
rag-assistant corpus generate --check   # change nothing; exit 1 if anything differs
```

Do not edit corpus files by hand. Change the generator and regenerate; a test fails if the
committed files and the generator disagree.

## Adding your own documents

1. Create `data/private/` and put your files there. That path is in `.gitignore`, and a test
   fails if the ignore rule is removed.
2. Chunk them:

   ```bash
   rag-assistant chunk --source data/private --dry-run   # what would be ingested, and what not
   rag-assistant chunk --source data/private             # write data/processed/
   ```

   Then build a searchable index from them. Give your documents their own index name so they
   do not replace the sample corpus in the default one:

   ```bash
   export RAG_VECTOR_STORE__INDEX_NAME=my-docs
   rag-assistant ingest --source data/private --dry-run  # the plan; sends and writes nothing
   rag-assistant ingest --source data/private
   rag-assistant search "a question about your documents"
   ```

   `ingest` makes the index match the folder it is given: chunks from any other folder that are
   in the same index and namespace are removed.

3. Before committing, run `git status` and confirm nothing under `data/private/` or
   `data/processed/` is listed. Both are git-ignored, because chunks contain your documents'
   text.
4. Only commit documents that are synthetic or that you are licensed to publish.

How a folder of your own is read:

- **Supported files:** `.md`, `.markdown`, `.html`, `.htm` and `.txt`, in UTF-8, in the folder
  and its subfolders. Hidden files and folders are ignored. Anything else, such as a PDF or a
  Word file, is listed under "Skipped" with the reason and is not ingested; convert it to one
  of the supported formats first.
- **Document ID:** the path inside the folder, lower-cased with punctuation turned into
  hyphens. `Team Handbook/Leave Policy.md` becomes `team-handbook-leave-policy`.
- **Title:** the first top-level heading in the file, or the file name when there is none.
- **Other metadata:** without a manifest, `doc_type` is `document`, `region` is `global` and
  `status` is `current`. To set them, add a `manifest.jsonl` to the folder in the same shape as
  `data/corpus/manifest.jsonl`: one JSON object per line with `doc_id` and `path` (relative to
  the folder), and any of `title`, `doc_type`, `product`, `region`, `status`, `version`,
  `effective`, `updated`. With a manifest, only the files it lists are ingested.
- **Page furniture of your own:** if your files repeat a line that is not content, such as
  "Internal use only", add a regular expression for it to `ingestion.boilerplate_patterns` in
  `config/settings.yaml`.

What leaves your machine:

- Loading, cleaning and chunking never use the network.
- With the default offline providers, `ingest` and `search` do not use it either. Vectors,
  chunk text and metadata stay in `data/index/`, which is git-ignored.
- With `embedding.provider: pinecone` (or `openai`), `ingest` sends each new or changed
  chunk's text, with its document title, to that service to be embedded. `search` sends the
  query.
- With `vector_store.provider: pinecone`, `ingest` stores each chunk in your Pinecone index:
  its vector, its full text, and its metadata (document ID, title, source path, section
  headings, type, region, status, version, dates).
- With `llm.provider: anthropic`, each `ask` sends the question and the full text of the
  retrieved chunks, with their titles and section headings, to the Claude API.
- `ingest --dry-run` sends no document text to any service.

Do not ingest anything you are not permitted to send to those services.
