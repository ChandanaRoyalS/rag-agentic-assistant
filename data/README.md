# Data

| Path | Contents | In git? |
|------|----------|---------|
| `data/corpus/` | Synthetic sample knowledge base: 412 support and policy documents | yes |
| `data/private/` | **Your own documents.** Create this folder yourself | **no, ignored** |
| `data/processed/` | Cleaned documents and chunks written by ingestion | no, regenerated |
| `data/index/` | Local vector index and ingestion state | no, regenerated |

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
2. Before committing, run `git status` and confirm nothing under `data/private/` is listed.
3. Only commit documents that are synthetic or that you are licensed to publish.

What leaves your machine:

- With the default offline providers, nothing does.
- With live providers switched on, ingestion will send document text to OpenAI (to embed it and
  to answer questions) and store vectors with chunk metadata in your Pinecone index. Do not
  ingest anything you are not permitted to send to those services.

The commands for ingesting a folder arrive with the ingestion pipeline (Steps 3 and 4).
