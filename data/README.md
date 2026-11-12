# Data

| Path | Contents | In git? |
|------|----------|---------|
| `data/corpus/` | Synthetic sample knowledge base: 400+ support and policy documents for a fictional company (arrives in Step 2) | yes |
| `data/private/` | **Your own documents.** Create this folder yourself | **no, ignored** |
| `data/processed/` | Cleaned documents and chunks written by ingestion | no, regenerated |
| `data/index/` | Local vector index and ingestion state | no, regenerated |

## Rules

1. Only synthetic or appropriately licensed documents are committed to this repository.
2. Real documents go in `data/private/` and nowhere else. That path is in `.gitignore`, and a
   test fails if the ignore rule is removed.
3. Before committing, run `git status` and confirm nothing under `data/private/` is listed.

## Adding your own documents

The full walkthrough is written with the ingestion pipeline (Steps 2–4). The parts that are
already fixed:

- Put the files in `data/private/`.
- With the default offline providers, nothing leaves your machine.
- With live providers switched on, ingestion will send document text to OpenAI (to embed it and
  to answer questions) and store vectors with chunk metadata in your Pinecone index. Do not
  ingest anything you are not permitted to send to those services.
