# Technical decisions

Short records of choices that shape the project, newest last. Each says what was chosen, why,
and what was passed over.

## 1. Offline by default, live by configuration

Every pluggable component (embeddings, vector store, LLM, tracing) has an offline
implementation and a live one, selected per component in settings. The committed defaults are
all offline, and a test fails if that changes.

*Why:* anyone can clone and explore without accounts or cost, the test suite never needs
secrets, and switching one component at a time makes problems easy to isolate.

## 2. Settings and secrets are separate objects

`Settings` holds everything that is safe to print. `Secrets` holds API keys, wrapped so they
cannot be printed by accident, and is read only from the environment or `.env`.

*Why:* evaluation results will embed the settings that produced them. Keeping keys in a
different object makes that safe by construction instead of by remembering to redact.

## 3. Pydantic models with a small explicit loader

Layers (defaults, YAML, `.env`, environment, overrides) are merged by a small loader in
`config.py` and then validated by Pydantic. Unknown keys are errors at every level.

*Passed over:* `pydantic-settings`. It would work, but the loader here is a pure function of
its inputs, which keeps tests independent of the developer's shell, and every `RAG_*` variable
must match a known setting, so a typo is an error.

## 4. Dependencies are added by the step that uses them

`pyproject.toml` lists only what the code imports today. Each later step adds its libraries
after checking their current documentation.

*Why:* the specified tools move quickly (see the tool notes in `CHECKLIST.md`), so a version
chosen months before first use would be a guess. The declared minimum versions are tested, not
assumed: the suite is run against the lowest allowed versions as well as the locked ones.

## 5. Python 3.11–3.13

*Why:* all planned dependencies support this range, the red-team library planned for Step 13
currently requires Python below 3.14, and these are the versions the tests have run on.

## 6. uv lock file, with plain pip as a fallback

`uv.lock` pins exact versions for reproducible installs and CI. `make setup` uses uv when it is
installed and falls back to `venv` + `pip` otherwise, so uv is recommended but not required.

## 7. Tooling: Ruff, mypy (strict), pytest

Dev tools are pinned to a narrow version range because formatter and type-checker output
changes between minor versions, and `make check` should give everyone the same verdict.

## 8. The sample corpus is generated from a small model of a fictional company

A table of products, features, plans and regions drives 412 documents. The same number (a plan
limit, a refund window) therefore appears consistently in a how-to article, an FAQ, a reference
table and an error page, as it would in a real help center, and every fact is known exactly.

*Why:* evaluation needs ground truth. Because the generator knows what each document states, it
also writes a facts file that later steps turn into question sets. The corpus is committed so
it can be browsed, and a test fails if it ever differs from what the generator produces.

*Passed over:* writing documents with an LLM (not reproducible, and facts would have to be
extracted afterwards), and using a public dataset (licensing, and real names inside).

Choices such as file format are made by hashing the document ID, not by `random`, so output
cannot change between Python versions.

## 9. MIT license

A permissive license, the common choice for a portfolio project.

## 10. Loaders use only the standard library

Markdown, HTML and plain text are parsed by small parsers in `ingestion/loaders.py`, built on
`html.parser` and regular expressions.

*Why:* loading must work offline with nothing extra installed, and a support article needs
only a few constructs: headings, paragraphs, lists, tables, notes and code blocks. A test renders every
sample document in seven layouts and requires identical output from all of them.

*Passed over:* a document-parsing library such as Unstructured (heavy, and its output changes
between releases) and BeautifulSoup with a Markdown converter (two more dependencies for what
`html.parser` already does).

*Limits:* no PDF or Word files; nested lists are flattened; code blocks keep their lines but
lose indentation; merged table cells are not understood. Unsupported files are reported,
never silently dropped.

## 11. Chunks are whole sections, packed up to the size limit

Consecutive sections of a document go into one chunk while they fit. A section is split only
when it is longer than the limit on its own; overlap applies between the parts of such a
section. Each chunk lists the headings it contains.

*Why:* the first version made one chunk per section. On the sample corpus that gave 2,144
chunks with a median of 31 estimated tokens. Chunks that small ("Applies to", with three
bullet points) say little out of context, and the chunk-size setting had no effect because
almost no section reached it, which would have left Step 11 nothing to tune. Packing keeps
breaks on section boundaries and makes chunk size a real control: 2,187 chunks at size 60,
722 at 200, 416 at 400.

*Consequence:* at the default of 400 nearly every sample article is a single chunk. That is a
starting point to measure against, not a claim that it is best.

## 12. Token counts are estimated offline

`count_tokens` counts one token per six letters of a word, one per three digits and one per
punctuation mark.

*Why:* chunk sizes must not depend on a download. The usual tokenizer library fetches its
vocabulary on first use, which fails offline. The estimate is meant to err high, so that a
chunk sized with it stays under the same number of real tokens.

*Not yet verified:* the estimate has not been compared with the OpenAI tokenizer. Step 4 does
that with the token counts the embedding API reports. The report names the method
(`estimate-v1`) so a later change is visible.

## 13. Chunk IDs come from content, not position

A chunk ID is the document ID plus the first 12 hex digits of the SHA-256 of the text that
gets embedded (title and chunk text).

*Why:* Step 4 must be safe to re-run. With content-based IDs an unchanged chunk keeps its ID,
so it can be skipped, an edited chunk gets a new ID, and editing one section does not renumber
the rest of the document. Identical text repeated within one document gets a numeric suffix.
