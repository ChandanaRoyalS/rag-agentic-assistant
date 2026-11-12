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
