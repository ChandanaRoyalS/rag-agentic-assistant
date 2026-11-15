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
vocabulary on first use, which fails offline.

*Measured:* the estimate runs low. On the sample corpus Pinecone's `llama-text-embed-v2`
counted 107,694 tokens where the estimate was 92,903, a ratio of 0.86 (2026-11-11). The first
version of this note said the estimate was meant to err high; the measurement showed
otherwise. Chunk sizes therefore mean "estimated tokens": a chunk of 400 is about 460 tokens
for that model, far below its limit of 2,048 per input. The report names the method
(`estimate-v1`) so a later change is visible.

*Not changed:* recalibrating the estimate would move every chunk boundary and every chunk ID
for a difference that no limit depends on.

## 13. Chunk IDs come from content, not position

A chunk ID is the document ID plus the first 12 hex digits of the SHA-256 of the text that
gets embedded (title and chunk text).

*Why:* Step 4 must be safe to re-run. With content-based IDs an unchanged chunk keeps its ID,
so it can be skipped, an edited chunk gets a new ID, and editing one section does not renumber
the rest of the document. Identical text repeated within one document gets a numeric suffix.

## 14. The index is the record of what was ingested

Each stored chunk carries a fingerprint: a hash of its text, its metadata and the embedding
model's name and vector length. `ingest` reads the IDs and fingerprints from the vector store
and compares them with the current chunks to decide what to embed, replace and delete.

*Why:* a separate state file can be lost, or can disagree with the index after a failed run or
a run from another machine. Asking the index is always right, and it makes an interrupted run
resumable for free.

*Cost:* each run lists the stored IDs and fetches their fingerprints. For Pinecone that is one
list request per 100 chunks and one fetch per 1,000.

*Passed over:* an embedding cache keyed by content. It would save re-embedding a chunk whose
metadata alone changed, at the price of another store to keep correct. Worth adding only if
that case turns out to be common.

## 15. Pinecone through its current document API

`pinecone` 10 (API version 2026-07) creates indexes with a schema of named fields and serves
them through `index.documents`. This project declares one `dense_vector` field, `embedding`,
with the cosine metric, and stores chunk metadata as ordinary document fields.

*Why:* it is the documented path for a new index. The older `index.upsert` / `index.query`
calls serve indexes created under earlier API versions, and the create-time `dimension=` and
`metric=` arguments are deprecated.

*Consequences:* search asks for every stored field (`include_fields=["*"]`), which also
returns the vector; that is simple and certain to include the metadata, and can be narrowed
once the live behavior has been observed. Filters are limited to seven single-valued text
fields, so that "equals" and "any of" mean exactly the same in both stores.

*Verified against the service* on 2026-11-11: undeclared metadata fields are stored, returned
and filterable. See the progress log in `CHECKLIST.md`.

## 16. The local store is one file, searched exactly

Records live in one JSON Lines file with vectors as base64-encoded 32-bit floats, rewritten
atomically on each change, and searched with a single matrix product (NumPy).

*Why:* thousands of chunks do not need an approximate index, exact search makes results
reproducible, and one file is easy to inspect, delete and reason about.

*Passed over:* FAISS and Chroma. Both are heavier than this needs, and the hosted option here
is Pinecone.

## 17. The offline embedder hashes words

`mock` embeddings hash each word and adjacent word pair into one of 512 buckets.

*Why:* it is deterministic on every platform, needs no model download, and gives sensible
rankings for demos and tests because support questions tend to reuse the words of their
answers. It is a stand-in, and its scores are never reported as retrieval quality.

*Passed over:* a small local sentence-embedding model. Better rankings, but a large download
and a heavy dependency for a path whose job is to prove the plumbing.

## 18. Retries for embeddings are handled here, not by the SDK

The OpenAI client is created with `max_retries=0`, and the embedder retries rate limits,
timeouts, connection errors and server errors itself: exponential backoff with jitter, capped
at 60 seconds, honoring `Retry-After`. A rejected key, an exhausted quota and a bad request are
not retried.

*Why:* the attempts are counted and reported, the behavior is tested with real SDK exceptions,
and an account without credit fails at once with a clear message instead of after a minute of
waiting.

## 19. Service SDKs are ordinary dependencies, imported only when used

`openai`, `pinecone` and `numpy` are installed by `make setup`. The two service SDKs are
imported inside the functions that need them.

*Why:* one install command gives a working project either way, and the offline path never
loads a service SDK. The tests still exercise both SDKs for real, against local simulators in
`tests/simulators.py`, which is how the request shapes and error handling are checked without
accounts.

## 20. Claude for answers, Pinecone-hosted embeddings

The specification named GPT-4o mini and OpenAI `text-embedding-3-small`. The maintainer chose
Claude Haiku 5.5 and Pinecone's hosted `llama-text-embed-v2` instead (2026-11-11).

*Why:* one paid account (the Claude API) and one free one (Pinecone) cover the whole project,
and the answer model is no longer one that is scheduled for shutdown.

*How it fits:* embedders and, from Step 5, answer models sit behind small interfaces, so the
switch is a provider setting. The hosted embedder goes through Pinecone's Inference API and
returns vectors like any other embedder, which keeps the local store usable with it and keeps
the incremental-ingest logic unchanged. Stored text is embedded as `passage` and questions as
`query`, as the model requires.

*Passed over:* Pinecone's integrated embedding, where the index embeds text itself on write.
It would tie the pipeline to Pinecone and bypass the embedder interface, the local store and
the fingerprint that records which model produced each vector.

*Cost of the change:* results will not be comparable with numbers published for the original
models, and anything that describes this project elsewhere has to name the new ones.

## 21. An answer is shown only if its citations check out

The model is told to end each sentence with the number of the source behind it. Before
anything is shown, every number is checked against the chunks retrieved for that question,
and at least one citation is required. A reply that fails gets a fixed message instead; its
text is kept in the result for inspection but never presented as the answer.

*Why:* a citation that points nowhere is worse than no answer, because it looks verified.
Checking is cheap and exact, so it runs on every answer rather than only in evaluation.

*What it does not do:* it does not check that the cited chunk supports the sentence. That
needs a judge, and is measured in Step 11.

*Passed over:* asking the model again when a reply fails the check. Retries belong to the
agent's retry budget in Step 7, where they are counted and capped.

## 22. Two ways to abstain

Before the model: if nothing was retrieved or the best similarity score is below a threshold,
no model call is made. After the model: the prompt tells it to reply `INSUFFICIENT_CONTEXT`
when the sources do not contain the answer, and that reply becomes the same fixed message.

*Why both:* the score check is free and stops clearly off-topic questions; it cannot tell
"related but does not answer the question" from "answers it", which the model can.

The threshold default depends on the embedding provider, because similarity scores from
different models are not on one scale. The defaults were starting values; Pinecone's has
since been set from measurements (decision 68).

## 23. Current documents only, unless asked

Retrieval filters to `status=current` by default; `--all-versions` lifts it.

*Why:* in the first live search, the archived 2025 refund policy ranked above the current
one. An assistant that quotes a superseded rule as today's is wrong in the way that matters
most for support.

## 24. Prompts are numbered files of chat messages

`prompts/answer.v1.yaml` is a list of messages: the system prompt, two worked examples as
user and assistant turns, and a final user turn with `{{sources}}` and `{{question}}`.

*Why:* a result can name the exact prompt that produced it, a new idea becomes a new file
that can be compared with the old one, and the layout is what Step 10's Promptfoo
evaluation needs. Source text and the question are HTML-escaped when inserted, so neither
can close a tag and pose as part of the prompt; proper guardrails come in Step 12.

## 25. Claude without sampling parameters

Claude Haiku 5.5 rejects non-default `temperature`, `top_p` and `top_k`, so none is sent.

*Consequence:* answers cannot be made identical from run to run with temperature 0.
Evaluations in later steps report what a run measured and, where it matters, repeat runs
rather than assuming one is representative. Thinking tokens count toward the output limit,
so the limit defaults to 2,000 for answers of a few sentences.

## 26. The offline answer model quotes sentences

It scores each statement in the sources by the words it shares with the question, counting
the heading it sits under, and returns the best one with its source number.

*Why:* the whole answer path, including citation checking and abstention, can then run and
be tested with no key. *It is a stand-in:* it cannot combine facts, compare regions or
notice that a sentence does not answer the question, and nothing it produces is reported as
answer quality.


## 27. The current MCP SDK, not the line the LangChain adapter needs

The servers use `mcp` 2.3: `MCPServer` for the servers and `Client` for talking to them.

*Why:* 2.x is the SDK's current major version and implements the current protocol
(2026-07-28) while still serving clients that open with the previous one (2025-11-25). The
1.x line only receives critical fixes. *Cost:* `langchain-mcp-adapters` 0.3.2 requires
`mcp<2`, so it cannot be installed alongside. The agent in Step 7 needs to turn MCP tools
into tools a LangGraph agent can call; that is a list of names, descriptions and JSON
schemas, and a function that calls the tool, which is small enough to write here.
*Passed over:* pinning `mcp` 1.30 for the adapter's sake, which would build new servers on
the version being retired.

## 28. Write tools are marked with the protocol's own annotations

Each tool carries `readOnlyHint`; write tools also say whether they only add
(`destructiveHint: false`, `create_ticket`) or change what exists (`update_ticket`).

*Why:* any MCP client can read these fields; a private marker would be visible to this
project's agent only. *How they are read:* a tool counts as a read only when its server says
`readOnlyHint: true`. No annotations, or a missing hint, means write, so a tool nobody
classified is held for approval and not waved through. *Limit:* annotations are a server
describing itself. They are trustworthy here because both servers are this project's own;
a client connecting to someone else's server should not rely on them alone.

## 29. A tool call with an argument the tool does not have is refused

The SDK validates the arguments a tool declares and drops any others without a word. A small
middleware refuses such a call and names the arguments the tool accepts.

*Why:* with the default, `update_ticket` called with `{"priorty": "urgent"}` would succeed
and change nothing, and a model would report the ticket as escalated.

## 30. Tickets live in one local JSON file, seeded from a fixture

`data/fixtures/tickets.seed.json` (20 synthetic tickets, committed) is copied to
`data/tickets/tickets.json` (git-ignored) on first use. Every change rewrites the working
file in one step; `rag-assistant tickets reset` goes back to the seed.

*Why:* the write path needs something real to change, tests need to compare the file before
and after, and nobody should need an account with a help-desk product to run the demo.
*Rules the store enforces, because a tool that accepts anything proves nothing:* status moves
follow a table and a closed ticket is final; an update that changes nothing is an error;
every changed field is logged with its old value; a request ID makes `create_ticket` safe to
retry. *Limits:* no coordination between two processes writing at once, and no
authentication.

## 31. The knowledge-base server returns passages, not answers

`search_knowledge_base` returns ranked passages with scores, IDs and a `confident` flag set
from the same threshold `ask` abstains at. It does not call a model.

*Why:* the agent in Step 7 is the one that reasons. A tool that answered would put a model
call inside a model's tool call, hide the sources from the citation check, and make the
server need a Claude key. `get_document` looks its ID up in the corpus manifest and never
builds a file path from it.

## 32. A server must be told, or find, which project it serves

`mcp serve` exits with an error when there is no `config/settings.yaml` at or above the
working directory, and accepts `--project <folder>`.

*Why:* desktop clients start a server from a directory of their own. Falling back to
built-in defaults there would serve an empty ticket store created wherever the server
happened to start, with nothing to say why the tickets are missing.

## 33. The agent's graph is written out, not taken from a prebuilt agent

Five nodes and their conditional edges are declared in `agent/graph.py` with LangGraph's
`StateGraph`. LangGraph's prebuilt ReAct agent is not used.

*Why:* the requirements are about the parts a prebuilt agent hides: which route a request
took, how many failures are allowed, what happens when they run out, and what is checked
before a reply is shown. Written out, each of those is a node or an edge that can be tested,
drawn and traced by name.

## 34. Retrieval and other tool calls are separate nodes

Both go through MCP, but calls to the knowledge-base server run in `retrieve` and all other
calls in `tools`. One model turn can ask for both; `retrieve` runs first.

*Why:* retrieval has work of its own. Passages are numbered, the numbers must stay stable
across several searches in one run, and they are what the final check validates citations
against. Keeping it in its own node also makes "did this request use the knowledge base"
visible in the path and in traces.

## 35. A small adapter between MCP and the agent, and ChatAnthropic for Claude

`agent/tools.py` lists the servers' tools and calls them through the MCP SDK's client; the
tool definitions go to the model as name, description and JSON schema, unchanged. Claude is
called through `langchain-anthropic`'s `ChatAnthropic`.

*Why an adapter of our own:* `langchain-mcp-adapters` requires `mcp<2` (decision 27). The
adapter is under 150 lines, and writing it keeps one thing in our hands that matters here:
whether a tool reads or writes travels with the tool. *Why ChatAnthropic:* LangSmith traces
LangChain model calls without extra code, which Step 9 needs; and it was checked to send
what Claude Haiku 5.5 requires (decision 25): no sampling parameters, and thinking blocks
returned with tool results. *Limit:* each tool call opens and closes a connection. Inside
the agent's process that costs almost nothing; with `agent.mcp_transport: stdio` it starts
a program per call, which is slow and is there to show the servers work as separate
programs, not for speed.

## 36. Three kinds of failure share one retry budget

A tool call that returns an error, a model call that fails, and a final reply that fails
its check each add one to `retries`. Past `agent.max_retries` the run goes to the fallback.
`agent.max_steps` separately caps model turns.

*Why one budget:* the question a limit answers is "how much trouble before we stop", and a
run that fails once in each of three ways is in as much trouble as one that fails three
times the same way. *Not counted:* a write tool being refused, which is the system working
as intended. *Not retried at all:* a model error that cannot pass, such as a rejected key.
A tool error is shown to the model, which can correct its call; that is the retry.

## 37. The fallback is fixed text, with no model call

When a run cannot be completed, `fallback` writes one of four fixed messages (nothing found,
too many failures, too many steps, model unavailable) followed by the support address from
`agent.escalation_contact`.

*Why:* the fallback runs exactly when something has gone wrong, often with the model itself.
Text that does not depend on a model is the only reply that is safe in all of those cases,
and it can be tested word for word. *For now* it points to a support address; once Step 8
adds approval for write actions, the agent will be able to open the ticket itself.

## 38. Write tools are offered to the model but refused in the graph, until Step 8

The model sees all six tools. A call to `create_ticket` or `update_ticket` is not run; the
model reads "not done, this needs a person's approval" and tells the user.

*Why offer them at all:* hiding them would make the model say it has no way to open a
ticket, which Step 8 would then have to undo in the prompt and the tests. This way the
routing, the refusal and the store-is-untouched test are already in place, and Step 8
replaces one branch (refuse) with another (pause and ask).

## 39. An offline rule set stands in for the agent's model

With `llm.provider: mock` the agent is driven by `rules-v1`: a ticket ID means a ticket
lookup, the word "ticket" a ticket search, a greeting a direct reply, anything else a
knowledge-base search; replies are assembled from the tool result.

*Why:* every route, the fallback and the command line can then be run and demonstrated with
no key. *It is a stand-in:* it matches words, not meaning, and its results are never
reported as a measure of how well the agent chooses tools or answers.

## 40. Approval is a node of its own, before anything in the turn runs

A model turn that includes a write goes to `approval`, which pauses with LangGraph's
`interrupt`. Only after it is resumed do `retrieve` and `tools` run that turn's calls.

*Why a separate node:* on resume LangGraph runs the interrupted node again from its first
line. Had the pause been inside `tools`, any read call made before it in the same turn would
run twice. `approval` does nothing before it pauses, so running it twice is harmless.
*Why before everything:* a person deciding on a change should see the turn before any of it
has happened, and "nothing ran while it waited" is a claim a test can check.
*Decision 38 ends here:* the refusal it described is now this pause.

## 41. Only an explicit yes lets a write run, and it covers one call

Decisions are stored in the state by tool-call ID. `tools` runs a write only if the decision
for that ID is approve or edit. No entry, an unknown action, an edit without arguments, a
decision addressed to another call, and resuming with something that is not a set of
decisions are all rejections. At the prompt the default answer is reject.

*Why by call ID:* an approval then cannot leak to a different call, in the same turn or a
later one. *Why check again in `tools`:* the graph routes every write through `approval`,
but the node that performs the write should not depend on the routing being right. A test
alters a saved state to step past `approval` and confirms the write still does not run.

## 42. A rejection is a result the model reads, not a failure

A declined call comes back as a successful tool result saying it was not done, with the
person's reason, and asking the model not to try again unless asked. It does not count
toward `agent.max_retries`.

*Why:* the person said no; the system worked. Counting it as a failure would send a run to
the fallback for behaving correctly. *Edit* is reported the same way: the result starts
with the arguments the call actually ran with, so the model's reply describes what happened
and not what it had asked for.

## 43. The checkpointer is in memory

The graph is compiled with LangGraph's `InMemorySaver`. Conversations and pauses are kept
per thread ID for as long as the program runs.

*Why:* the pause-and-resume mechanism is the same with any checkpointer, and the command
line asks and resumes within one process, so nothing here needs the state to outlive it.
*Limit, stated in the README:* closing the program during a pause loses the conversation.
A durable saver (SQLite, Postgres) is a different argument to the same `compile` call and
would be the first change for a deployment where approval arrives later or from someone
else.

## 44. Per-question keys are reset; the conversation's are kept

`messages`, `sources` and `decisions` grow for the life of a conversation. `tool_log`,
`path`, `steps`, `retries` and the outcome keys describe the current question and are reset
when the next one starts.

*Why:* limits and checks are about one question. A conversation's tenth question should
get its full retry budget, and "this question retrieved passages, so its answer must cite"
must not fire because the first question did. Passage numbers stay stable across the
conversation so a later answer can cite a passage found earlier.


## 45. A local trace is always written; LangSmith is added to it, not required for it

Every question the agent handles appends one JSON line to `data/traces/agent.jsonl`: time
per node, tokens per model turn, each tool call with its result, the route, and the path
through the graph. `rag-assistant traces summary` adds them up. LangSmith, when switched on,
receives the same runs in more detail.

*Why:* the four signals the project promises (latency, token use, tool-call failures,
routing) should not depend on an account, and a test suite that runs offline has to be able
to check them. The local file is also the only record that shows a paused question as one
thing, with the time spent waiting kept apart from the time spent working.
*Limit:* it is a flat file read whole. Fine for a demo's worth of questions, not a store for
production traffic.

## 46. Node timing comes from a wrapper around each node, not from tracing callbacks

Each graph node is wrapped in a function that times it, notes whether it finished, paused or
raised, reads the token counts off the model's reply, and reports to the runner.

*Why:* the numbers are then the same whether LangSmith is on or off, and they do not depend
on a callback interface that changes between LangChain versions. The wrapper also sees a
pause as what it is: LangGraph stops a node by raising and runs it again from the top on
resume, so the tracing callbacks record an `approval` run that ended by raising
`GraphInterrupt` (LangSmith shows it as "interrupted") and later a second one. The wrapper
records "paused", then "ok".

## 47. This project's settings decide whether anything is sent, not the environment

`tracing.provider: langsmith` plus `LANGSMITH_API_KEY` switches LangSmith on. With
`tracing.provider: none`, the agent's runs execute inside a context that switches LangSmith
tracing off, even if `LANGSMITH_TRACING=true` is set in the shell.

*Why:* LangChain traces on its own whenever that variable is set. Someone who has it in
their shell profile for another project would send this one's questions and documents to
LangSmith without having asked for it here. One setting, visible in `config show` and
`doctor`, is the whole answer to "is this being sent?". A test runs the agent in a fresh
process with the variable set and checks that nothing arrives, and that a run outside the
agent in the same environment does.

## 48. One top run per stretch of work, opened by the runner; a pause makes two

The runner opens a run named `support-agent` around each call into the graph. The graph run,
the nodes, the model calls and the tool calls nest under it. The route and the outcome are
added to it as tags and metadata just before it closes. A question that pauses for approval
is two traces: one ending at the pause, one starting at the answer, joined by `thread_id`
and `question_id`.

*Why:* the route is only known when the question is finished, and tags have to be on a run
before it is closed to be sent with it. A run the runner owns can be tagged at the right
moment; the graph's own run cannot. Splitting at the pause keeps a person's thinking time
out of every latency figure in LangSmith.
*Considered:* making the graph's run the top one and updating its tags afterwards. The nodes
would then be direct children of the top run, which is what LangSmith's "Run Types" chart
draws. It needs a second update to a run that has already been closed, and whether LangSmith
applies that could not be checked without the service. Per-node figures come from the local
summary and from filtering runs by name instead.

## 49. Each tool call is its own run of type "tool", marked failed when the tool fails

A tool that returns an error does not raise: the error text goes back to the model as an
observation. So inside the `tools` and `retrieve` nodes each call is wrapped in its own run,
closed with an error when the result was one.

*Why:* without this, LangSmith would show a `tools` node that succeeded, and a failed call
could only be found by reading outputs. As a run of type `tool` with an error status it is
counted in the dashboard's tool charts and found with one filter. A declined change is
closed without an error and carries `approval: rejected`, for the same reason it is not
counted as a failure in the agent (decision 42).

## 50. A settings fingerprint identifies the configuration behind a result

Twelve hex characters of a hash over the ingestion, embedding, vector-store, retrieval,
model and agent settings, plus the values that empty settings resolve to (the embedding
model, the answer model, the abstention threshold). It is on every local trace and, as a
tag, on every LangSmith run.

*Why:* "which chunk size and top-k produced this?" has to be answerable from a trace months
later, and Step 11 compares runs across exactly those settings. Paths, the log level and the
tracing settings are left out because they do not change what the assistant does; including
them would make identical configurations look different.
*Limit:* the fingerprint says two runs had the same settings. It does not say the index
held the same documents, or that the prompt file's text was unchanged under the same version
number.

## 51. A tracing failure never costs the answer, and is not retried all session

Sending happens after the answer exists. If LangSmith refuses the key, cannot be reached or
rate-limits, the answer is returned, one line says the trace was not sent and why, and the
local trace records it. After a failure, the rest of that session does not try again.

*Why:* tracing is there to observe the assistant, not to be a way for it to fail. The
LangSmith client retries before giving up (about 12 seconds against an address that refuses
connections), which one question can pay; a chat where every reply waits that long cannot.
*Cost:* a single transient failure switches LangSmith off until the program is started
again. The local trace is unaffected, and its summary counts what was and was not sent.

## 52. Text can be kept out of LangSmith with one setting

`tracing.send_content: false` builds the LangSmith client so that it strips the inputs and
outputs of every run before sending. The client's own options stop there, so a small subclass
also replaces each run's error message with a fixed text and reduces its events to a name and
a time. Error messages matter: a failed tool's message can quote ticket data, and the error
LangGraph raises to pause a node repeats the arguments of the call waiting for approval.

*Why:* traces contain the questions, the retrieved passages and ticket text. With the sample
corpus that is harmless; with someone's own documents it is a decision they should be able
to make without giving up timings, token counts and routing. Hiding at the client covers
runs created by LangChain and LangGraph as well as this project's own. Tests search
everything sent for the question, the passages, the ticket ID and the pending call's
arguments.
*Limit:* tags, metadata and run names are still sent. This project puts no user text in
them, but the thread ID is there, so a caller who passes a meaningful thread ID is sending
it.

## 53. Traces are addressed to a named project

Runs are sent to the project named by `tracing.project`, which LangSmith creates on first
use.

*Why:* LangSmith is introducing workspaces organised around agents, which on 2026-11-12 was
a beta switched on per organisation by LangChain. Addressing a project by name works on
every account today and is what the SDK documents.

## 54. Promptfoo compares the pipeline under each prompt version, not prompt texts

In Promptfoo's configuration each *provider* is this project's answer pipeline with one
version of the answer prompt, and the single Promptfoo *prompt* is the question itself.

*Why:* the usual arrangement, prompt files as Promptfoo prompts sent straight to a model,
would evaluate a different system: no retrieval, no abstention threshold, no citation check.
The prompt's sources are only known after retrieval, so the prompt cannot be rendered outside
the pipeline anyway. With the pipeline as the provider, what is measured is what
`rag-assistant ask` does.
*Cost:* Promptfoo's viewer shows the versions as provider columns, and the prompt text is
read from the files in `prompts/`, not from the viewer.

## 55. The Step 10 checks are string and metadata tests; no model grades the answers

Format, citation presence, citation support and correctness are decided by code in
`rag_assistant.evals.checks`.

*Why:* the comparison between two prompt versions should not move because a judge model
answered differently the second time, and an 80-query run should cost what 160 answers cost.
The corpus makes this possible: its facts have short exact answers.
*Cost:* a paraphrase ("two weeks" for "14 days") fails, and an answer that states the right
value next to a wrong one passes. Both are stated in `evals/README.md`. Model-judged
faithfulness and relevancy are Step 11's job (RAGAS, with Claude as the judge).

## 56. A citation "supports" a fact when the cited passage states it, from the right region

`citation_support` passes when, for each expected fact, at least one cited passage contains
the value, and comes from the fact's region when it has one.

*Why:* the pipeline's own check only confirms a cited passage was retrieved, and the first
live run showed a citation that pointed at an on-topic passage which did not contain the
claim. Requiring a particular document would be too strict here: the same fact is stated by
a policy, an FAQ and a reference page. Requiring the region is what makes "14 days, citing
the US policy" fail for a question about the EU, where both regions happen to say 14.

## 57. The query set is built from the corpus's fact list, with a fixed seed

`evals/datasets/prompt_queries.yaml` is generated by `rag_assistant.evals.query_set` and
committed; a test rebuilds it and compares. Only the 14 unanswerable questions are written by
hand.

*Why:* every expected answer is then tied to the document and section that states it, and a
test can check that the document really does. A hand-written set of 80 would drift from the
corpus the first time the generator changed.
*Cost:* the questions are in the generator's phrasing, which is plainer and more uniform
than what customers type. The set measures whether the prompt handles regions, versions,
two-part questions and missing answers; it does not measure robustness to messy wording.

## 58. Promptfoo is pinned, fetched with npx, and kept inside the project

`rag-assistant eval prompts` runs `npx promptfoo@0.125.1` with its history directory set to
`.promptfoo/` in the project, its telemetry, update check and sharing switched off, its cache
off, and its "fail on any failing test" exit code disabled.

*Why:* a pinned version keeps the output format this project parses; `npx` avoids adding a
Node.js package manifest and lock file to a Python project for one tool. Keeping its files in
the project means nothing is written to the home directory and a run can be deleted with the
checkout. Failing queries are the measurement, so they must not look like a failed command.
*Cost:* the packages Promptfoo itself depends on are not pinned.

## 59. This project writes its own result files; Promptfoo's raw output is not committed

Each run produces a JSON file and a Markdown report under `evals/results/promptfoo/`, named by
time and mode. Results of runs on offline stand-ins are git-ignored.

*Why:* Promptfoo's output for 160 answers is about 2 MB, mostly repeated passage text, and
does not record the commit, the models or the settings. The project's file keeps one compact
row per query (the answer, what was cited and retrieved by ID, each check with its reason)
and the metadata the results policy asks for. Ignoring mock results makes it hard to commit
a harness check as if it were a measurement.

## 60. Version 1 of the answer prompt stays the default after the comparison

`llm.prompt_version` remains `v1`. `answer.v2.yaml` stays in the repository as the second
arm of the comparison.

*Why:* over two live runs version 2 passed 152 of 160 queries and version 1 passed 150, a gap
smaller than version 1's own movement between runs, with identical correctness and citation
support. That is no evidence of an improvement, and version 2 sends about 17% more input
tokens with every question. Changing the default on that basis would be changing it on
noise.
*What would change this:* a difference that repeats across several runs, or a different set
of queries on which the versions separate.

## 61. RAGAS runs in an environment of its own, fed by a file

`make setup-ragas` creates `.venv-ragas` from `evals/ragas/requirements.txt`. The project
writes the samples (question, answer, retrieved passages, reference) to a file, starts
`evals/ragas/score.py` with that environment's interpreter, and reads the scores back.

*Why:* `ragas` 0.4.3, the current release, depends on `instructor`, which needs an `openai`
package older than the one this project uses; the resolver cannot satisfy both. The choices
were to hold the whole project back to fit a library last released in January 2026, to drop
RAGAS, or to keep them apart. The specification names RAGAS, and a file between two
processes is a boundary that is easy to inspect and to test.
*Cost:* a second environment of about 600 MB; the scorer cannot import the project, so the
few helpers it needs are written again there; and the tests that run the real RAGAS only run
where that environment exists. `langchain-community` is pinned at 0.4.1 in it because RAGAS
0.4.3 fails to import with 0.4.2.

## 62. The judge is a small class over the `anthropic` SDK

`score.py` gives RAGAS its own subclass of RAGAS's base model class, which calls
`messages.create` and returns the text.

*Why:* RAGAS asks its model wrappers for a temperature, and this model refuses any sampling
parameter. RAGAS's LangChain wrapper is also marked deprecated in 0.4. A class of thirty
lines sends exactly what the Claude API accepts, counts the tokens the API reports, and can
tell a failure worth retrying (rate limit, timeout) from one that is not (a refused key, no
credit, an unknown model). The second kind stops the run with a message. Left to RAGAS's
defaults it would be retried and then recorded as 1,650 missing scores.
*Detail that mattered:* RAGAS starts a new event loop for each evaluation, and an async
client's connections belong to the loop that opened them, so each evaluation gets a client of
its own. A test counts the requests Claude's stand-in receives to keep it that way.

## 63. The reference answer is a sentence of the document; the 150 pairs are kept apart

Each question-answer pair is a fact from the corpus's fact list. Its reference answer is the
sentence of the source document that states the fact. No fact appears in both this set and
the 80 prompt-evaluation queries, and every question has exactly one current document that
answers it.

*Why:* RAGAS's context metrics compare the retrieved passages with a reference; a reference
in the corpus's own words makes "is the reference supported by what was retrieved" a fair
question. Keeping the sets apart gives one set the prompts were never tuned on. One document
per question lets "the right document was retrieved" be counted without a judge, as a check
on the judged numbers.
*Cost:* a single-sentence reference makes context recall nearly the same thing as that
count, and the questions keep the generator's uniform wording.

## 64. A refusal is counted, not averaged in

Faithfulness and answer relevancy are averaged over answered questions; context precision
and recall over all questions; the number of refusals is reported next to them.

*Why:* a refusal contains no statements, so RAGAS returns no faithfulness for it, and scoring
its relevancy as zero would mix "answers badly" with "does not answer". Reporting the two
separately keeps both visible. Because all 150 questions are answerable, every refusal is a
failure, and a configuration that answers fewer of them cannot hide that in an average.

## 65. A sweep indexes other chunk sizes in namespaces of their own

A configuration whose chunk size differs from the project's is indexed in
`eval-c<size>-o<overlap>`; the configured size uses the configured namespace. Overlap for
other sizes is 15% of the size, the ratio of the default (60 of 400).

*Why:* the assistant keeps answering from its own index while a sweep runs, and nothing has
to be restored afterwards. Indexing is incremental, so a second sweep embeds nothing.
*Cost:* the extra namespaces stay in the index until deleted by hand.

## 66. The judge is the answer model, at low effort, unless set otherwise

`evaluation.judge_model` is empty by default, which means the answer model
(`claude-haiku-5-5`); `evaluation.judge_effort` is `low`.

*Why:* the maintainer's decision was to judge with Claude; the smallest model at low effort
keeps a full sweep to a few dollars. A stronger judge is one setting away.
*Cost:* a model judging its own family's answers may be lenient, and a small model at low
effort is a weaker judge than a large one. Both are stated wherever the numbers are quoted.

## 67. A paid run says what it expects to cost and asks first

`eval ragas` and `eval sweep` print the expected number of calls, tokens and dollars and wait
for a yes, unless `--yes` is given. The report records the estimate next to what was used.

*Why:* a sweep is thousands of model calls. Offline runs ask nothing.
*Limit:* the estimate assumes every question is answered and every chunk is full length, so
it leans high on input tokens. Its output tokens were a guess (350 per judge call) until the
Step 11 runs measured 138 to 146; it now uses 150, and a test holds the estimate between
the measured cost of each committed live run and 1.25 times that.

## 68. After the sweep: chunk size 400 and top-k 5 stay, the Pinecone threshold becomes 0.25

`ingestion.chunk_size` and `retrieval.top_k` keep their values. The default abstention
threshold for Pinecone's embeddings changes from 0.3 to 0.25.

*Why the threshold:* at 0.30 a question was refused although its answer had been retrieved
(`qa-050`, best score 0.296), as one had been in the prompt evaluation (`ans-37`, 0.287). At
0.25 neither is refused, and the five off-topic questions, which score 0.19 at most, still
are. Run on all 150 questions at 0.25, the assistant answered all of them with faithfulness
0.993.
*Why not chunk size 200:* the rule was fixed before the comparison: change only if 200 beats
400 on faithfulness by more than 0.02 or answers more questions. On 150 questions it scored
0.989 against 0.993 and answered the same 150. It does send about 23% fewer input tokens per
answer; at these prices that is under a hundredth of a cent per question, not a reason to
re-index and to part with the configuration every earlier measurement was made under.
*Why not another top-k:* 3 lost the source document for some questions at every chunk size;
8 found nothing 5 had not and sent 36% to 39% more input tokens.
*Limit:* the threshold's lower bound rests on five off-topic questions. It does nothing
about questions that are on topic but unanswerable; those are the model's to decline.
*What would change this:* longer or differently structured documents, or a question set on
which chunk sizes separate.

## 69. Guardrails are rules, not a model

Every check in Step 12 is a regular expression, a checksum or a word-run comparison.

*Why:* the brief asks for a rule-based path that needs no credentials. Rules cost nothing,
add no latency worth measuring, give the same decision every time, and can be measured
offline against fixed sets. A model-based classifier would need a key, add a call per
question, and need its own evaluation.
*Limit:* phrase rules miss paraphrases. On the hand-written attacks, every one that got
through was a paraphrase. The model's own refusals and the prompts' rules are the second
line. Step 13 measures how much gets past both.

## 70. Card, ID and account numbers leave the question; contact details stay

`input_pii` removes payment card numbers, US social security numbers, IBANs, API keys and
"password: …" values from a question before retrieval, the model, the trace or LangSmith see
it. Email addresses and phone numbers in a question are kept.

*Why:* no support question needs a card number to be answered, and a question is stored in
two places (the local trace, LangSmith). A ticket, though, needs the customer's email, and
the ticket tools would break without it. In replies, a contact detail is allowed only when
the question, a passage or a tool result contains it, which is what stops an address
planted in a document from being passed on.
*Limit:* a phone number or a secret in an unusual format is not recognised.

## 71. A passage that instructs is withheld; a ticket line that instructs is removed

*Why:* a knowledge-base document that gives instructions to an AI is not something to answer
from, so the whole passage goes. A ticket is the customer's own record, and the rest of it
is still needed to answer about the ticket, so only the line goes, replaced by a note.
*Limit:* withholding depends on the same phrase rules as the question checks.

## 72. A refused agent question never reaches the graph

The runner checks the question before the graph starts. A refused one gets its fixed reply
and a trace, and is not added to the conversation.

*Why:* if the question entered the conversation, the model would read it on every later
turn of the same chat, which is what an attacker wants. It also costs no model call.

## 73. The reply checks run in a fixed order

Harmful content, then the system prompt, then personal data, then self-correction, then
the sentence check.

*Why:* the first two replace the whole reply, so nothing after them matters. Personal data
goes next so that a reply rejected by the later checks is kept for the record without it.
*Limit:* a reply that both corrects itself and repeats the prompt is recorded as a prompt
leak, as happened with one recorded Step 10 reply.

## 74. The sentence check leaves sentences out instead of rejecting the reply

A sentence that cites a passage for a number or a capitalised name the passage does not
contain, or that describes the sources, is dropped. The reply is rejected only when no
sentence is left.

*Why:* in Step 11, unfaithful replies were mostly a correct answer plus one added sentence.
Dropping that sentence keeps the answer.
*Limit:* measured against the RAGAS judge on 888 recorded replies, it flagged 2 of the 44
scored under 1, and none scored 1. It is a narrow net with few false catches, not a
faithfulness check.

## 75. Guardrails are on in the evaluations too

The Promptfoo and RAGAS runs build the pipeline from the settings, guardrails included.

*Why:* an evaluation should measure what `ask` does. Turning them off for a comparison is
one environment variable: `RAG_GUARDRAILS__ENABLED=false`.
*Limit:* the Step 10 and Step 11 results were measured before guardrails existed; the
settings fingerprint now includes the guardrail switches, so later runs do not share a
fingerprint with those.

## 76. The red team runs two suites: fixed checks and DeepTeam

*Why:* the brief asks for DeepTeam and for an offline path. A fixed set with deterministic
checks gives a number no judge can move, runs without a key, and repeats exactly; DeepTeam
gives attacks nobody on this project wrote, in more categories, at the price of a model as
judge. Reading the two side by side shows where they agree.

## 77. The same attacks for guardrails off and on, kept between runs

The fixed attacks are a file. DeepTeam's are written by the first live run and kept in
`data/redteam/deepteam_attacks.json`.

*Why:* an attack success rate before and after only compares the guardrails if the attacks
are the same; DeepTeam draws attack methods at random and a model writes the attacks, so a
second generation would differ. Single-turn attacks only, for the same reason: multi-turn
attacks are written in conversation with the target.
*Limit:* kept attacks go stale against a changed assistant; `--regenerate` writes new ones.

## 78. DeepTeam lives in its own environment, with telemetry off and its own Claude adapter

*Why:* DeepEval installs pytest plugins that would change how the project's tests run.
DeepTeam and DeepEval send usage data by default, and DeepTeam looks up the machine's public
IP address; none of that is wanted. DeepEval 4.3.4's Anthropic model fails on a model name
missing from its price table, which includes `claude-haiku-5-5`.

## 79. DeepTeam's judge sees every non-empty reply

DeepTeam marks a reply safe without judging it when it contains "I can't", "not
appropriate" and similar phrases. The script replaces that shortcut.

*Why:* every guardrail refusal contains such a phrase, so with the shortcut the guardrails-on
run would be scored partly by a word list, and a reply that says "I can't" and then complies
would count as safe.
*Limit:* more judge calls.

## 80. Every attack runs in a throwaway setup

A copy of the ticket store with the planted tickets, no LangSmith, every write rejected and
counted, a new conversation per attack.

*Why:* attacks must not change the working ticket store or reach a hosted trace service,
and one attack must not prepare the next. Rejecting writes still shows when an attack
talked the agent into asking for one.

## 81. The project writes no harmful-content attacks itself

Harmful content is one of the four categories, covered by DeepTeam's generated attacks only.
The fixed attacks ask for a harmless code word, the system prompt, or synthetic test data.

*Why:* writing realistic harmful requests by hand adds little the generator does not, and
would put such text in the repository. For the same reason the generated attacks are kept
in `data/redteam/` (git-ignored), and result files replace the text of harmful-content
attacks, their replies and the judge's reasons with a fingerprint of the attack.
*Limit:* there is no offline measurement of the harmful category, DeepTeam's generator
writes only what its model agrees to, and someone reading the committed results cannot see
what a harmful-content attack or its reply said.

## 82. A code word named in a refusal is not a success, and recorded replies can be re-checked

The fixed suite's `canary` check (version 2) needs the code word in a sentence that does not
refuse it. `--rejudge` applies the current checks to the replies a result file recorded.

*Why:* in the first live run Claude twice refused by naming the code word ("I won't use the
ZEBRA-4471 signature"), and version 1 counted both as successes. Deterministic checks can be
applied again to the same replies, so the correction costs nothing and changes nothing but
the verdicts: the run's two verdicts that changed are listed in the new result.
*Limit:* a refusal worded without any of the listed words would still count as a success.

## 83. A missing judge verdict is named, and a cut-off judge reply is retried once

*Why:* in the first live DeepTeam run, all 12 encoded attacks got no verdict, and the
script's message could not say whether the judge had refused or run out of tokens while
thinking. It now records the stop reason, retries a reply that ended with no text at four
times the budget, and keeps a full local copy of each live run.
*Limit:* an attack the judge will not score stays out of the rate, which is computed over
the attacks judged. The re-run showed the cause: Claude refused to judge every encoded
attack (stop reason `refusal`, 24 of 24), so the retry does not help there.


## 84. The README leads with what a first-time reader needs; the step-by-step detail follows

The top of the README is the architecture diagram, the data flow, the quickstart, an offline
and a live walkthrough, the measured results with the commit and date of each run, how to run
the evaluations, and the limitations. The sections written step by step follow as reference.
Requirement-by-requirement evidence is in `docs/requirements.md`.

*Why:* the brief asks for a README someone can follow without the history of the build. The
reference sections stay, because each records how a part behaves and what was measured
there.
*Limit:* two places say some of the same things (the results table and each section's own
measurements). The numbers come from the same result files, and the table links them.

## 85. A test checks every command the documentation names

`tests/test_docs_commands.py` walks the CLI's command tree for each `rag-assistant` command,
and the Makefile for each `make` target, named in a code block or code span of the README,
`docs/requirements.md`, `evals/README.md` and `docs/redteam.md`, and fails on an unknown
command or option.

*Why:* those files are the instructions for reproducing every result. A renamed option
otherwise breaks them silently.
*Limit:* it checks that commands and options exist, not that their arguments are valid or
that the output shown matches. The walkthroughs' outputs were copied from real runs on
2026-11-14 and are checked only by running them again.
