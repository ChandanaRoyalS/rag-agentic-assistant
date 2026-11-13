# Tracing

Four things are recorded for every question the agent handles: **latency**, **token use**,
**tool-call failures** and **routing decisions**. They are recorded in two places.

| | Local trace | LangSmith |
|---|---|---|
| When | always | when `tracing.provider` is `langsmith` |
| Needs | nothing | a LangSmith account and `LANGSMITH_API_KEY` |
| Where | `data/traces/agent.jsonl` (git-ignored) | a project in your LangSmith account |
| Read it with | `rag-assistant traces summary` / `show` | the LangSmith website |
| Leaves your machine | no | yes (see [What is sent](#what-is-sent)) |

The local trace is the offline path: it works with no key and is what the test suite checks.
LangSmith adds the full tree of each run, with every prompt and reply, and charts over time.

## The four signals, and where each one is

| Signal | Locally | In LangSmith |
|--------|---------|--------------|
| Latency | `traces summary`: mean, p50, p95 and max for the whole question, per route and per graph node. `traces show`: each step of one question | The **Latency** of every run in a trace; the dashboard's **Traces**, **LLM Calls** and **Tools** sections |
| Token use | `traces summary`: input and output tokens in total, per question, and the number of model turns. `traces show`: tokens per model turn | Tokens on each `ChatAnthropic` run, summed on the trace; the dashboard's **Cost & Tokens** section |
| Tool-call failures | `traces summary`: failed and declined calls per tool, failed model calls, replies rejected by the answer check | Runs of type `tool` with status error; the dashboard's **Tools** section |
| Routing decisions | `traces summary`: questions per route, and how often each edge of the graph was taken | Tag `route:<name>` on each trace; the `after_reason`, `after_retrieve`, `after_tools` and `after_finish` runs inside a trace, whose output is the node chosen |

## The local trace

Every `agent ask` and every question in `agent chat` appends one line of JSON to
`data/traces/agent.jsonl`. `agent demo` is not traced: it runs on a throwaway copy of the
tickets and would only add noise.

```bash
rag-assistant traces summary              # everything in the file
rag-assistant traces summary --last 20    # the most recent 20 questions
rag-assistant traces summary --json       # the same numbers for a program
rag-assistant traces show                 # the last question, step by step
rag-assistant traces show --last 3
rag-assistant traces clear                # delete the file (asks first)
```

A summary of six offline questions (one greeting, one knowledge-base question, two ticket
lookups of which one names a ticket that does not exist, one off-topic question, one approved
change):

```text
6 questions in data/traces/agent.jsonl, 2026-11-12T09:07:32Z to 2026-11-12T09:07:39Z.
Routes  : tool 3, direct 1, retrieval 1, fallback 1
Outcomes: answered 5, fallback 1 (not covered 1)
Models  : rules-v1 6
Settings: f176448c8ddb 6

Latency in milliseconds
                   calls       mean        p50        p95        max
  whole question       6       92.7      126.8      139.6      139.6
  route direct         1        8.9        8.9        8.9        8.9
  route retrieval      1      132.7      132.7      132.7      132.7
  route tool           3       94.7      126.8      139.6      139.6
  route fallback       1      130.7      130.7      130.7      130.7
  node reason         11        0.6        0.4        1.8        1.8
  node approval        1        0.0        0.0        0.0        0.0
  node retrieve        2      119.0      118.3      119.7      119.7
  node tools           3       81.3      112.6      126.9      126.9
  node finish          6        0.0        0.0        0.0        0.0
  node fallback        1        0.0        0.0        0.0        0.0
  waiting for you      1        0.5        0.5        0.5        0.5

Tokens  : 8,661 input and 282 output over 11 model turns; 1,444 input and 47 output per question (estimated: the offline rule set has no real token counts).
Failures: 1 tool call failed, 0 model calls failed, 0 replies rejected by the answer check.

Tool calls
  tool                   calls  failed  declined    mean ms
  search_knowledge_base      2       0         0      118.9
  get_ticket                 2       1         0       65.5
  update_ticket              1       0         0      112.5

Routing decisions
      6  start > reason
      6  reason > finish
      5  finish > end
      3  tools > reason
      2  reason > retrieve
      2  retrieve > reason
      2  reason > tools
      1  finish > fallback
      1  fallback > end
      1  reason > approval
      1  approval > tools
```

These numbers come from the offline rule set on the build machine. They show what the
summary contains, not how fast or how costly the assistant is: the "model" here is a few
string checks, and its token counts are estimates. The same six questions were run with
Claude Haiku 5.5 and Pinecone on 2026-11-12; that summary is in the
[checklist's progress log](../CHECKLIST.md#progress-log). In it a question took 2.3 seconds on
average, a model turn 1.0 second and a knowledge-base search 1.2 seconds. Six questions on
one machine, not a benchmark.

How to read it:

- **Whole question** is working time: from the question to the answer, without the time the
  run sat waiting for an approval. That wait is reported on its own line, **waiting for
  you**.
- **Node** rows count executions, not questions: `reason` runs once per model turn.
  Percentiles use the nearest-rank method, so with few questions p95 is simply the slowest.
- **Tokens** are the counts the model reported, added up per model turn. With the offline
  rule set they are estimates and the line says so.
- **Failures** are three different things: a tool that returned an error, a model call that
  failed, and a reply the answer check sent back (an invented citation, or none where one
  was needed). A change you declined is counted under **declined**, not as a failure.
- **Settings** is a 12-character fingerprint of every setting that changes behaviour: chunking,
  embedding, index, retrieval, model and agent settings, with defaults filled in. Two
  questions with the same fingerprint ran under the same configuration; paths, log level and
  tracing settings are left out. `rag-assistant config show` prints the settings themselves.

`traces show` walks through one question:

```text
2026-11-12T09:07:39Z  tool, answered, 127 ms  [d96020c08daf41abaa0046404f2c6d32]
Q: Set the priority of TCK-1007 to urgent
A: TCK-1007 updated (priority). TCK-1007 is open, priority urgent, assigned to nobody, with 0 comments. Subject: Shared vault missing for one team member.
  reason          0.4 ms  488 in / 23 out tokens
  approval        0.0 ms  paused for approval
  approval        0.0 ms
  tools         112.6 ms
      update_ticket (write, approved) ok, 112.5 ms
  reason          0.5 ms  756 in / 44 out tokens
  finish          0.0 ms
  waited 0 ms for approval
  rules-v1, agent prompt v1, settings f176448c8ddb; 1,244 input and 67 output tokens (estimated); 0 failures
```

The file holds the questions asked and the answers given, in plain text. It is git-ignored,
and a test checks that it stays so. Move it with `paths.traces` in `config/settings.yaml`.

## Turning LangSmith on

1. Create a LangSmith account and an API key (Settings, then API Keys). The free Developer
   plan includes 5,000 traces a month and keeps them for 14 days (read on LangSmith's pricing
   page on 2026-11-12).
2. Put the key in `.env`, and switch the provider on there too:

   ```bash
   LANGSMITH_API_KEY=<your key>
   RAG_TRACING__PROVIDER=langsmith
   ```

3. Check, then ask something:

   ```bash
   rag-assistant doctor
   rag-assistant agent ask "How long do I have to ask for a refund in the EU?"
   ```

   The answer ends with `Trace: sent to LangSmith.` The trace is in the project named by
   `tracing.project` (default `rag-agentic-assistant`), which LangSmith creates on first use.

That is the whole switch. `LANGSMITH_TRACING`, `LANGSMITH_PROJECT` and `LANGSMITH_ENDPOINT`
do not need to be set, and with `tracing.provider: none` the agent's runs are not sent even if
`LANGSMITH_TRACING=true` is set in your shell: this project's settings decide, not the
environment.

**Accounts outside the US region** have their own API address. For an EU account:

```bash
RAG_TRACING__ENDPOINT=https://eu.api.smith.langchain.com
```

A key used against the wrong region is refused, and the answer then ends with
`Trace: not sent to LangSmith (the API key was not accepted ...)`.

## What a trace looks like in LangSmith

One trace per question, with this shape:

```text
support-agent                  the question and the answer; tags and metadata below
└── LangGraph                  the graph run
    ├── reason                 a model turn
    │   └── ChatAnthropic      the request to Claude: prompt, tools, reply, tokens
    ├── after_reason           the routing decision; its output is the next node
    ├── retrieve               the knowledge-base search
    │   └── search_knowledge_base    run type "tool": arguments in, passages out
    ├── after_retrieve
    ├── reason
    │   └── ChatAnthropic
    ├── after_reason
    ├── finish                 the citation check
    └── after_finish
```

With the offline rule set there is no `ChatAnthropic` run, because no model is called.

Every run in the trace carries these, so they can be filtered and grouped anywhere:

| Kind | Value | Meaning |
|------|-------|---------|
| Tag | `prompt:agent-v1` | version of the agent prompt |
| Tag | `settings:<fingerprint>` | the settings fingerprint described above |
| Tag | `model:<name>` | `claude-haiku-5-5` or `rules-v1` |
| Metadata | `thread_id` | the conversation; LangSmith's **Threads** tab groups by it |
| Metadata | `question_id` | the `trace_id` of the same question in the local trace |
| Metadata | `prompt_version`, `settings_fingerprint`, `model` | the same three as the tags |

The top run, `support-agent`, also gets what is only known when the question is finished:

| Kind | Value |
|------|-------|
| Tag | `route:direct`, `route:retrieval`, `route:tool`, `route:retrieval+tool` or `route:fallback` |
| Tag | `outcome:answered` or `outcome:fallback` |
| Metadata | `route`, `outcome`, `fallback_reason`, `path` (the nodes in order), `steps`, `retries` |

Each tool run has metadata `server`, `access` (`read` or `write`) and `approval` (empty,
`approved`, `edited` or `rejected`).

**A question that pauses for approval is two traces.** The first ends at the pause, tagged
`paused:approval`, with the calls it is waiting on as its output. The second starts when you
answer and carries the route and outcome. Both have the same `thread_id` and `question_id`.
The time you took to answer is in neither: it is the gap between them. (The local trace
keeps such a question as one entry, with the wait in its own field.)

In the first of the two, the `approval` run has the status `interrupted`. That is how
LangGraph stops a node, and LangSmith does not count it as an error: the runs above it close
as successes, and a filter on `eq(status, "error")` does not list it.

## Finding the four signals in LangSmith

> **What was checked.** On 2026-11-12 the filter queries below were run against LangSmith
> through its API, on the traces of a live run of this project, and each returned what this
> page says it does. The website itself was not opened: where to click, and what the
> dashboard shows, follow LangSmith's documentation as read that day
> ([filtering](https://docs.langchain.com/langsmith/filter-traces-in-application),
> [query syntax](https://docs.langchain.com/langsmith/trace-query-syntax),
> [dashboards](https://docs.langchain.com/langsmith/dashboards),
> [threads](https://docs.langchain.com/langsmith/threads)). The website has more than one
> layout and its labels move. The queries are the stable part: paste one after choosing
> **Switch to raw query** at the bottom of the filter popover.

Start at **Tracing**, then the project `rag-agentic-assistant`. The filter bar at the top
left has a **Threads / Traces / Runs** switch: **Traces** lists one row per question (the
`support-agent` runs), **Runs** lists every run inside them.

### Latency

- *One question:* open a trace. Each run in the tree shows its own latency, so a slow
  question is read top down: which node, then which call inside it.
- *All questions:* **Traces**, and sort or filter on latency. Slow ones only:
  `gt(latency, "5s")`.
- *One node or one tool across questions:* **Runs**, with `eq(name, "reason")`,
  `eq(name, "retrieve")` or `eq(name, "get_ticket")`.
- *Over time:* **Dashboard** (top right of the project page). **Traces** charts latency per
  question, **LLM Calls** per Claude request, **Tools** per tool name. The **Run Types**
  section charts the direct children of the top run, which here is always the single
  `LangGraph` run, so it adds nothing; per-node figures come from the **Runs** filter above
  or from `rag-assistant traces summary`.

### Token use

- *One question:* open a trace. Each `ChatAnthropic` run shows the input and output tokens of
  that request; the trace shows their sum.
- *Per model turn:* **Runs**, with `eq(run_type, "llm")`.
- *Over time:* the dashboard's **Cost & Tokens** section. Group it by tag (top right of the
  dashboard) to compare `prompt:` or `settings:` values.

### Tool-call failures

- *Every failed tool call:* **Runs**, with `and(eq(run_type, "tool"), eq(status, "error"))`.
  The run's error is the first line of what the tool returned, for example
  `Error executing tool get_ticket: There is no ticket TCK-9999.`
- *One tool:* add the name: `and(eq(name, "update_ticket"), eq(status, "error"))`.
- *Changes that were declined:* these are not errors. **Runs**, with
  `and(eq(metadata_key, "approval"), eq(metadata_value, "rejected"))`.
- *Failed model calls:* `and(eq(run_type, "llm"), eq(status, "error"))`.
- *Over time:* the dashboard's **Tools** section shows count, error rate and latency per tool
  name.

A failed tool call does not make the question fail: the model reads the error and usually
answers from it, so the trace as a whole is still a success. In the live run, one failed
`get_ticket` was the only run with status error among 78; its trace, and the fallback's, were
successes. Questions that ended in the fallback are found by route, below.

### Routing decisions

- *How questions were routed:* **Traces**, with `has(tags, "route:retrieval")`, or any other
  route. Questions that ended in the fallback: `has(tags, "route:fallback")`; the reason is
  in the trace's metadata as `fallback_reason`.
- *The path of one question:* the trace's metadata has `path`, for example
  `reason > retrieve > reason > finish`. In the tree, each `after_...` run is one decision:
  its output is the node it chose.
- *Share of each route over time:* on the dashboard, group the **Traces** charts by tag.
- *One conversation:* the **Threads** tab, or **Traces** with
  `and(eq(metadata_key, "thread_id"), eq(metadata_value, "<thread id>"))`. The thread ID is
  in `agent ask --json` output and in the local trace.

To go from a local trace to its LangSmith trace, filter on `question_id` with the ID that
`traces show` prints in brackets:
`and(eq(metadata_key, "question_id"), eq(metadata_value, "<id>"))`.

## Guardrail decisions

Each trace has a `guardrails` list (since Step 12): one entry per check that ran on the
question, its passages and its reply, with the check, the stage, the action (`pass`,
`block`, `redact`, `withhold`, `drop_sentences` or `reject`), the kinds of pattern matched
and how many. `traces show` prints the ones that acted; `traces summary` counts them on a
`Guardrails:` line. Traces written before Step 12 have no such list and are read as if
nothing acted. A question a guardrail refused has the route `fallback`, the fallback reason
`blocked_input`, and the path `start > guardrail > end`.

In LangSmith, the checks that acted are listed in the run's `guardrails` metadata, and a
refused question is tagged `guardrail:blocked_input`. A question is cleaned of card, ID and
account numbers and secrets before it is recorded anywhere, so neither the local trace nor
LangSmith receives them. [guardrails.md](guardrails.md) describes every check.

## What is sent

With LangSmith on, each question sends to your LangSmith account:

- the question and the answer;
- every model request and reply, which includes the system prompt, the tool definitions,
  the passages retrieved from the knowledge base and any ticket text a tool returned;
- every tool call's arguments and result;
- timings, token counts, the tags and the metadata listed above.

It never sends API keys; a test checks the outgoing data for both test keys.

To keep text out, set `tracing.send_content: false` (or `RAG_TRACING__SEND_CONTENT=false`).
Run names, the tree, timings, token counts, tags and metadata are still sent. Inputs and
outputs are not. Error messages are replaced: a failed call is still marked as failed, with
`error (text not sent)` in place of what the tool said, and a pause with
`GraphInterrupt (text not sent)` in place of the call it is waiting on. This setting has not
been run against LangSmith itself; in particular, whether a pause is still shown as
`interrupted` with the shortened message is not known.
With the sample data nothing here is private. With your own documents or real tickets, decide
this before switching LangSmith on.

## When LangSmith cannot be reached

Tracing never costs the answer. If LangSmith refuses the key, is unreachable, or rate-limits
the request, the answer is shown as usual, followed by one line:

```text
Trace: not sent to LangSmith (could not reach https://api.smith.langchain.com). The local trace was still written.
```

The first failure can take several seconds, because the LangSmith client retries (about 12
seconds against an address that refuses connections, measured on the build machine). After
it, the rest of that `agent chat` session does not try again, and each local trace records
`failed: ...` so `traces summary` can report how many were sent.

## What is not traced

- `rag-assistant ask`, `search` and the `mcp` commands. Only the agent is traced.
- Inside a tool call: the run shows the call and its result, not the embedding request or
  the index query behind a knowledge-base search.
- Cost in dollars. LangSmith estimates cost from its own price table; whether it has a price
  for this model has not been checked. The local trace records tokens only. Token counts do
  agree: in the live run LangSmith's total for the model calls was the local trace's total
  exactly.
