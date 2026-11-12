# Agent graph

Generated from the compiled LangGraph graph by `rag-assistant agent graph`. Do not edit by
hand: a test fails when this file and the code disagree. Dashed lines are conditional edges.

| Node | What it does |
|------|--------------|
| `reason` | Asks the model for the next move: tool calls, or the final reply |
| `approval` | Pauses the run (a LangGraph interrupt) until a person decides on each write |
| `retrieve` | Runs knowledge-base tool calls; the passages become numbered, citable sources |
| `tools` | Runs every other MCP tool call. A call that changes data runs only if it was approved |
| `finish` | Checks the final reply: every citation must point at a retrieved passage |
| `fallback` | Fixed, safe message that says how to reach a person. No model call |

| From | To | When |
|------|----|------|
| `reason` | `approval` | the model asked for a tool that changes data |
| `reason` | `retrieve` | the model asked for a knowledge-base tool, and for no write |
| `reason` | `tools` | the model asked only for other tools that read |
| `approval` | `retrieve`, `tools` | the run was resumed with a decision for each write |
| `reason` | `finish` | the model replied without asking for a tool |
| `reason` | `reason` | the model call failed and retries remain |
| `reason` | `fallback` | the step limit is reached, the model is unavailable, or retries ran out |
| `retrieve` | `tools` | the same model turn also asked for other tools |
| `retrieve`, `tools` | `reason` | the results are ready for the model to read |
| `retrieve`, `tools` | `fallback` | too many tool calls failed |
| `finish` | end | the reply passed its checks |
| `finish` | `reason` | the reply failed a check and retries remain |
| `finish` | `fallback` | the model said the sources do not cover the question, or retries ran out |

```mermaid
flowchart TD
    start([Start]) --> reason
    reason -.-> reason
    reason -.-> approval
    reason -.-> retrieve
    reason -.-> tools
    reason -.-> finish
    reason -.-> fallback
    approval -.-> retrieve
    approval -.-> tools
    retrieve -.-> reason
    retrieve -.-> tools
    retrieve -.-> fallback
    tools -.-> reason
    tools -.-> fallback
    finish -.-> reason
    finish -.-> fallback
    finish -.-> stop([End])
    fallback --> stop([End])
```
