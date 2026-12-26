# From V0.1 to V0.12

Read this file beside the code. Each version answers one question that the previous
version cannot answer.

## V0.1: can the loop be seen?

Core files: `models.py`, `tools.py`, `agent.py`, and `mock_model.py`.

```text
messages = [user message]
repeat at most max_steps:
    response = model.respond(messages, tool schemas)
    if response is an answer: return it
    result = tools.execute(response.tool_call)
    append result to messages
return max_steps
```

Protection: a hard stop, explicit response states, and tool failures represented as
observations. Limitation: the scripted model ignores context and tool schemas.

## V0.2: can untrusted boundaries be checked?

Added `openai_model.py`. `ToolSpec` now contains a full JSON Schema. `ToolRegistry`
validates every argument object before calling a handler. `ToolCall` and `Message`
retain provider call IDs.

Effect:

```text
before: {"expression": 42} reaches calculate() after implicit str conversion
after:  rejected because expression must be a string
```

The OpenAI adapter is isolated from the loop. Replacing providers should require a
new adapter, not changes to `Agent` or tool handlers.

## V0.3: can a change be measured?

Added `evaluation.py`, `evals/basic.jsonl`, and `examples/run_evals.py`.

Each versioned case can assert:

- exact answer when deterministic;
- stop reason;
- ordered tools used.

The runner reports pass count, pass rate, and average model steps. This catches
contract regressions, but a tiny scripted set is not evidence of model quality.

## V0.4: can slow and transient work be contained?

Added `async_agent.py` and `tracing.py`. `ToolSpec` adds timeout, retry count, and
backoff settings.

```text
model call -> timeout -> model_timeout AgentRun
tool call  -> fail -> retry -> success/failure observation
run        -> trace events for start, model request, tool start/end, finish
```

Synchronous tools can retry. Enforceable timeouts live on the async execution path;
Python cannot safely kill arbitrary synchronous work already running in a thread.

## V0.5: can more than one user turn be retained safely?

Added `memory.py`, `api.py`, input models, and deployment files.

```text
HTTP request
  -> boundary validation
  -> load bounded session history
  -> Agent.run(message, history=history)
  -> save bounded result history
  -> stable HTTP response
```

Two limits prevent unbounded in-process growth: maximum sessions and maximum
messages per session. `reset=true` starts a fresh session history. This is a
teaching implementation: restart the process and the memory disappears.

## What changed conceptually?

The central loop barely changed. Most new code protects a boundary:

```text
model boundary        -> adapter and response parsing
tool boundary         -> JSON Schema
behavior boundary     -> evaluations
time boundary         -> timeout and retry
visibility boundary   -> tracing
conversation boundary -> bounded memory
network boundary      -> FastAPI validation and stable errors
deployment boundary   -> Docker image
```

That is the main lesson of the version progression: engineering complexity usually
accumulates around a small piece of business logic, not inside it.

## V0.6: can full history and model context be separated?

Added `context.py` and `SQLiteConversationStore`.

- SQLite keeps the complete append-only message history across process restarts.
- `ContextManager` selects only the newest complete message/tool units that fit an
  explicit input budget.
- Dropped history can be represented by a bounded local summary without deleting
  the original events.
- Trace events report selected message count, dropped message count, and estimated
  input tokens.

The default token estimator is deliberately approximate and dependency-free. A
provider tokenizer can replace it through the `TokenEstimator` protocol.

## V0.7: can concurrent requests avoid losing or duplicating messages?

Added `coordination.py`, versioned conversation snapshots, and API `request_id`.

- Each session has an optimistic version; stale saves fail with a conflict instead
  of silently replacing newer history.
- `SessionCoordinator` serializes requests for one session inside a process while
  allowing different sessions to run concurrently.
- Repeating the same `request_id` and payload returns the recorded response without
  running the model or appending messages again.
- Reusing a `request_id` with different input returns an idempotency conflict.
- SQLite request journals preserve idempotency records across restarts.

## V0.8: can tool failures be handled as data?

Tool results now retain stable error codes, retryability, attempt count, duration,
and structured data. The provider receives that structure as JSON instead of
having to infer failure state from a sentence.

- Only explicitly classified transient exceptions are retried.
- Non-idempotent tools cannot enable automatic retries.
- SQLite history preserves the complete structured result.
- Tool side-effect metadata prepares the next layer's approval boundary.

## V0.9: can one run do more work without losing control?

One model step may now request multiple independent tools. The async agent runs
approved calls concurrently, then returns observations in the model's original
order.

- `RunBudget` bounds model steps, total tool calls, and wall time.
- Side-effecting tools are denied by default unless an approval policy allows them.
- Oversized tool output is truncated before it enters history or model context.
- A batch that would exceed its tool-call budget is rejected before any handler runs.

## V0.10: can memory be useful without becoming an unbounded transcript?

Added `long_term_memory.py` and memory endpoints. Durable memories are separate
from append-only conversation history and carry a category, owner, confidence,
source event IDs, creation time, and optional expiry.

```text
current user message
  -> retrieve relevant live records for this session
  -> render records as untrusted context, not instructions
  -> fit them inside a dedicated memory token budget
  -> combine with recent conversation and optional summary
  -> model request
```

The API supports explicit create, list/search, and delete operations. When
`AGENT_DB_PATH` is set, conversation events, idempotency records, and memories all
survive restarts in SQLite. Keyword retrieval is intentionally inspectable; vector
search and model-driven memory extraction remain future layers.

## V0.11: can a different wire protocol run the same agent?

Added `chat_model.py`, `model_factory.py`, `gateway_usage.py`, and
`examples/minimax_demo.py`. `AGENT_MODEL_API` selects Responses or Chat
Completions without changing `Agent`, `AsyncAgent`, or the tool handlers.

```text
local tool schema -> Chat function wrapper
model tool_calls -> ToolCall(s) -> guarded execution
local observations -> role=tool + tool_call_id -> model final content
response usage -> per-instance accounting
relay /token/usage -> shared-token quota snapshot
```

The adapters support synchronous and asynchronous runs, reject malformed calls
and truncated/empty answers, retain structured tool failures, and discard private
reasoning text. Reasoning tokens are reported separately but never double-counted.
Chat requests have no explicit output-token cap and no automatic SDK retries.

The optional MiniMax experiment checks actual tool observations as well as final
answers. It records latency, model call count, batch sizes, and token usage while
keeping credentials and reasoning out of the report. Offline regression tests
use fake clients. The relay's free quota endpoint is deliberately separate from
the generic adapter because it is not part of the OpenAI protocol.

Limits: no streaming or global RPM/concurrency limiter, and local usage cannot
account for a charged request whose response was lost. Local interleaved
call/result history has no original batch marker; replay preserves causal order
instead of guessing which calls came from the same model turn.

## V0.12: can context and corrections remain inspectable under pressure?

`ContextManager` now uses a payload-aware approximation rather than only a
message's display content. It counts supplied tool-call names, IDs and JSON
arguments, serialized `ToolResult.to_observation()` values, supplied tool-schema
JSON, and a fixed per-message allowance. System/developer units and complete
units at or after the latest user message are mandatory. Required instructions,
the current user text, and executed call arguments are not rewritten; mandatory
tool observations may be shortened, and an otherwise unfit context fails with
`ContextBudgetError`. Caller-injected instructions, adapter/provider framing,
and provider tokenization remain outside the estimate, so it is not a hard cap
on billed tokens.

`AGENT_CONTEXT_STRATEGY` selects `recent` (default) or `evidence`. Evidence
mode deterministically ranks older supported units against the query and
restores selected units to source order. An oversized successful structured
tool observation can be represented by complete query-ranked records, each
with an RFC 6901 JSON Pointer into the original data; its call stays unchanged.
`ContextSelection.source_indices` is relative to the exact input of one
`build()` call, not a durable archive identifier.

Long-term memory now has versioned correction history. At `effective_at`,
`revise` ends the previous version and starts a linked successor. The new
version inherits the prior expiry, so an update cannot extend a deadline.
Timestamps require offsets. Exact versions remain available for audit until
deleted or evicted. See [the revision contract](MEMORY_REVISIONS.md).

`examples/build_research_evals.py` creates original synthetic tasks and a
separate oracle; `examples/run_research.py` executes a finite manifest with a
resumable checkpoint; and `examples/score_research_evals.py` verifies frozen
artifact hashes and summarizes strict first-attempt, case-clustered results.
The runner's local budget is separate from the gateway's shared quota.

Collection closed on 15 December 2026. The main run observed all 1,440 tasks;
the long run reached its budget limit with 1,150 of 1,152 tasks observed.
The [offline check](experiments/v012-2026-12-15/README.md#offline-check)
rebuilds the synthetic requests and scores the published responses without
calling a model. These results measure context selection on four synthetic
task families. They do not reproduce a published benchmark or evaluate the
full agent loop. See [the research notes](RESEARCH_V012.md) for the design,
historical settings and limits.
