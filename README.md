# agent-loop-lab

A small Python agent loop that grows in visible layers from a deterministic V0.1
learning scaffold to a guarded V0.12 service with durable, revisable memory,
payload-aware context selection, and real OpenAI-compatible Chat Completions
experiments, including MiniMax-M4.

The original loop is still the center of the project:

```text
user message
  -> model decision
  -> final answer -----------------------> stop
  -> tool call -> validation -> execution
              -> observation ------------> next model step
  -> max_steps --------------------------> stop without an answer
```

## Version layers

| Version | Added layer | Main protection |
| --- | --- | --- |
| V0.1 | deterministic loop and two tools | explicit stop conditions |
| V0.2 | OpenAI Responses adapter and JSON Schema | provider boundary and strict tool input |
| V0.3 | JSONL evaluation cases and metrics | behavior changes become measurable |
| V0.4 | async loop, timeouts, retries, tracing | slow and transient failures are bounded |
| V0.5 | FastAPI and bounded session memory | validated HTTP input and controlled context growth |
| V0.6 | SQLite event history and ContextManager | durable history and token-budgeted model context |
| V0.7 | session coordination and request journal | concurrency conflicts and retry duplication |
| V0.8 | structured tool results and retry policy | stable errors and side-effect-safe retries |
| V0.9 | parallel tool batches, approvals, and run budgets | bounded cost and controlled side effects |
| V0.10 | structured long-term memory and retrieval | relevant recall, expiry, provenance, and deletion |
| V0.11 | Chat Completions, MiniMax-M4 experiments, and token accounting | protocol isolation, tool round trips, and observable usage |
| V0.12 | payload-aware context, temporal memory revisions, and synthetic research evals | bounded evidence selection, versioned correction history, and first-attempt scoring |

See [docs/VERSIONS.md](docs/VERSIONS.md) for the code path and trade-offs of each
layer. This is still a learning project rather than a production framework.

## Install

Core loop only:

```bash
python -m pip install -e .
```

Full project, API, and test dependencies:

```bash
python -m pip install -e ".[api,dev]"
```

## Run deterministic examples

```bash
python examples/demo.py
python examples/run_evals.py
python -m unittest discover -s tests -v
```

These commands do not make network requests and do not require an API key.

## Run with the OpenAI Responses API

Copy `.env.example` values into your environment and set real values without
committing them:

```powershell
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "a-model-available-to-your-project"
$env:AGENT_MODEL_API = "responses"
python examples/real_openai_demo.py
```

The adapter sends structured function definitions, preserves function call IDs,
and feeds function outputs back into the next model request. Independent function
calls from one model response run concurrently on the async path while preserving
their original order.

## Run with MiniMax-M4 (V0.11)

Install `.[api,dev]` above, or `.[openai]` for just the live examples. Replace
the placeholder below with the HTTPS base URL supplied by your trusted provider
before entering a key. This demo requires both Chat Completions and the relay's
`/token/usage` extension. The `.env.example` file is not loaded automatically.

```powershell
$env:OPENAI_BASE_URL = "https://gateway.example.invalid/v1"
$env:OPENAI_MODEL = "MiniMax-M4"
$env:AGENT_MODEL_API = "chat_completions"
# PowerShell 7: hidden input, so the key is not embedded in shell history.
$env:OPENAI_API_KEY = Read-Host "MiniMax API key" -MaskInput

# Query the configured gateway over the network; no model call.
python examples/minimax_demo.py --usage-only
# One calculator round trip (normally two model calls).
python examples/minimax_demo.py
# Direct reply, calculator, and two independent tools; write a local report.
python examples/minimax_demo.py --case all --output artifacts/minimax-report.json
```

If you run your own relay locally on port 18080, use `http://127.0.0.1:18080/v1`.
On Bash, use `export` instead of PowerShell's `$env:` assignments.

The new synchronous and asynchronous adapters translate function schemas and
preserve tool-call IDs and structured results. They read public `content` and
`tool_calls`; `reasoning_content` is not printed, stored, or replayed. No
`max_tokens` cap is sent. Empty public output and truncated responses fail
explicitly, and SDK automatic retries are disabled for these adapters.

Each live case reports its answer, tool results, model steps, tool batch sizes,
latency, and received token usage. Tests require the expected tools to execute
successfully, rather than accepting a model's unaided arithmetic answer. The
two-tool case records whether the model requested a batch; it accepts sequential
calls too. These are small integration probes, not a model-quality benchmark.

`prompt_tokens + completion_tokens` gives the usual total; `reasoning_tokens` is
already included in completion tokens. Raw checkpoint records keep missing usage as `null`/unknown. Summary aggregation contributes zero for missing numeric usage, which is not evidence of zero charge. An incomplete, zero-only usage payload for a failed attempt is treated as unknown. The gateway's `/token/usage` endpoint is
the authority for the shared token's remaining quota. It is a relay extension,
not a standard OpenAI endpoint.

The recorded relay quota was 10,000,000 tokens for V0.11 and increased to
30,000,000 for V0.12. The relay allowed 60 RPM and 8 concurrent requests.
Exhausting that quota would disable the token. Check your provider's limits. This demo
runs cases sequentially with at most 3 model steps and 4 tool calls per case;
it checks quota before starting but does not reserve tokens or implement a global
rate limiter. Avoid launching many experiments with the same key at once.

See [the MiniMax experiment notes (中文)](docs/MINIMAX_M4.md) for protocol details,
error handling, and validation evidence. The original offline examples and CI
remain network-free.

## V0.12 context, memory revisions, and research

`AGENT_CONTEXT_STRATEGY` selects `recent` (the default) or opt-in `evidence`.
The approximate context budget accounts for supplied tool-call metadata and
structured observations, protects system/developer messages and the latest user
message, and can retain complete query-ranked structured records with JSON
Pointer provenance in evidence mode. `source_indices` are relative to each
`ContextManager.build()` input. The estimate omits caller-injected instructions
and adapter/provider framing costs and is not a hard cap on billed tokens.

Memory corrections use versioned temporal revisions: a revision amends the predecessor's expiry, and records can be deleted or evicted. See
[docs/MEMORY_REVISIONS.md](docs/MEMORY_REVISIONS.md).

To [verify the published results offline](docs/experiments/v012-2026-12-15/README.md#offline-check),
rebuild the requests and rescore the saved answers. No API key is needed.

To start a **new** synthetic evaluation, build and validate the manifest locally:

```bash
python examples/build_research_evals.py --count 120 --seed 20261216 --repeats 3 --output-dir artifacts/research-evals
python examples/run_research.py --manifest artifacts/research-evals/runner-manifest.json --checkpoint artifacts/research-evals/checkpoint.jsonl --dry-run
```

Only run the following commands if you intend to use the configured model gateway
and spend quota on new requests:

```bash
python examples/run_research.py --manifest artifacts/research-evals/runner-manifest.json --checkpoint artifacts/research-evals/checkpoint.jsonl
python examples/score_research_evals.py --experiment-dir artifacts/research-evals --checkpoint artifacts/research-evals/checkpoint.jsonl
```

The dry run makes no gateway call. The live command requires configured
credentials; its checkpoint is resumable, and scoring keeps the first dispatched
attempt as the scored attempt. Primary collection is closed: the main run is
complete, while the long run is budget-limited. Main observed all 1,440 planned
tasks; long observed 1,150 of 1,152. Strict first-attempt success was 342/360
full, 130/360 recent, 341/360 query_evidence, and 0/360 no_context in main; long
was 273/286, 54/288, 275/288, and 0/288, respectively. See [V0.12 research
notes](docs/RESEARCH_V012.md) and the [experiment data
index](docs/experiments/v012-2026-12-15/README.md) for case-clustered intervals,
pass^k, token diagnostics, limitations, and artifacts.

## Run the HTTP API

```bash
uvicorn agent_loop_lab.api:app --host 127.0.0.1 --port 8000
```

The service uses the same `AGENT_MODEL_API` selection (`responses` by default;
`chat_completions` for MiniMax). The model timeout defaults to 30 seconds for
Responses and 120 seconds for Chat Completions; override the loop timeout with
`AGENT_MODEL_TIMEOUT_SECONDS`. The Chat SDK also has a 120-second timeout.
Existing per-run wall-time and tool-call budgets still apply.

Each default HTTP request owns its model and closes it after success, failure, or
cancellation. Adapters leave explicitly injected SDK clients open for their
caller. Async runs use one deadline across model calls and tool batches; a
shorter per-model timeout still reports `model_timeout`, while exhausting the run
deadline reports `time_budget`. Completed tool observations survive a timed-out
batch, with explicit `RUN_TIME_BUDGET` observations for cancelled waits.
See [runtime reliability notes](docs/RUNTIME_RELIABILITY.md) for ownership,
cancellation behavior, and the regression cases.

Example request:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/chat `
  -ContentType "application/json" `
  -Body '{"session_id":"demo","message":"Calculate 6 * 7"}'
```

Endpoints:

- `GET /health`
- `POST /v1/chat`
- `GET /v1/sessions/{session_id}`
- `DELETE /v1/sessions/{session_id}`
- `POST /v1/sessions/{session_id}/memories`
- `GET /v1/sessions/{session_id}/memories`
- `GET /v1/sessions/{session_id}/memories/{memory_id}`
- `POST /v1/sessions/{session_id}/memories/{memory_id}/revisions`
- `DELETE /v1/sessions/{session_id}/memories/{memory_id}`

Set `AGENT_DB_PATH` to use one SQLite database for append-only conversation events,
request idempotency records, and long-term memories. Without it, both stores are
process-local. Long-term memories are added explicitly, revised as versioned temporal
versions, retrieved by owner and query, and injected into a separate bounded
context section.

### Retrying and resetting a chat

Send the same `session_id`, `request_id`, message and reset flag to replay a
completed turn. Reusing the key with different input returns HTTP 409. Use a
new key for `reset: true`: the agent sees empty history, and a successful
commit replaces prior messages and replay keys. A reset only commits on
`stop_reason=final_answer`. An incomplete run (including a model error, timeout
or exhausted budget) keeps the prior session and leaves the reset key available
for retry, even if the HTTP response is 200. DELETE clears both messages and
replay keys; neither operation
deletes separately managed long-term memories.

SQLite stores each turn and its replay response in one short transaction.
Injecting a SQLite store selects its journal by default; an explicit journal
must point to the same database. A stale writer gets HTTP 409, including
after another worker deletes the session. A version row remains after deletion
to reject in-flight writes. Model calls run outside the transaction and may
repeat after a failure. Give external side effects their own idempotency keys.

Run the [offline failure and restart tests](tests/test_turn_commit.py):

```bash
python -m unittest discover -s tests -p test_turn_commit.py -v
```

## Docker

```bash
docker build -t agent-loop-lab .
docker run --rm -p 8000:8000 \
  -e OPENAI_API_KEY \
  -e OPENAI_MODEL \
  -e OPENAI_BASE_URL \
  -e AGENT_MODEL_API \
  agent-loop-lab
```

## Current boundaries

- Retrieval is deterministic keyword matching, not embedding/vector search.
- Memories are explicit records; automatic extraction and consolidation are not
  enabled because unverified model guesses should not silently become durable facts.
- Session IDs scope data but are not authentication or tenant isolation.
- Same-process session requests are serialized; multi-process coordination would
  require a shared lock or queue.
- Async deadlines require cooperative cancellation. Synchronous tools already
  running in worker threads can continue after their wait is cancelled; a timeout
  cannot prove that a side effect did not happen. The synchronous `Agent` checks
  its wall-time budget between steps and cannot interrupt in-flight work.
- There is no rate limiting, distributed tracing, streaming, or production secret
  manager. Do not expose this learning service directly to the public internet.
- The deterministic evaluation set checks contracts and regressions; it does not
  establish live-model quality. The optional MiniMax smoke experiment verifies
  only a few real protocol/tool interactions.
