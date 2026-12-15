# Runtime reliability follow-up

This V0.11 follow-up fixes two independently reproducible defects: request-created
HTTP clients were never closed, and async wall-time budgets were checked only
between steps. The protocol and public HTTP response shape stay the same.

## Reproductions

On the original V0.11 code, a successful `/v1/chat` request created a model but
never awaited its `close()` method. A `RunBudget(max_wall_time_seconds=0.02)` with
a model that slept 0.2 seconds returned a successful late answer. A tool sleeping
0.2 seconds also ran to completion before the next iteration noticed the budget;
the local reproduction took approximately 0.23 seconds.

`tests/test_runtime_reliability.py` captures those failures and the related
ownership, timeout, and cancellation paths. It uses real ASGI HTTP requests with
fake upstream models, so the suite needs no API key or external network.

## Who closes a client?

The default HTTP factory creates a model for one request and passes
`owns_model=True` to `AsyncAgent`. The endpoint awaits `agent.aclose()` in a
`finally` block after successful runs, model errors, and request cancellation.
An owned agent shares one cleanup task across concurrent close calls and rejects
subsequent runs. Caller cancellation during cleanup waits for that task to settle
before propagating, including repeated cancellation and cleanup failures.
Cleanup failures are
logged by exception type; they do not replace a completed answer or the original
run failure, and raw provider messages are not logged.

Custom `AsyncAgent` instances default to `owns_model=False`. This permits a caller
to share one model across agents without the HTTP endpoint closing that model.
Ownership also applies inside the adapters: an adapter closes a SDK client it
created, while a client supplied through `client=...` remains caller-owned.
Callers must close shared clients at their own service or application shutdown.

```python
model = AsyncOpenAIChatCompletionsModel.from_env()
agent = AsyncAgent(model, build_default_registry(), owns_model=True)
try:
    run = await agent.run("Calculate 6 * 7")
finally:
    await agent.aclose()
```

## One deadline for an async run

The run computes one monotonic deadline instead of giving every step a fresh
wall-time allowance. Model calls wait for the smaller of their configured timeout
and the remaining budget. A per-model or upstream timeout reports
`model_timeout`; an elapsed run deadline reports `time_budget`. A provider's early
`TimeoutError` does not falsely imply the whole run budget was consumed. A late
model response cannot become a successful answer after the deadline.

Tool calls in a batch still execute concurrently. When the deadline expires, the
agent cancels unfinished waits and settles those tasks before returning. It keeps
successful results that completed earlier and adds a structured `RUN_TIME_BUDGET`
result for each cancelled wait, preserving every call/result pair in original
order. A cancelled wait has an unknown execution outcome, so its error details
explicitly mark `completion_unknown` and `attempt_count_unknown`; `attempts=0`
means no completed attempt count was available. Tools that never started are
marked separately. The model does not receive another turn after this stop.

External `CancelledError` propagates after child task cleanup. The HTTP endpoint
closes its owned model and does not commit that cancelled run's conversation.

These are cooperative time bounds. A coroutine that suppresses cancellation can
delay cleanup; synchronous context construction cannot be interrupted mid-call;
a synchronous tool already running through `asyncio.to_thread` can continue after
its wait is cancelled. Neither a timeout nor a cancelled HTTP request undoes a
side effect. Tool approval and idempotency policies remain necessary. The
synchronous `Agent` still checks wall time only between steps.

## Verification

```powershell
python -m unittest discover -s tests -p test_runtime_reliability.py -v
python -m unittest discover -s tests -v
python examples/demo.py
python examples/run_evals.py
```

The follow-up used MiniMax-M4 to review resource ownership. Its returned review
identified concurrent double-close and cancellation during cleanup; the shared
cleanup task and HTTP cancellation regression tests address those findings.
That received response reported 11,448 tokens. Two other review attempts timed
out without response usage; their billed usage is unknown, not zero. Requests
were not automatically retried.
The original [live protocol report](experiments/minimax-m4-2026-12-15.json) remains
an immutable first-round snapshot; later review calls are not included in its
usage totals.
