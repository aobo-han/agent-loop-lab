# Learning log

## 2026-09-14 - Agent loop V0.1 understanding and layered expansion

- Identified that V0.1 has only per-run append-only message history, no cross-run
  memory, no context trimming, and no real model behavior.
- Distinguished user conversation turns from internal agent/model steps.
- Reduced the design to user message -> model decision -> optional tool ->
  observation -> next step or final answer.
- Recognized that most apparent complexity comes from engineering contracts and
  safeguards around a small loop.
- Expanded the repository through V0.2-V0.5 to compare strict schemas, a provider
  adapter, evaluation, reliability, tracing, bounded memory, and an API.

Next learning target: independently modify one layer and explain the failure it is
designed to prevent, rather than memorizing every Python type annotation.

## 2026-09-15 - Agent loop V0.6-V0.10 hardening

- Separated complete conversation history from the token-limited model context.
- Added durable SQLite history, optimistic session versions, per-session
  coordination, and idempotent HTTP requests.
- Replaced string-only tool failures with stable error data and side-effect-safe
  retry rules.
- Added parallel tool batches while bounding steps, tool count, wall time, output,
  and approval of side effects.
- Separated long-term facts/preferences/goals from chat history; added scoped
  retrieval, provenance, confidence, expiry, and deletion.

Next learning target: choose one failure scenario (duplicate request, stale write,
unsafe retry, context overflow, or false memory), reproduce it with a test, and
explain which single protection stops it.

## 2026-12-15 - V0.11 MiniMax-M4 protocol experiment

- Kept the agent loop unchanged while adding synchronous/asynchronous Chat
  Completions adapters alongside the original Responses implementation.
- Tested real tool requests, call IDs, structured observations, and public final
  answers through the MiniMax-M4 relay; see `MINIMAX_M4.md` for the evidence.
- Separated received per-request usage from the relay's shared quota, and avoided
  counting reasoning tokens twice.
- Added opt-in reproducible live probes while keeping CI deterministic and free
  of credentials and model calls.

Next learning target: compare a direct model answer with a verified tool result,
then inspect how a failed tool observation changes the model's next decision.
