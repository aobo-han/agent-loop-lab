# Memory revisions

`InMemoryLongTermMemoryStore` and `SQLiteLongTermMemoryStore` expose the same owner-scoped API: `remember`, `get`, `revise`, `search`, `list`, and `forget`. `remember` creates a root version and rejects `supersedes_id`; only `revise` creates a linked version. `search` and `list` return versions valid at the requested instant. `get` returns one exact version, including inactive versions, for audit.

## Validity and revision semantics

A version is live when its start is at or before `as_of` and its expiry is absent or strictly after `as_of`. Its start is `valid_from`, or `created_at` when `valid_from` is NULL. Each interval is half-open, `[start, expires_at)`: it is absent before the start, present at the start, present before expiry, and absent at and after expiry.

`revise` sets the predecessor's `expires_at` and the successor's `valid_from` to the same `effective_at`. The predecessor is therefore live before that instant; the successor is live exactly at and after it, until its inherited expiry, if any. `effective_at` cannot precede the predecessor's start or be at or after its expiry. All timestamps, including `as_of` and `effective_at`, must include `Z` or an offset and are compared in UTC. Omitted `as_of` means current UTC time.

Revision is not an in-place overwrite. The predecessor remains available through `get`, with only its expiry changed, and unrelated memories are untouched. The successor gets a new ID, content, creation time, source IDs, `valid_from`, and `supersedes_id`; it preserves owner, category, and confidence. Source IDs are exactly those passed to `revise` (empty by default), not inherited. The successor inherits the predecessor's `expires_at`, so revision cannot extend a deadline. Each owner/predecessor pair permits one successor. A missing or already-superseded predecessor raises `MemoryRevisionConflictError`; revising a successor can form a chain.

## Storage and boundaries

SQLite initialization creates the table and additively adds nullable `valid_from` and `supersedes_id` columns to V0.10/V0.11 schemas. Existing rows remain intact; NULL `valid_from` means validity begins at `created_at`. It also creates an owner index and a partial unique index on `(owner_id, supersedes_id)`.

Capacity counts every stored version. The in-memory default is 10,000: `remember` evicts the oldest insertion when over capacity, while `revise` refuses at capacity without eviction. Eviction is non-cascading. SQLite has no built-in capacity or eviction.

`forget` deletes one exact `(owner_id, memory_id)` without cascading, so a surviving successor can retain a dangling `supersedes_id`. For one owner, an ID cannot be reused while its record exists or any surviving revision references it; once both are gone, reuse is allowed. The same ID can coexist for different owners.

Owner scoping is data partitioning, not authentication or authorization. HTTP treats `session_id` as the owner, so a trusted layer must bind sessions to callers. `source_event_ids` are syntax-validated, caller-supplied labels (at most 20); the store neither resolves nor verifies events, so they are not proof of provenance.

## HTTP

- `POST /v1/sessions/{session_id}/memories` creates a root memory.
- `GET /v1/sessions/{session_id}/memories?query=&limit=20&as_of=...` lists or searches live memories; `limit` must be 1-100.
- `GET /v1/sessions/{session_id}/memories/{memory_id}` returns an exact version, including inactive ones, or `404`.
- `POST /v1/sessions/{session_id}/memories/{memory_id}/revisions` accepts `content`, optional `effective_at`, and `source_event_ids`. It returns `201`; store validation is `400`, conflicts are `409`, and request-schema failures are `422`.
- `DELETE /v1/sessions/{session_id}/memories/{memory_id}` deletes one exact version and reports whether it existed.

## Runnable example

```python
from datetime import datetime, timedelta, timezone
from agent_loop_lab.long_term_memory import (
    InMemoryLongTermMemoryStore,
    MemoryRecord,
)

now = datetime.now(timezone.utc)
change = now + timedelta(days=1)
expiry = now + timedelta(days=2)
store = InMemoryLongTermMemoryStore()
old = store.remember(MemoryRecord(
    owner_id="alice", category="fact", content="Deploy Tuesday",
    created_at=now.isoformat(), valid_from=now.isoformat(),
    expires_at=expiry.isoformat(),
))
new = store.revise(
    "alice", old.memory_id, content="Deploy Wednesday",
    effective_at=change.isoformat(), source_event_ids=("event-2",),
)

def live(when):
    return [record.content for record in store.list("alice", as_of=when.isoformat())]

before = change - timedelta(seconds=1)
after = change + timedelta(seconds=1)
assert live(before) == ["Deploy Tuesday"]
assert live(change) == ["Deploy Wednesday"]
assert live(after) == ["Deploy Wednesday"]
assert live(expiry) == []
assert store.get("alice", old.memory_id).expires_at == change.isoformat()
assert new.expires_at == expiry.isoformat()
assert new.supersedes_id == old.memory_id
```

Inspiration: [arXiv:2612.21429](https://arxiv.org/abs/2612.21429). This guide describes agent-loop-lab's implementation; it is not a reproduction of that work.
