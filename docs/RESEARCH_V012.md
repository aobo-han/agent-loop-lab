# V0.12 research notes

## Scope and references

V0.12 is inspired engineering, not a reproduction of a published benchmark or
an equivalent implementation of a paper's model-based context manager. Its
synthetic tasks and oracles are original to this repository.

Verified references dated 14 December 2026:

- [Testing Context Compression for Long AI Agent Runs](https://arxiv.org/abs/2612.22551)
- [Endless-Harness](https://arxiv.org/abs/2612.22220)
- [LangState](https://arxiv.org/abs/2612.21429)

These papers motivate payload-aware selection, evidence/archive discipline, and
time-aware correction history. Their reported results are not rerun here.

## Context selection

`AGENT_CONTEXT_STRATEGY` accepts `recent` or `evidence`; `recent` is the
default. Both use `ContextManager`'s approximate input budget. For supplied
messages, it counts ordinary content; tool-call name, call ID, and JSON
arguments; or `ToolResult.to_observation()` for tool messages, plus a fixed
per-message allowance. Supplied tool-schema JSON is also counted. The estimate
omits caller-injected instructions, adapter/provider-specific framing, and
provider tokenization. `reserved_output_tokens` is only a local reserve. The
estimate is not a hard cap on provider-billed tokens.

System/developer units and every complete unit at or after the latest user
message are mandatory. Instructions, current user text, and executed tool
arguments are not rewritten. If mandatory content is too large, only tool
observations may be shortened; if it still cannot fit, `ContextBudgetError` is
raised. Earlier user messages are not automatically protected.

`recent` keeps the newest fitting units and may add a bounded extractive
summary as untrusted user-role context. `evidence` is opt-in: it ranks older
supported units lexically against the query (the latest user text by default),
breaks ties toward recency, and restores selected units to source order. If an
old call/result pair is too large, a successful dict/list tool result may be
replaced by complete query-ranked records. The call stays unchanged. Each
record carries an RFC 6901 JSON Pointer into the original `result.data`; no
record is partially clipped. This is deterministic keyword selection, not
semantic retrieval.

`ContextSelection.source_indices` indexes the exact message sequence passed to
that `build()` call. They are not stable archive IDs and do not describe
generated memory or summary messages.

## Temporal memory revisions

`remember` creates a root version; `revise` creates a new ID linked by
`supersedes_id`. `effective_at` is inclusive, `expires_at` is exclusive, and
timestamps must be offset-aware and compare in UTC. A revision amends the predecessor's expiry at `effective_at`; linked versions remain available for audit only while retained, and records can be deleted or evicted. The successor inherits the predecessor's prior expiry, so an expired successor cannot revive the predecessor. Search and list
accept an explicit `as_of` (defaulting to current UTC); owner scoping is
partitioning, not authentication. See
[docs/MEMORY_REVISIONS.md](MEMORY_REVISIONS.md) for storage, conflict, deletion,
capacity, and HTTP details.

## Build, run, and score

These are the repository's actual CLIs. Builds and scoring are network-free;
only a live runner call contacts the configured gateway.

```bash
python examples/build_research_evals.py --count 120 --seed 20261216 --repeats 3 --input-budget 1000 --distractors 64 --strategies full recent query_evidence no_context --output-dir artifacts/research-evals
python examples/build_research_evals.py --count 96 --seed 20261218 --repeats 3 --input-budget 1000 --distractors 2048 --strategies full recent query_evidence no_context --output-dir artifacts/research-evals-long
python examples/run_research.py --manifest artifacts/research-evals/runner-manifest.json --checkpoint artifacts/research-evals/checkpoint.jsonl --dry-run
python examples/run_research.py --manifest artifacts/research-evals/runner-manifest.json --checkpoint artifacts/research-evals/checkpoint.jsonl
python examples/score_research_evals.py --experiment-dir artifacts/research-evals --checkpoint artifacts/research-evals/checkpoint.jsonl --output-dir artifacts/research-evals/scores
```

Use the `research-evals-long` paths for the extra-long run. It was expanded from 24 to 96 cases (72 additional), with fixed case indices `0..95`, seed 20261218, 2,048 noise distractors per case, four strategies, and three repeats. Existing payloads are unchanged; the expansion was due to quota, not filtering outcomes. The main experiment remains 120 cases × 4 strategies × 3 repeats with seed 20261216. The builder writes
tasks, requests, cases, a separate oracle file, and manifests. The runner
manifest does not contain the oracle. The experiment manifest sets
`reproduces_published_benchmark` to `false` and records SHA-256 hashes for the
tasks, oracle, and runner manifest; scoring refuses a changed frozen artifact.
A checkpoint is resumable. `--dry-run` validates the manifest and prints local
reservations without contacting the gateway. Live runs read `OPENAI_API_KEY`
and `OPENAI_BASE_URL`.

Runner defaults are a 1,500,000-token local budget, 100,000-token reserve,
concurrency 6, 50 RPM, 32,768 maximum tokens, 900-second timeout, and
30-second heartbeat. These controls do not reserve gateway quota. The gateway originally advertised a 10,000,000-token quota, but its live quota was raised to 30,000,000 tokens, and the user explicitly authorized extending the work to that 30,000,000-token quota. Quotas are queried, not assumed. The gateway also advertises 60 RPM and 8 concurrent requests; exhaustion permanently destroys its token. Do not launch parallel experiments
with the same key.

## Quota, attempts, and statistics

`reported_usage_all_attempts` sums every dispatched attempt. The usual total is
`prompt_tokens + completion_tokens`; `reasoning_tokens` is already included in
completion tokens and is reported separately, never added again. Raw checkpoints keep missing usage as `null`/unknown. Summary aggregation contributes zero for missing numeric usage, which is not evidence of zero charge. An incomplete, zero-only usage payload for a failed attempt is treated as unknown. A lost response can still be charged locally unseen. The relay's
`/token/usage` endpoint is the quota authority; it is not a standard OpenAI
endpoint. `--retry-unknown` explicitly permits duplicate-billing risk for an
interrupted request.

The scored record is the first dispatched attempt for each task. A failed,
unfinished, or unknown first attempt remains a failure in the observed
denominator; a retry is an additional diagnostic attempt and never replaces it.
Undispatched tasks remain visible in planned/unobserved counts. Paired analysis
uses only cases complete across the compared strategies and does not impute a
missing cell.

The case is the statistical cluster. Repeats are nested within cases rather
than treated as independent cases. Complete-case success rates, `pass_k`
estimates, and paired differences are formed at case level, and bootstrap
intervals resample case clusters (default 2,000 samples with the manifest
seed). Observed counts and success rates, family summaries, field/evidence
means, stale-answer counts, and transport-failure counts remain run-level
descriptive statistics. Reports retain planned, observed, and unobserved
counts, complete paired cases, family results, field/evidence measures,
stale answers, transport failures, `pass_k`, and attempt/usage diagnostics.

## Exploratory pilot and pending runs

The supplied before/after pilot uses the same eight case IDs. Before, all 32
tasks were observed: `full` 8/8, `recent` 3/8, `query_evidence` 6/8, and
`no_context` 0/8. Its case-clustered paired differences were full minus recent
0.625 (95% CI 0.25 to 0.875), query evidence minus recent 0.375 (0.0 to 0.75),
and no context minus recent -0.375 (-0.75 to -0.125). After, only
`query_evidence` was run on those cases and passed 8/8, so the after checkpoint
has no paired-strategy comparison. This eight-case pilot is exploratory and
does not establish a general or causal effect.

The main 120-case × 4-strategy × 3-repeat run with seed 20261216 and the expanded extra-long 96-case × 4-strategy × 3-repeat run with seed 20261218 and 2,048 noise distractors per case remain pending. No final
main or extra-long results are stated here. Add only verified final results
after this marker:

<!-- FINAL_RESEARCH_RESULTS -->