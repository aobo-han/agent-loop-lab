# V0.12 research notes

## Scope and references

The experiment measures exact JSON answers on four synthetic task families:
lookup, multiple facts, corrections and structured records. It tests context
selection for individual requests, not a full agent run or memory-store
performance. The tasks and scoring oracles are original to this repository.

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
timestamps must be offset-aware and compare in UTC. A revision closes the
predecessor at `effective_at`. The successor inherits the previous expiry;
its expiration does not revive the predecessor. Deleted or evicted versions
are no longer available for audit. Search and list
accept an explicit `as_of` (defaulting to current UTC); owner scoping is
partitioning, not authentication. See
[docs/MEMORY_REVISIONS.md](MEMORY_REVISIONS.md) for storage, conflict, deletion,
capacity, and HTTP details.

## Verify the published results

Collection closed on 15 December 2026. The [offline check](experiments/v012-2026-12-15/README.md#offline-check)
rebuilds the requests and compares all 2,590 observed first-attempt scores
with the published rows. It needs neither credentials nor a gateway.

Both runs used four strategies and three repeats per case. The main run used
120 cases with 64 distractors each (seed 20261216). The run labelled `long`
here is the expanded **extra-long** stratum: 96 cases, indices 0–95, with 2,048
distractors each (seed 20261218). The [expansion record](experiments/v012-2026-12-15/expansion-record.json)
documents the increase from 24 to 96 cases when quota became available. The
original requests stayed unchanged and selection used fixed indices, not
answer quality.

Only `recent` and `query_evidence` had the same local input estimate limit
(1,000 tokens). Both disabled summary and memory injection. The `full`
control included the full history; `no_context` supplied only the query.
Equal estimated limits do not imply equal provider token counts.

## Build a new experiment

These commands build local manifests and preview reservations. The dry run
does not dispatch requests or create a scored checkpoint.

```bash
python examples/build_research_evals.py --count 120 --seed 20261216 --repeats 3 --input-budget 1000 --distractors 64 --strategies full recent query_evidence no_context --output-dir artifacts/research-evals
python examples/build_research_evals.py --count 96 --seed 20261218 --repeats 3 --input-budget 1000 --distractors 2048 --strategies full recent query_evidence no_context --output-dir artifacts/research-evals-long
python examples/run_research.py --manifest artifacts/research-evals/runner-manifest.json --checkpoint artifacts/research-evals/checkpoint.jsonl --max-tokens 16384 --dry-run
```

The [historical requests](experiments/v012-2026-12-15/execution-notes.json)
used MiniMax-M4, streaming with usage reporting, a 900-second timeout and
`max_tokens=16384`. The runner defaults to **32,768** maximum tokens, a
1,500,000-token local budget, a 100,000-token reserve, concurrency 6, 50 RPM,
a 900-second timeout and a 30-second heartbeat. The 30,000,000-token quota in
the historical snapshot covered a shared gateway credential. It was neither
a per-run budget nor a promise of capacity for a new run. The defaults do
not reconstruct the historical dispatch schedule or guarantee a complete run.

For a **new live run**, configure `OPENAI_API_KEY` and `OPENAI_BASE_URL`,
choose a local budget with `--budget-tokens`, and omit `--dry-run`. Use the
`research-evals-long` directory for the expanded stratum. The runner can
resume its own checkpoint. Its manifest excludes the oracle. To score that
checkpoint offline, use the matching experiment directory; the scorer checks
the hashes of the tasks, oracle and runner manifest before scoring.

```bash
python examples/score_research_evals.py --experiment-dir artifacts/research-evals --checkpoint artifacts/research-evals/checkpoint.jsonl --output-dir artifacts/research-evals/scores
```

## Quota, attempts, and statistics

`reported_usage_all_attempts` sums every dispatched attempt. The usual total is
`prompt_tokens + completion_tokens`; `reasoning_tokens` is already included in
completion tokens and is reported separately, never added again. Missing
usage remains unknown even when the numeric summary adds zero. An incomplete
zero-only usage payload for a failed attempt is treated as unknown. The relay's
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

## Exploratory pilot and final results

The supplied before/after pilot uses the same eight case IDs. Before, all 32
tasks were observed: `full` 8/8, `recent` 3/8, `query_evidence` 6/8, and
`no_context` 0/8. Its case-clustered paired differences were full minus recent
0.625 (95% CI 0.25 to 0.875), query evidence minus recent 0.375 (0.0 to 0.75),
and no context minus recent -0.375 (-0.75 to -0.125). After, only
`query_evidence` was run on those cases and passed 8/8, so the after checkpoint
has no paired-strategy comparison. This eight-case pilot is exploratory and
does not establish a general or causal effect.

<!-- FINAL_RESEARCH_RESULTS -->

### Final measured results

This is an original synthetic benchmark inspired by the nine papers in the
[provenance record](experiments/v012-2026-12-15/paper-provenance.json), not a
reproduction of their benchmarks or evidence of general equivalence.

Main observed all 1,440 planned tasks. Long stopped at its budget limit
after 1,150 of 1,152 tasks; both unobserved tasks belong to `full`.
No additional attempts were recorded. Main recorded 1,416
completed, 19 failed, and 5 unknown-charge first attempts; long recorded 1,132,
10, and 8. Failed and unknown first attempts remain in the observed strict
success denominators.

|Run|Strategy|Strict first-attempt success|Run rate|Complete-case rate [95% CI]|pass^1/pass^3|
|---|---|---:|---:|---:|---:|
|main|full|342/360|0.950|0.950 [0.917,0.978]|0.950/0.908|
|main|recent|130/360|0.361|0.361 [0.278,0.450]|0.361/0.358|
|main|query_evidence|341/360|0.947|0.947 [0.917,0.975]|0.947/0.892|
|main|no_context|0/360|0.000|0.000 [0.000,0.000]|0.000/0.000|
|long|full|273/286|0.955|0.954 [0.916,0.986]|0.954/0.916|
|long|recent|54/288|0.188|0.189 [0.116,0.263]|0.189/0.189|
|long|query_evidence|275/288|0.955|0.965 [0.944,0.986]|0.965/0.905|
|long|no_context|0/288|0.000|0.000 [0.000,0.000]|0.000/0.000|

Run rates are run-level descriptive statistics. Complete-case rates and paired
differences are case-level; intervals resample case clusters. There are 120
main and 95 long complete paired cases.

Paired differences (case-level mean [95% CI]) were main: full minus recent
0.589 [0.503,0.669], query_evidence minus recent 0.586 [0.503,0.667], and
no_context minus recent -0.361 [-0.450,-0.275]; long: 0.765 [0.681,0.846],
0.775 [0.695,0.853], and -0.189 [-0.274,-0.116], respectively.

`pass^k` is the case-level estimate that all k repeats succeeded, not
`pass@k`. Repeat independence is unverified: provider sampling defaults were
used, with temperature, `top_p`, and seed not explicitly set.

Mean frozen-payload evidence retention for full/recent/query_evidence/no_context
was 1.000/0.392/1.000/0.000 in main and 1.000/0.188/1.000/0.000 in long. This
measures the frozen request payload, not confirmed receipt by the model.

Provider-reported received prompt tokens with known usage were:

|Strategy|Main mean (range;n)|Long mean (range;n)|
|---|---|---|
|full|3,015.27 (2,728–3,384;359)|85,162.17 (74,708–98,605;282)|
|recent|1,483.85 (263–2,286;358)|1,485.23 (264–2,337;287)|
|query_evidence|1,893.06 (1,585–2,286;359)|1,885.93 (1,557–2,317;287)|
|no_context|269.96 (260–282;358)|269.87 (259–282;286)|

Five main and eight long attempts lacked total usage; missing usage remains
`null`/unknown. Summary aggregation contributes zero for missing numeric usage,
which is not evidence of zero charge; a lost response can still be charged
unseen. `reasoning_tokens` is already included in completion tokens and is not
added again.

### Limits

The gateway address changed during collection. Checkpoint fingerprints do
not bind endpoint identity, and backend identity was not independently
attested. These results are descriptive for this synthetic setup, not causal or
production-readiness evidence. See the [data
index](experiments/v012-2026-12-15/README.md) for artifacts, validation, and
the recorded quota snapshot.
