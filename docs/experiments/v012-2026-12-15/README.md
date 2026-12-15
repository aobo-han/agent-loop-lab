# V0.12 experiment data index

This directory records the closed MiniMax-M4 primary experiment. Main is
complete; long is budget-limited. It is an original synthetic benchmark inspired
by nine papers, not their reproduction or a claim of general equivalence.

## Run inventory

|Run|Status|Planned|Observed|Unobserved|
|---|---|---:|---:|---:|
|main|complete|1,440|1,440|0|
|long|budget_limited|1,152|1,150|2|

The two unobserved long task IDs are:

- `structured_record-20261218-0095-d2048__full__r1`
- `structured_record-20261218-0095-d2048__full__r2`

Observed first-attempt denominators retain failed and unknown-charge attempts.
The scored record is the first dispatched attempt; retries never replace it.

## Artifacts

- [Reported metrics](reported-metrics.json)
- [Nine-paper provenance](paper-provenance.json)
- [Main compact snapshot](main-snapshot.json)
- [Long compact snapshot](long-snapshot.json)
- [Main scored runs](main-scores.jsonl), including public content
- [Long scored runs](long-scores.jsonl), including public content
- [Public reviews](public-reviews.json); some responses were recovered from failed streams
- [Execution notes](execution-notes.json)
- [Quota](quota.json); orchestration refreshes it after all calls, so final used and remaining quota are not stated here

## Validation and limits

Recorded validation: 247 offline unit tests and 3/3 deterministic evals passed;
current code commits were pushed and CI passed. Evidence retention is measured
on frozen request payloads, not confirmed model receipt. `pass^k` means all k
repeats succeeded, not `pass@k`; repeat independence is unverified because
provider sampling defaults were used. The gateway address changed during
collection, checkpoint fingerprints do not bind endpoint identity, and backend
identity was not independently attested. Results are descriptive, not causal or
production-readiness evidence.