# V0.12 experiment data index

The MiniMax-M4 experiment closed on 15 December 2026. The main run finished
and the expanded long run reached its budget limit. See the
[research notes](../../RESEARCH_V012.md) for the four synthetic task families,
the measured settings and the differences from current runner defaults.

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
- [Expansion from 24 to 96 long cases](expansion-record.json)
- [Shared gateway quota snapshot](quota.json), recorded at 15:23 UTC on 15 December 2026
- Exploratory pilot summaries: [before](research-pilot-v1-summary.json) and [after](research-pilot-v2-summary.json)

## Offline check

Run the following Python from the repository root with the project dependencies
installed (verified on Python 3.11.9). It rebuilds one case at a time, checks each observed request's
message digest, scores public answers against regenerated oracles and compares
the aggregate statistics. No API key, model call or raw checkpoint is needed.

```python
import json
import sys
from pathlib import Path

sys.path.insert(0, "src")
from agent_loop_lab.research_evaluation import (
    generate_cases, make_tasks, score_answer, summarize_runs,
)

data = Path("docs/experiments/v012-2026-12-15")
report = json.loads((data / "reported-metrics.json").read_text(encoding="utf-8"))
missing = []
for name in ("main", "long"):
    plan = report[name]["manifest"]
    cases = generate_cases(plan["case_count"], seed=plan["seed"],
                           distractors=plan["distractor_count"])
    with (data / f"{name}-scores.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    by_id = {row["task_id"]: row for row in rows}
    assert len(by_id) == len(rows)
    for case in cases:
        tasks, _ = make_tasks([case], strategies=plan["strategies"],
                              repeats=plan["repeats"], input_budget=plan["input_budget"])
        for task in tasks:
            row = by_id.pop(task["id"], None)
            if row is None:
                missing.append(task["id"])
                continue
            assert row["payload_sha256"] == task["metadata"]["payload_sha256"]
            ok = row["status"] == "completed" and row["finish_reason"] == "stop"
            answer = row["public_content"] if ok and not row["transport_error"] else None
            score = score_answer(case.oracle(), answer, task["messages"])
            assert all(row[k] == v for k, v in score.items()), task["id"]
    assert not by_id
    summary = summarize_runs(rows, repeats=plan["repeats"], strategies=plan["strategies"],
                             planned_case_ids=[c.case_id for c in cases], seed=plan["seed"])
    snapshot = json.loads((data / f"{name}-snapshot.json").read_text(encoding="utf-8"))
    assert all(snapshot["summary"][k] == v for k, v in summary.items())
    print(name, summary["observed_count"], summary["complete_paired_cases"])
assert sorted(missing) == sorted(report["unobserved_task_ids"])
```

Expected output: `main 1440 120` and `long 1150 95` (observed attempts and
complete paired cases). The snapshots reference source checkpoints by hash;
those raw event logs are not in this directory. This check cannot independently
establish dispatch order, endpoint identity or billing.

## Validation and limits

The [execution notes](execution-notes.json) record 247 passing offline tests
and 3/3 deterministic evaluations at collection time. These are historical
counts, not a CI result for a later checkout. Evidence retention is measured
on frozen request payloads, not confirmed model receipt. `pass^k` means all k
repeats succeeded, not `pass@k`; repeat independence is unverified because
provider sampling defaults were used. The gateway address changed during
collection, checkpoint fingerprints do not bind endpoint identity, and backend
identity was not independently attested. Results are descriptive, not causal or
production-readiness evidence.
