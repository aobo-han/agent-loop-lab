"""Build original synthetic context tasks and a separate, hidden oracle file."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab.research_evaluation import STRATEGIES, generate_cases, make_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=120)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--pilot", action="store_true", help="Select 8 balanced cases spanning all families, languages, and positions")
    selection.add_argument("--case-indices", type=int, nargs="+", help="Freeze an explicit subset of generated case indices")
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--input-budget", type=int, default=1000)
    parser.add_argument("--distractors", type=int, default=64, help="Irrelevant records per case; 512 creates a long-context stratum")
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/research-evals"))
    args = parser.parse_args()
    indices = (0, 5, 10, 15, 28, 33, 50, 71) if args.pilot else args.case_indices
    if indices and (min(indices) < 0 or len(set(indices)) != len(indices)):
        parser.error("case indices must be unique nonnegative integers")
    cases = generate_cases(max(args.count, max(indices) + 1) if indices else args.count,
                           seed=args.seed, distractors=args.distractors)
    if indices:
        cases = tuple(cases[index] for index in indices)
    tasks, requests = make_tasks(cases, strategies=args.strategies, repeats=args.repeats, input_budget=args.input_budget)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("tasks.jsonl", tasks), ("requests.jsonl", requests),
                       ("oracles.jsonl", [case.oracle() for case in cases]),
                       ("cases.jsonl", [asdict(case) for case in cases])):
        (args.output_dir / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    manifest = {"schema_version": 1, "benchmark": "agent-loop-lab synthetic context evaluation",
                "reproduces_published_benchmark": False, "seed": args.seed,
                "case_count": len(cases), "task_count": len(tasks), "repeats": args.repeats,
                "strategies": args.strategies, "input_budget": args.input_budget, "distractor_count": args.distractors,
                "case_indices": [case.metadata["index"] for case in cases],
                "oracle_file": "oracles.jsonl", "tasks_file": "tasks.jsonl",
                "runner_manifest_file": "runner-manifest.json"}
    (args.output_dir / "runner-manifest.json").write_text(
        json.dumps({"version": 1, "tasks": tasks, "sources": []}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest["artifact_sha256"] = {name: sha256((args.output_dir / name).read_bytes()).hexdigest()
                                   for name in ("tasks.jsonl", "oracles.jsonl", "runner-manifest.json")}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
