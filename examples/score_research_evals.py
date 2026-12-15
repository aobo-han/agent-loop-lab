"""Score a research checkpoint against hidden synthetic evaluation oracles."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab.research_evaluation import score_checkpoint, summarize_runs


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    args = parser.parse_args()
    manifest = json.loads((args.experiment_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    for name, expected in manifest.get("artifact_sha256", {}).items():
        if sha256((args.experiment_dir / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen experiment artifact changed: {name}")
    tasks = read_rows(args.experiment_dir / manifest["tasks_file"])
    oracles = read_rows(args.experiment_dir / manifest["oracle_file"])
    records, diagnostics = score_checkpoint(tasks, oracles, read_rows(args.checkpoint))
    summary = summarize_runs(records, repeats=manifest["repeats"], strategies=manifest["strategies"],
                             planned_case_ids=[oracle["case_id"] for oracle in oracles],
                             bootstrap_samples=args.bootstrap_samples, seed=manifest["seed"])
    summary.update({"benchmark": manifest["benchmark"], "reproduces_published_benchmark": False,
                    "seed": manifest["seed"], "checkpoint_diagnostics": diagnostics})
    output_dir = args.output_dir or args.experiment_dir / "scores"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scores.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
