"""Run a finite public-paper/code analysis manifest with resumable checkpoints."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab.research_runner import ResearchConfig, load_manifest, run_research


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--budget-tokens", type=int, default=1_500_000)
    parser.add_argument("--reserve-tokens", type=int, default=100_000)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--rpm", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--heartbeat", type=float, default=30)
    parser.add_argument("--retry-unknown", action="store_true", help="Explicitly allow duplicate-billing risk on interrupted requests")
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and print reservations without contacting the gateway")
    args = parser.parse_args()
    try:
        config = ResearchConfig(concurrency=args.concurrency, rpm=args.rpm, max_tokens=args.max_tokens,
                                timeout_seconds=args.timeout, budget_tokens=args.budget_tokens,
                                reserve_tokens=args.reserve_tokens, heartbeat_seconds=args.heartbeat,
                                retry_unknown=args.retry_unknown)
        tasks = load_manifest(args.manifest)
        if args.dry_run:
            print(json.dumps({"tasks": len(tasks), "reservations": {task.task_id: task.reservation(config) for task in tasks}}, indent=2))
            return 0
        summary = asyncio.run(run_research(
            tasks, config, args.checkpoint, api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", ""),
            on_event=lambda event: print(json.dumps(event, ensure_ascii=False), flush=True),
        ))
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["completed"] == summary["tasks"] else 1
    except KeyboardInterrupt:
        print("Stopped; unresolved attempts remain unknown-charge until reviewed.", file=sys.stderr)
        return 130
    except Exception as exc:
        # Upstream exceptions and arbitrary manifest values can contain secrets.
        print(f"Research runner failed ({type(exc).__name__}); inspect configuration and checkpoint.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
