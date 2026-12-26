"""Opt-in MiniMax experiment; never imported by the offline test suite to call a model."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab import AsyncAgent, RunBudget, build_default_registry
from agent_loop_lab.chat_model import AsyncOpenAIChatCompletionsModel
from agent_loop_lab.gateway_usage import fetch_token_usage


CASES = {
    "direct": ("不要调用工具，只回复：收到", {}, ()),
    "calculator": (
        "必须调用 calculator 计算 6 * 7，最后只回复计算结果。",
        {"calculator": "42"}, ("42",),
    ),
    "two-tools": (
        "请在同一轮调用两个独立工具：用 calculator 计算 6 * 7；"
        "用 word_count 统计 'one two three' 的词数。最后报告两个结果。",
        {"calculator": "42", "word_count": "3"}, ("42", "3"),
    ),
}


class ObservedModel:
    def __init__(self, model):
        self.model = model
        self.tool_batch_sizes = []

    async def respond(self, messages, tools):
        response = await self.model.respond(messages, tools)
        self.tool_batch_sizes.append(len(response.requested_tool_calls()))
        return response


def score_run(case_id, run):
    _, expected_tools, expected_numbers = CASES[case_id]
    observations = [message.tool_result for message in run.messages if message.role == "tool"]
    reasons = []
    if run.stop_reason != "final_answer":
        reasons.append(f"stop_reason={run.stop_reason}")
    if sorted(item.name for item in observations if item) != sorted(expected_tools):
        reasons.append("unexpected tools or missing tool execution")
    for item in observations:
        if item is None or not item.ok or item.content != expected_tools.get(item.name):
            reasons.append("incorrect or failed tool observation")
    answer = run.answer or ""
    if case_id == "direct" and answer.strip() != "收到":
        reasons.append("direct reply did not match")
    if any(re.search(rf"(?<!\d){number}(?!\d)", answer) is None for number in expected_numbers):
        reasons.append("answer did not include the expected results")
    return reasons


async def run_cases(case_ids):
    results = []
    for case_id in case_ids:
        model = AsyncOpenAIChatCompletionsModel.from_env()
        observed = ObservedModel(model)
        started = perf_counter()
        try:
            run = await AsyncAgent(
                observed, build_default_registry(), model_timeout_seconds=120,
                budget=RunBudget(max_steps=3, max_tool_calls=4, max_wall_time_seconds=180),
            ).run(CASES[case_id][0])
            reasons = score_run(case_id, run)
            results.append({
                "case_id": case_id, "passed": not reasons, "reasons": reasons,
                "answer": run.answer, "stop_reason": run.stop_reason, "steps": run.steps,
                "tool_batch_sizes": observed.tool_batch_sizes,
                "tools": [
                    {"name": m.tool_result.name, "ok": m.tool_result.ok, "result": m.tool_result.content}
                    for m in run.messages if m.tool_result is not None
                ],
                "elapsed_seconds": round(perf_counter() - started, 3),
                "usage": model.total_usage, "request_count": model.request_count,
            })
        finally:
            await model.close()
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usage-only", action="store_true", help="Free quota query; no model request")
    parser.add_argument("--case", choices=[*CASES, "all"], default="calculator")
    parser.add_argument("--output", type=Path, help="Save a JSON report without credentials or reasoning")
    args = parser.parse_args()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    try:
        before = fetch_token_usage(base_url, api_key)
        report = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "quota_before": before}
        if not args.usage_only:
            if before["status"] != "active" or before["remaining_tokens"] == 0:
                raise RuntimeError("Gateway token is exhausted or destroyed")
            if os.getenv("OPENAI_MODEL", "").lower().replace("-", "") != "minimaxm4":
                raise ValueError("Set OPENAI_MODEL=MiniMax-M4 for this gateway experiment")
            report["model"] = "MiniMax-M4"
            report["cases"] = asyncio.run(run_cases(list(CASES) if args.case == "all" else [args.case]))
            try:
                report["quota_after"] = fetch_token_usage(base_url, api_key)
            except Exception as exc:
                report["quota_after_error"] = type(exc).__name__
        rendered = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0 if all(case["passed"] for case in report.get("cases", [])) else 1
    except Exception as exc:
        # SDK exceptions can include response bodies; keep failures secret-free.
        print(f"Experiment failed ({type(exc).__name__}); check network, configuration and quota.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
