from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab.research_runner import (
    Checkpoint, Clock, RateLimiter, ResearchConfig, ResearchTask, StreamResult,
    StreamingChatTransport, checkpoint_lock, load_manifest, run_research,
)


def task(index=0):
    return ResearchTask(f"task-{index}", "paper_analysis", ({"role": "user", "content": "Compare the cited methods and their limitations."},))


class FakeClock(Clock):
    def __init__(self):
        self.time = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.time

    async def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.time += seconds
        await asyncio.sleep(0)


class FakeGateway:
    def __init__(self, remaining=10_000_000):
        self.used = 0
        self.initial = remaining
        self.quota_active = 0
        self.max_quota_active = 0

    async def quota(self):
        self.quota_active += 1
        self.max_quota_active = max(self.max_quota_active, self.quota_active)
        await asyncio.sleep(0)
        self.quota_active -= 1
        return {"status": "active", "quota_tokens": self.initial, "used_tokens": self.used,
                "remaining_tokens": self.initial - self.used, "request_count": 0}


class FakeTransport:
    def __init__(self, gateway, result=None):
        self.gateway = gateway
        self.calls = []
        self.active = 0
        self.maximum_active = 0
        self.result = result or StreamResult(content="Public research result", finish_reason="stop",
                                            usage={"prompt_tokens": 100, "completion_tokens": 100,
                                                   "total_tokens": 200, "reasoning_tokens": 80})

    async def request(self, research_task, config):
        self.calls.append(research_task.task_id)
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        # Yield enough turns for all workers to be admitted without sleeping.
        for _ in range(20):
            await asyncio.sleep(0)
        self.active -= 1
        self.gateway.used += (self.result.usage or {}).get("total_tokens") or 0
        return self.result


class ManifestTests(unittest.TestCase):
    def test_real_context_hash_and_messages_file_are_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paper.txt").write_text("Actual paper evidence", encoding="utf-8")
            (root / "messages.json").write_text(json.dumps([{"role": "user", "content": "Compare limitations"}]))
            manifest = {"version": 1, "sources": [{"id": "paper", "path": "paper.txt", "title": "Study", "url": "https://example.org/paper"}],
                        "tasks": [{"id": "compare", "kind": "paper_comparison", "messages_file": "messages.json", "context_source_ids": ["paper"]}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            loaded = load_manifest(root / "manifest.json")[0]
            self.assertIn("Actual paper evidence", loaded.messages[0]["content"])
            self.assertIn("Compare limitations", loaded.messages[0]["content"])
            self.assertEqual(len(loaded.sources[0]["sha256"]), 64)

    def test_empty_or_unclassified_tasks_and_context_secrets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.json"
            for research_task in ({"id": "x", "prompt": "consume tokens"},
                                  {"id": "x", "kind": "paper_analysis", "prompt": ""},
                                  {"id": "x", "kind": "code_review", "prompt": "sk-" + "x" * 30}):
                path.write_text(json.dumps({"version": 1, "tasks": [research_task]}))
                with self.assertRaises(ValueError):
                    load_manifest(path)

    def test_source_hash_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paper.txt").write_text("changed paper")
            manifest = {"version": 1, "tasks": [{"id": "x", "kind": "paper_analysis", "prompt": "Assess evidence",
                        "context_files": [{"path": "paper.txt", "sha256": "wrong"}]}]}
            (root / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "hash"):
                load_manifest(root / "manifest.json")


class CheckpointTests(unittest.TestCase):
    def test_incomplete_tail_is_repaired_but_middle_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "check.jsonl"
            path.write_bytes(b'{"event":"first"}\n{"event":')
            log = Checkpoint(path, "key")
            log.append("second")
            self.assertEqual([json.loads(line)["event"] for line in path.read_text().splitlines()], ["first", "second"])
            path.write_bytes(b'not-json\n{"event":"valid"}\n')
            with self.assertRaises(ValueError):
                Checkpoint(path, "key")

    def test_credentials_are_redacted_from_public_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "check.jsonl"
            log = Checkpoint(path, "configured-secret")
            log.append("attempt_finished", content="configured-secret and sk-" + "x" * 30)
            raw = path.read_text()
            self.assertNotIn("configured-secret", raw)
            self.assertNotIn("sk-", raw)

    def test_only_one_coordinator_can_own_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "check.jsonl"
            with checkpoint_lock(path):
                with self.assertRaises(RuntimeError):
                    with checkpoint_lock(path):
                        self.fail("Second coordinator acquired checkpoint")


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "research.jsonl"
        self.gateway = FakeGateway()

    async def run_tasks(self, tasks, config=None, transport=None):
        return await run_research(tuple(tasks), config or ResearchConfig(), self.path,
                                  api_key="test-api-key", base_url="http://gateway.test/v1",
                                  transport=transport or FakeTransport(self.gateway), quota_reader=self.gateway.quota,
                                  clock=FakeClock())

    async def test_concurrency_and_serial_quota_checks(self):
        transport = FakeTransport(self.gateway)
        summary = await self.run_tasks([task(index) for index in range(18)], transport=transport)
        self.assertEqual(summary["completed"], 18)
        self.assertEqual(transport.maximum_active, 6)
        self.assertEqual(self.gateway.max_quota_active, 1)
        self.assertEqual(summary["received_total_tokens"], 3600)
        self.assertEqual(summary["gateway_used_delta"], 3600)

    async def test_rate_limit_uses_rolling_window_without_wall_clock_waits(self):
        clock = FakeClock()
        limiter = RateLimiter(50, clock)
        starts = []
        for _ in range(121):
            await limiter.acquire()
            starts.append(clock.monotonic())
        for start in starts:
            self.assertLessEqual(sum(start <= other < start + 60 for other in starts), 50)
        self.assertEqual(clock.sleeps, [60, 60])

    async def test_in_flight_reservations_prevent_overspending(self):
        reservation = task().reservation(ResearchConfig())
        # Permit one reservation plus less than one request's received cost.
        config = ResearchConfig(budget_tokens=reservation + 100)
        transport = FakeTransport(self.gateway)
        summary = await self.run_tasks([task(index) for index in range(6)], config, transport)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(summary["not_attempted"], 5)

    async def test_gateway_tail_reserve_stops_before_sending(self):
        self.gateway = FakeGateway(remaining=110_000)
        transport = FakeTransport(self.gateway)
        summary = await self.run_tasks([task()], transport=transport)
        self.assertEqual(transport.calls, [])
        self.assertEqual(summary["not_attempted"], 1)

    async def test_temporary_reservations_wait_instead_of_losing_queued_tasks(self):
        reservation = task().reservation(ResearchConfig())
        transport = FakeTransport(self.gateway)
        summary = await self.run_tasks([task(index) for index in range(6)],
                                       ResearchConfig(budget_tokens=reservation + 2000), transport)
        self.assertEqual(summary["completed"], 6)
        self.assertEqual(transport.maximum_active, 1)

    async def test_resume_skips_completed_requests_and_keeps_budget_origin(self):
        transport = FakeTransport(self.gateway)
        await self.run_tasks([task()], transport=transport)
        second = await self.run_tasks([task(), task(1)], transport=transport)
        self.assertEqual(transport.calls, ["task-0", "task-1"])
        self.assertEqual(second["received_total_tokens"], 400)
        self.assertEqual(second["gateway_used_delta"], 400)

    async def test_interrupted_checkpoint_does_not_automatically_resubmit(self):
        transport = FakeTransport(self.gateway)
        await self.run_tasks([task()], transport=transport)
        records = [json.loads(line) for line in self.path.read_text().splitlines()]
        records = [row for row in records if row["event"] not in ("attempt_finished", "run_finished")]
        self.path.write_text("\n".join(json.dumps(row) for row in records) + "\n")
        summary = await self.run_tasks([task()], transport=transport)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(summary["unknown_charge"], 1)
        self.assertGreater(summary["uncertain_reserved_tokens"], 0)
        retried = await self.run_tasks([task()], ResearchConfig(retry_unknown=True), transport)
        self.assertEqual(len(transport.calls), 2)
        self.assertEqual(retried["completed"], 1)
        self.assertGreater(retried["uncertain_reserved_tokens"], 0)

    async def test_changed_prompt_does_not_silently_reuse_old_result(self):
        await self.run_tasks([task()])
        changed = ResearchTask("task-0", "paper_analysis", ({"role": "user", "content": "A different question"},))
        with self.assertRaisesRegex(ValueError, "changed"):
            await self.run_tasks([changed])

    async def test_missing_usage_is_not_assumed_free_or_retried(self):
        transport = FakeTransport(self.gateway, StreamResult(content="public", finish_reason="stop", uncertain_charge=True))
        summary = await self.run_tasks([task()], transport=transport)
        self.assertEqual(summary["unknown_charge"], 1)
        self.assertEqual(summary["received_total_tokens"], 0)
        self.assertGreater(summary["uncertain_reserved_tokens"], 0)
        await self.run_tasks([task()], transport=transport)
        self.assertEqual(len(transport.calls), 1)

    async def test_rate_limit_freezes_dispatch_without_automatic_retry(self):
        transport = FakeTransport(self.gateway, StreamResult(error="rate_limited", status_code=429))
        summary = await self.run_tasks([task(index) for index in range(4)], ResearchConfig(concurrency=1), transport)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(summary["stop_reason"], "rate_limited")

    async def test_uncertain_remote_request_freezes_new_work(self):
        transport = FakeTransport(self.gateway, StreamResult(error="transport_timeout", uncertain_charge=True))
        summary = await self.run_tasks([task(index) for index in range(4)], ResearchConfig(concurrency=1), transport)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(summary["stop_reason"], "unsettled_charge")
        await self.run_tasks([task(index) for index in range(5)], transport=transport)
        self.assertEqual(len(transport.calls), 1)

    async def test_recent_rate_history_survives_resume(self):
        transport = FakeTransport(self.gateway)
        config = ResearchConfig(rpm=1, concurrency=1)
        await self.run_tasks([task()], config, transport)
        clock = FakeClock()
        await run_research((task(), task(1)), config, self.path, api_key="test-api-key",
                           base_url="http://gateway.test/v1", transport=transport,
                           quota_reader=self.gateway.quota, clock=clock)
        self.assertGreater(sum(clock.sleeps), 50)


class FakeStream:
    def __init__(self, packets):
        self.packets = packets
        self.closed = False

    def __aiter__(self):
        return self.iterate()

    async def iterate(self):
        for packet in self.packets:
            if isinstance(packet, Exception):
                raise packet
            yield packet

    async def close(self):
        self.closed = True


class StreamingTransportTests(unittest.IsolatedAsyncioTestCase):
    async def request(self, packets):
        self.stream = FakeStream(packets)
        self.requests = []

        async def create(**request):
            self.requests.append(request)
            return self.stream

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        transport = StreamingChatTransport("key", "http://gateway.test", ResearchConfig(), client=client)
        return await transport.request(task(), ResearchConfig())

    async def test_reasoning_never_enters_result_and_usage_only_chunk_is_supported(self):
        result = await self.request([
            {"choices": [{"delta": {"reasoning_content": "PRIVATE_REASONING"}, "finish_reason": None}]},
            {"choices": [{"delta": {"content": "public answer"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 10000, "completion_tokens": 30, "total_tokens": 10030,
                                      "completion_tokens_details": {"reasoning_tokens": 20}}},
        ])
        self.assertEqual(result.content, "public answer")
        self.assertNotIn("PRIVATE_REASONING", repr(result))
        self.assertEqual(result.usage["total_tokens"], 10030)
        self.assertTrue(self.requests[0]["stream_options"]["include_usage"])
        self.assertEqual(self.requests[0]["max_tokens"], 32768)
        self.assertTrue(self.stream.closed)

    async def test_partial_stream_failure_preserves_public_text_not_exception_body(self):
        result = await self.request([
            {"choices": [{"delta": {"content": "partial"}, "finish_reason": None}]},
            RuntimeError("credential=secret upstream body"),
        ])
        self.assertEqual(result.content, "partial")
        self.assertEqual(result.error, "stream_interrupted")
        self.assertTrue(result.uncertain_charge)
        self.assertNotIn("secret", repr(result))
        self.assertTrue(self.stream.closed)

    async def test_truncated_response_is_failed_but_received_usage_is_retained(self):
        result = await self.request([{"choices": [{"delta": {"content": "partial"}, "finish_reason": "length"}],
                                     "usage": {"total_tokens": 123}}])
        self.assertEqual(result.error, "truncated")
        self.assertEqual(result.usage["total_tokens"], 123)
        self.assertFalse(result.uncertain_charge)


class ConfigTests(unittest.TestCase):
    def test_limits_cannot_exceed_gateway_headroom(self):
        for values in ({"concurrency": 7}, {"rpm": 51}, {"max_tokens": 1_000_000}, {"timeout_seconds": float("nan")}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ResearchConfig(**values)


if __name__ == "__main__":
    unittest.main()
