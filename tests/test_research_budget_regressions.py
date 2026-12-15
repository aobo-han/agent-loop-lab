from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from agent_loop_lab.research_runner import (
    ResearchConfig,
    ResearchTask,
    StreamResult,
    run_research,
)


def research_task(task_id, content='Compare the cited methods and their limitations.'):
    return ResearchTask(
        task_id,
        'paper_analysis',
        ({'role': 'user', 'content': content},),
    )


class FakeGateway:
    def __init__(self, remaining):
        self.initial = remaining
        self.used = 0
        self.calls = 0

    async def quota(self):
        self.calls += 1
        await asyncio.sleep(0)
        return {
            'status': 'active',
            'quota_tokens': self.initial,
            'used_tokens': self.used,
            'remaining_tokens': self.initial - self.used,
            'request_count': 0,
        }


class FakeTransport:
    def __init__(self, gateway, total_tokens=200):
        self.gateway = gateway
        self.total_tokens = total_tokens
        self.calls = []
        self.active = 0
        self.maximum_active = 0

    async def request(self, task, config):
        self.calls.append(task.task_id)
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        for _ in range(20):
            await asyncio.sleep(0)
        self.active -= 1
        self.gateway.used += self.total_tokens
        return StreamResult(
            content='Public research result',
            finish_reason='stop',
            usage={
                'prompt_tokens': self.total_tokens,
                'completion_tokens': 0,
                'total_tokens': self.total_tokens,
                'reasoning_tokens': 0,
            },
        )


class BudgetGuardRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'research.jsonl'
        self.gateway = FakeGateway(10_000_000)
        self.transport = FakeTransport(self.gateway)

    async def run_tasks(self, tasks, config):
        return await run_research(
            tuple(tasks),
            config,
            self.path,
            api_key='test-api-key',
            base_url='http://gateway.test/v1',
            transport=self.transport,
            quota_reader=self.gateway.quota,
        )

    async def test_exhausted_budget_stops_refreshing_for_unadmitted_tasks(self):
        self.gateway = FakeGateway(100_000)
        self.transport = FakeTransport(self.gateway)
        tasks = [research_task(f'task-{index}') for index in range(740)]

        summary = await self.run_tasks(tasks, ResearchConfig(budget_tokens=1))

        self.assertEqual(self.transport.calls, [])
        self.assertEqual(summary['not_attempted'], 740)
        self.assertEqual(summary['stop_reason'], 'budget_guard')
        self.assertEqual(self.gateway.calls, 3)
        records = [
            json.loads(line)
            for line in self.path.read_text(encoding='utf-8').splitlines()
        ]
        self.assertEqual(records[-1]['event'], 'run_finished')
        self.assertEqual(records[-1]['summary']['stop_reason'], 'budget_guard')

    async def test_large_task_is_skipped_without_blocking_cheaper_task(self):
        large = research_task('large', 'x' * 10_000)
        cheap = research_task('cheap', 'Short question')
        base = ResearchConfig(concurrency=1, max_tokens=2048, reserve_tokens=0)
        config = ResearchConfig(
            concurrency=1,
            max_tokens=2048,
            reserve_tokens=0,
            budget_tokens=cheap.reservation(base) + 100,
        )
        self.gateway = FakeGateway(1_000_000)
        self.transport = FakeTransport(self.gateway, total_tokens=10)

        summary = await self.run_tasks([large, cheap], config)

        self.assertEqual(self.transport.calls, ['cheap'])
        self.assertEqual(summary['completed'], 1)
        self.assertEqual(summary['not_attempted'], 1)
        self.assertIsNone(summary['stop_reason'])

    async def test_active_reservations_still_settle_before_budget_guard(self):
        tasks = [research_task(f'task-{index}') for index in range(6)]
        base = ResearchConfig(concurrency=6, max_tokens=2048, reserve_tokens=0)
        config = ResearchConfig(
            concurrency=6,
            max_tokens=2048,
            reserve_tokens=0,
            budget_tokens=tasks[0].reservation(base) + 2000,
        )
        self.gateway = FakeGateway(10_000_000)
        self.transport = FakeTransport(self.gateway, total_tokens=200)

        summary = await self.run_tasks(tasks, config)

        self.assertEqual(sorted(self.transport.calls), sorted(task.task_id for task in tasks))
        self.assertEqual(self.transport.maximum_active, 1)
        self.assertEqual(summary['completed'], 6)
        self.assertEqual(summary['received_total_tokens'], 1200)
        self.assertIsNone(summary['stop_reason'])


if __name__ == '__main__':
    unittest.main()