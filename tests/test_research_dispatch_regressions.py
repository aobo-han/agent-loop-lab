'''Deterministic regressions for dispatch after rate-limit admission.'''

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import agent_loop_lab.research_runner as research_runner
from agent_loop_lab.research_runner import (
    ResearchConfig,
    ResearchTask,
    StreamResult,
    run_research,
)


EVENT_TIMEOUT_SECONDS = 10


class BlockingClock:
    '''Prevents heartbeat sleeps from introducing wall-clock delays.'''

    def monotonic(self) -> float:
        return 0.0

    async def sleep(self, seconds: float) -> None:
        await asyncio.Event().wait()


class ControlledRateLimiter:
    '''Allows one request and holds the second acquire until explicitly released.'''

    def __init__(self, rpm, clock):
        self.rpm = rpm
        self.clock = clock
        self.acquire_count = 0
        self.starts = []
        self.waiter_blocked = asyncio.Event()
        self.release_waiter = asyncio.Event()

    async def acquire(self):
        self.acquire_count += 1
        if self.acquire_count == 2:
            self.waiter_blocked.set()
            await self.release_waiter.wait()


class ControlledGateway:
    def __init__(self, remaining=10_000_000):
        self.remaining = remaining
        self.calls = 0
        self.capacity_waiter_checked = asyncio.Event()
        self.post_first_capacity_checked = asyncio.Event()

    async def quota(self):
        self.calls += 1
        # The initial read plus one admission check for each of three workers
        # means call four is the third worker's capacity check.
        if self.calls == 4:
            self.capacity_waiter_checked.set()
        if self.calls == 5:
            self.post_first_capacity_checked.set()
        return {
            'status': 'active',
            'quota_tokens': self.remaining,
            'used_tokens': 0,
            'remaining_tokens': self.remaining,
            'request_count': 0,
        }


def completed_result(total_tokens=200):
    return StreamResult(
        content='Public research result',
        finish_reason='stop',
        usage={
            'prompt_tokens': total_tokens,
            'completion_tokens': 0,
            'total_tokens': total_tokens,
            'reasoning_tokens': 0,
        },
    )


class ControlledTransport:
    '''Blocks the first request and makes any later dispatch observable.'''

    def __init__(self, first_result):
        self.first_result = first_result
        self.calls = []
        self.first_started = asyncio.Event()
        self.finish_first = asyncio.Event()

    async def request(self, research_task, config):
        self.calls.append(research_task.task_id)
        if len(self.calls) == 1:
            self.first_started.set()
            await self.finish_first.wait()
            return self.first_result
        return completed_result()


class DispatchRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'research.jsonl'

    @staticmethod
    async def _wait(event):
        # This is only a deadlock guard; ordering is controlled by Events.
        await asyncio.wait_for(event.wait(), timeout=EVENT_TIMEOUT_SECONDS)

    @staticmethod
    def _event_ids(events, event_name):
        return [event['task_id'] for event in events if event['event'] == event_name]

    def _records(self):
        return [
            json.loads(line)
            for line in self.path.read_text(encoding='utf-8').splitlines()
        ]

    @staticmethod
    def _scenario():
        tasks = tuple(
            ResearchTask(
                f'task-{index}',
                'paper_analysis',
                ({'role': 'user', 'content': 'Compare the cited methods and their limitations.'},),
            )
            for index in range(3)
        )
        base = ResearchConfig(
            concurrency=3,
            rpm=1,
            max_tokens=2048,
            reserve_tokens=0,
        )
        reservation = tasks[0].reservation(base)
        # Exactly two reservations fit, so task-2 must wait on capacity while
        # task-0 is in flight and task-1 is admitted but rate-waiting.
        config = ResearchConfig(
            concurrency=3,
            rpm=1,
            max_tokens=2048,
            reserve_tokens=0,
            budget_tokens=2 * reservation,
        )
        return tasks, config, reservation

    async def _assert_stop_prevents_waiter_dispatch(
        self, first_result, *, expected_status, expected_stop_reason
    ):
        tasks, config, reservation = self._scenario()
        gateway = ControlledGateway()
        transport = ControlledTransport(first_result)
        events = []
        first_finished = asyncio.Event()

        def on_event(event):
            events.append(event)
            if event['event'] == 'task_finished' and event['task_id'] == 'task-0':
                first_finished.set()

        limiters = []

        def make_limiter(rpm, clock):
            limiter = ControlledRateLimiter(rpm, clock)
            limiters.append(limiter)
            return limiter

        runner = None
        limiter = None
        with patch.object(research_runner, 'RateLimiter', make_limiter):
            runner = asyncio.create_task(
                run_research(
                    tasks,
                    config,
                    self.path,
                    api_key='test-api-key',
                    base_url='http://gateway.test/v1',
                    transport=transport,
                    quota_reader=gateway.quota,
                    clock=BlockingClock(),
                    on_event=on_event,
                )
            )
            try:
                await self._wait(transport.first_started)
                self.assertEqual(len(limiters), 1)
                limiter = limiters[0]
                await self._wait(limiter.waiter_blocked)
                await self._wait(gateway.capacity_waiter_checked)

                # task-1 reached rate.acquire only after admission. The budget
                # then forces task-2 to wait on the two active reservations.
                self.assertEqual(limiter.acquire_count, 2)
                self.assertEqual(gateway.calls, 4)
                self.assertEqual(transport.calls, ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_started'), ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_skipped'), [])

                blocked_records = self._records()
                blocked_started = [
                    row for row in blocked_records if row['event'] == 'attempt_started'
                ]
                self.assertEqual(
                    [(row['task_id'], row['reservation_tokens']) for row in blocked_started],
                    [('task-0', reservation)],
                )
                self.assertEqual(
                    [row for row in blocked_records if row['event'] == 'attempt_finished'],
                    [],
                )

                transport.finish_first.set()
                await self._wait(first_finished)

                # task_finished is emitted after the first worker updates
                # stop_reason and capacity under gate. Only now release the
                # admitted rate waiter, targeting the original race window.
                finished_event = next(
                    event
                    for event in events
                    if event['event'] == 'task_finished' and event['task_id'] == 'task-0'
                )
                self.assertEqual(finished_event['status'], expected_status)
                finished_rows = [
                    row for row in self._records() if row['event'] == 'attempt_finished'
                ]
                self.assertEqual([row['task_id'] for row in finished_rows], ['task-0'])
                self.assertEqual(finished_rows[0]['status'], expected_status)
                self.assertEqual(
                    finished_rows[0]['uncertain_reserved_tokens'],
                    reservation if expected_status == 'unknown_charge' else 0,
                )

                limiter.release_waiter.set()
                summary = await asyncio.wait_for(runner, timeout=EVENT_TIMEOUT_SECONDS)

                expected_unknown_charge = int(expected_status == 'unknown_charge')
                expected_failed = int(expected_status == 'failed')
                self.assertEqual(transport.calls, ['task-0'])
                self.assertEqual(summary['tasks'], 3)
                self.assertEqual(summary['completed'], 0)
                self.assertEqual(summary['failed'], expected_failed)
                self.assertEqual(summary['unknown_charge'], expected_unknown_charge)
                self.assertEqual(summary['not_attempted'], 2)
                self.assertEqual(summary['received_total_tokens'], 0)
                self.assertEqual(
                    summary['uncertain_reserved_tokens'],
                    reservation if expected_status == 'unknown_charge' else 0,
                )
                self.assertEqual(summary['stop_reason'], expected_stop_reason)

                final_records = self._records()
                self.assertEqual(
                    [
                        (row['task_id'], row['reservation_tokens'])
                        for row in final_records
                        if row['event'] == 'attempt_started'
                    ],
                    [('task-0', reservation)],
                )
                self.assertEqual(
                    [
                        row['task_id']
                        for row in final_records
                        if row['event'] == 'attempt_finished'
                    ],
                    ['task-0'],
                )
                self.assertEqual(final_records[-1]['event'], 'run_finished')

                skipped = [
                    event for event in events if event['event'] == 'task_skipped'
                ]
                self.assertEqual(len(skipped), 2)
                self.assertEqual(
                    {(event['task_id'], event['reason']) for event in skipped},
                    {
                        ('task-1', expected_stop_reason),
                        ('task-2', expected_stop_reason),
                    },
                )
                self.assertEqual(self._event_ids(events, 'task_started'), ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_finished'), ['task-0'])
            finally:
                transport.finish_first.set()
                if limiter is not None:
                    limiter.release_waiter.set()
                if runner is not None:
                    if not runner.done():
                        runner.cancel()
                    await asyncio.gather(runner, return_exceptions=True)

    async def test_uncertain_charge_stops_already_admitted_rate_waiter(self):
        await self._assert_stop_prevents_waiter_dispatch(
            StreamResult(
                content='partial public text',
                error='transport_timeout',
                uncertain_charge=True,
            ),
            expected_status='unknown_charge',
            expected_stop_reason='unsettled_charge',
        )

    async def test_fatal_failure_stops_already_admitted_rate_waiter(self):
        await self._assert_stop_prevents_waiter_dispatch(
            StreamResult(
                error='token_destroyed',
                status_code=403,
                uncertain_charge=False,
            ),
            expected_status='failed',
            expected_stop_reason='token_destroyed',
        )

    async def test_normal_completion_keeps_rate_and_capacity_dispatch_intact(self):
        tasks, config, reservation = self._scenario()
        gateway = ControlledGateway()
        transport = ControlledTransport(completed_result())
        events = []
        first_finished = asyncio.Event()

        def on_event(event):
            events.append(event)
            if event['event'] == 'task_finished' and event['task_id'] == 'task-0':
                first_finished.set()

        limiters = []

        def make_limiter(rpm, clock):
            limiter = ControlledRateLimiter(rpm, clock)
            limiters.append(limiter)
            return limiter

        runner = None
        limiter = None
        with patch.object(research_runner, 'RateLimiter', make_limiter):
            runner = asyncio.create_task(
                run_research(
                    tasks,
                    config,
                    self.path,
                    api_key='test-api-key',
                    base_url='http://gateway.test/v1',
                    transport=transport,
                    quota_reader=gateway.quota,
                    clock=BlockingClock(),
                    on_event=on_event,
                )
            )
            try:
                await self._wait(transport.first_started)
                self.assertEqual(len(limiters), 1)
                limiter = limiters[0]
                await self._wait(limiter.waiter_blocked)
                await self._wait(gateway.capacity_waiter_checked)

                self.assertEqual(limiter.acquire_count, 2)
                self.assertEqual(gateway.calls, 4)
                self.assertEqual(transport.calls, ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_started'), ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_skipped'), [])

                transport.finish_first.set()
                await self._wait(first_finished)
                await self._wait(gateway.post_first_capacity_checked)

                # task-2 woke after task-0 settled, but task-1's active
                # reservation still prevents it from being admitted.
                self.assertEqual(gateway.calls, 5)
                self.assertEqual(limiter.acquire_count, 2)
                self.assertEqual(transport.calls, ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_started'), ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_finished'), ['task-0'])
                self.assertEqual(self._event_ids(events, 'task_skipped'), [])

                settled_records = self._records()
                self.assertEqual(
                    [
                        row['task_id']
                        for row in settled_records
                        if row['event'] == 'attempt_started'
                    ],
                    ['task-0'],
                )
                self.assertEqual(
                    [
                        row['task_id']
                        for row in settled_records
                        if row['event'] == 'attempt_finished'
                    ],
                    ['task-0'],
                )

                limiter.release_waiter.set()
                summary = await asyncio.wait_for(runner, timeout=EVENT_TIMEOUT_SECONDS)

                expected_ids = ['task-0', 'task-1', 'task-2']
                self.assertEqual(transport.calls, expected_ids)
                self.assertEqual(limiter.acquire_count, 3)
                self.assertEqual(summary['tasks'], 3)
                self.assertEqual(summary['completed'], 3)
                self.assertEqual(summary['failed'], 0)
                self.assertEqual(summary['unknown_charge'], 0)
                self.assertEqual(summary['not_attempted'], 0)
                self.assertEqual(summary['received_total_tokens'], 600)
                self.assertEqual(summary['uncertain_reserved_tokens'], 0)
                self.assertIsNone(summary['stop_reason'])

                final_records = self._records()
                self.assertEqual(
                    [
                        (row['task_id'], row['reservation_tokens'])
                        for row in final_records
                        if row['event'] == 'attempt_started'
                    ],
                    [(task_id, reservation) for task_id in expected_ids],
                )
                self.assertEqual(
                    [
                        (row['task_id'], row['status'])
                        for row in final_records
                        if row['event'] == 'attempt_finished'
                    ],
                    [(task_id, 'completed') for task_id in expected_ids],
                )
                self.assertEqual(final_records[-1]['event'], 'run_finished')
                self.assertEqual(self._event_ids(events, 'task_started'), expected_ids)
                self.assertEqual(self._event_ids(events, 'task_finished'), expected_ids)
                self.assertEqual(self._event_ids(events, 'task_skipped'), [])
            finally:
                transport.finish_first.set()
                if limiter is not None:
                    limiter.release_waiter.set()
                if runner is not None:
                    if not runner.done():
                        runner.cancel()
                    await asyncio.gather(runner, return_exceptions=True)


if __name__ == '__main__':
    unittest.main()
