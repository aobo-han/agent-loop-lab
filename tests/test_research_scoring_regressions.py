from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab.research_evaluation import (
    generate_cases, make_tasks, score_checkpoint, summarize_runs,
)
from agent_loop_lab.research_runner import ResearchConfig, ResearchTask


class CheckpointStatusRegressionTests(unittest.TestCase):
    def setUp(self):
        self.case = generate_cases(1)[0]
        self.tasks, _ = make_tasks([self.case], strategies=("full",), repeats=1)
        task = self.tasks[0]
        fingerprint = ResearchTask(
            task["id"], task["kind"], tuple(task["messages"]), metadata=task["metadata"],
        ).fingerprint(ResearchConfig())
        self.start = {
            "event": "attempt_started", "task_id": task["id"],
            "attempt_id": "first", "fingerprint": fingerprint,
        }
        self.finish = {
            **self.start, "event": "attempt_finished", "status": "completed",
            "finish_reason": "stop", "content": json.dumps(dict(self.case.expected_fields)),
            "error": None,
        }
        self.run_started = {
            "event": "run_started",
            "config": {"model": "MiniMax-M4", "max_tokens": 32768},
        }

    def score(self, events):
        return score_checkpoint(
            self.tasks, [self.case.oracle()], [self.run_started, *events],
        )

    def test_completed_but_invalid_finish_is_a_failed_attempt(self):
        variants = (
            ({**self.finish, "finish_reason": "length"}, "invalid_finish"),
            ({**self.finish, "error": "provider_error"}, "provider_error"),
        )
        for finish, expected_error in variants:
            with self.subTest(expected_error=expected_error):
                records, diagnostics = self.score([self.start, finish])
                self.assertEqual(records[0]["status"], "failed")
                self.assertEqual(records[0]["transport_error"], expected_error)
                self.assertFalse(records[0]["passed"])
                self.assertEqual(diagnostics["unfinished_attempts"], 0)
                self.assertEqual(diagnostics["failed_or_unknown_attempts"], 1)

    def test_invalid_retry_is_disclosed_without_replacing_first_attempt(self):
        retry_start = {**self.start, "attempt_id": "retry"}
        retry_finish = {
            **self.finish, "attempt_id": "retry", "finish_reason": "length",
        }
        records, diagnostics = self.score(
            [self.start, self.finish, retry_start, retry_finish]
        )
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["passed"])
        self.assertEqual(records[0]["attempt_id"], "first")
        self.assertEqual(records[0]["attempt_count"], 2)
        self.assertEqual(diagnostics["additional_attempts"], 1)
        self.assertEqual(diagnostics["failed_or_unknown_attempts"], 1)

    def test_finish_without_status_is_unknown_not_unfinished(self):
        unknown_finish = {
            key: value for key, value in self.finish.items() if key != "status"
        }
        records, diagnostics = self.score([self.start, unknown_finish])
        self.assertEqual(records[0]["status"], "unknown")
        self.assertFalse(records[0]["passed"])
        self.assertEqual(diagnostics["unfinished_attempts"], 0)
        self.assertEqual(diagnostics["failed_or_unknown_attempts"], 1)

    def test_started_attempt_without_finish_remains_unfinished(self):
        records, diagnostics = self.score([self.start])
        self.assertEqual(records[0]["status"], "unfinished")
        self.assertEqual(diagnostics["unfinished_attempts"], 1)
        self.assertEqual(diagnostics["failed_or_unknown_attempts"], 0)

    def test_finish_cannot_precede_its_start(self):
        with self.assertRaises(ValueError):
            self.score([self.finish, self.start])


class SummaryStatusRegressionTests(unittest.TestCase):
    def test_missing_status_is_an_unknown_transport_failure(self):
        rows = [
            {"case_id": "a", "family": "lookup", "strategy": "full",
             "repeat": 0, "passed": False},
            {"case_id": "a", "family": "lookup", "strategy": "recent",
             "repeat": 0, "passed": True, "status": "completed"},
        ]
        summary = summarize_runs(rows, repeats=1, strategies=("full", "recent"))
        self.assertEqual(summary["complete_paired_cases"], 1)
        self.assertEqual(summary["strategies"]["full"]["transport_failures"], 1)
        self.assertEqual(summary["strategies"]["recent"]["transport_failures"], 0)


if __name__ == "__main__":
    unittest.main()
