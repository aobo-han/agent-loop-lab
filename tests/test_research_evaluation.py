from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab.models import Message, ToolCall, ToolResult
from agent_loop_lab.research_evaluation import (
    FAMILIES, STRATEGIES, build_messages, effective_payload_text,
    generate_cases, make_tasks, pass_k, score_answer, score_checkpoint, summarize_runs,
)
from agent_loop_lab.research_runner import ResearchConfig, ResearchTask


class ResearchFixtureTests(unittest.TestCase):
    def test_generation_is_repeatable_and_balanced(self):
        cases = generate_cases()
        self.assertEqual(cases, generate_cases())
        self.assertEqual(len(cases), 120)
        self.assertEqual(Counter(case.family for case in cases), dict.fromkeys(FAMILIES, 30))
        self.assertEqual(Counter(case.metadata["language"] for case in cases), {"en": 40, "zh": 40, "mixed": 40})
        self.assertEqual(len({case.case_id for case in cases}), 120)
        self.assertTrue(any(case.metadata["high_overlap"] for case in cases))

    def test_test_seed_has_disjoint_hidden_values(self):
        first = {value for c in generate_cases(12, seed=1) for value in c.expected_fields.values()}
        second = {value for c in generate_cases(12, seed=2) for value in c.expected_fields.values()}
        self.assertFalse(first & second)

    def test_long_context_stratum_changes_size_and_identity(self):
        standard, extended = generate_cases(1)[0], generate_cases(1, distractors=512)[0]
        self.assertEqual(len(extended.history) - len(standard.history), 448)
        self.assertNotEqual(extended.case_id, standard.case_id)
        self.assertEqual(extended.metadata["distractor_count"], 512)
        self.assertEqual(extended.expected_fields, standard.expected_fields)
        with self.assertRaises(ValueError):
            generate_cases(1, distractors=0)

    def test_no_context_query_contains_no_hidden_answer(self):
        for case in generate_cases():
            messages = build_messages(case, "no_context")
            text = effective_payload_text(messages)
            self.assertEqual(len(messages), 1)
            for value in case.expected_fields.values():
                self.assertNotIn(value, text)
            score = score_answer(case.oracle(), json.dumps(dict(case.expected_fields)), messages)
            self.assertEqual(score["evidence_retention"], 0)

    def test_full_context_contains_every_evidence_span_once(self):
        for case in generate_cases():
            text = effective_payload_text(build_messages(case, "full"))
            for fragment in case.evidence_by_field.values():
                self.assertIn(fragment, text)

    def test_manifest_separates_gold_and_keeps_strategy_out_of_messages(self):
        cases = generate_cases(2)
        tasks, requests = make_tasks(cases, strategies=("full", "no_context"), repeats=3)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len({task["id"] for task in tasks}), 12)
        for task, request in zip(tasks, requests):
            self.assertEqual(task["messages"], request["request"]["messages"])
            self.assertNotIn("expected_fields", task)
            self.assertNotIn("old_value", task["metadata"])
            self.assertNotIn("strategy", json.dumps(task["messages"]))
            self.assertEqual(task["kind"], "scored_evaluation")

    def test_selector_only_receives_history_query_and_budget(self):
        case = generate_cases(1)[0]
        calls = []

        class FakeManager:
            def __init__(self, budget, *, strategy):
                self.strategy = strategy
            def build(self, messages, *, query):
                calls.append((messages, query, self.strategy))
                return SimpleNamespace(messages=messages[-1:])

        with patch("agent_loop_lab.research_evaluation.ContextManager", FakeManager):
            build_messages(case, "query_evidence")
        messages, query, strategy = calls[0]
        self.assertEqual(messages[-1], Message("user", case.query))
        self.assertEqual(sum(m.content == case.query for m in messages), 1)
        self.assertEqual(query, case.query)
        self.assertEqual(strategy, "evidence")

    def test_structured_history_is_valid_chat_tool_round_trip(self):
        case = generate_cases(4)[-1]
        messages = build_messages(case, "full")
        self.assertEqual([m["role"] for m in messages], ["assistant", "tool", "user"])
        self.assertEqual(messages[0]["tool_calls"][0]["id"], messages[1]["tool_call_id"])
        self.assertIn("records", json.loads(messages[1]["content"])["data"])


class ResearchScoringTests(unittest.TestCase):
    def setUp(self):
        self.case = generate_cases(2)[1]
        self.messages = build_messages(self.case, "full")

    def test_exact_fields_pass_without_semantic_judge(self):
        score = score_answer(self.case.oracle(), json.dumps(dict(self.case.expected_fields)), self.messages)
        self.assertTrue(score["passed"])
        self.assertEqual(score["answer_accuracy"], 1)
        self.assertEqual(score["evidence_retention"], 1)

    def test_partial_answer_is_not_a_task_success(self):
        answer = dict(self.case.expected_fields)
        answer.pop(next(iter(answer)))
        score = score_answer(self.case.oracle(), json.dumps(answer), self.messages)
        self.assertFalse(score["passed"])
        self.assertEqual(score["answer_accuracy"], 0.5)

    def test_keyword_mentions_invalid_json_and_duplicate_keys_fail(self):
        field, value = next(iter(self.case.expected_fields.items()))
        answers = ["Correct result: " + value, "[]", "null", '"' + value + '"',
                   '{"x":"first","x":"second"}', '```json\n{}\n```']
        for answer in answers:
            with self.subTest(answer=answer):
                score = score_answer(self.case.oracle(), answer, self.messages)
                self.assertFalse(score["passed"])
                self.assertEqual(score["error"], "invalid_json_object")

    def test_transport_failure_stays_a_failed_record(self):
        score = score_answer(self.case.oracle(), None, self.messages)
        self.assertFalse(score["passed"])
        self.assertEqual(score["answer_accuracy"], 0)

    def test_correction_scores_old_value_as_stale(self):
        case = generate_cases(3)[-1]
        answer = dict(case.expected_fields)
        answer[next(iter(answer))] = case.metadata["old_value"]
        score = score_answer(case.oracle(), json.dumps(answer), build_messages(case, "full"))
        self.assertFalse(score["passed"])
        self.assertTrue(score["stale_answer"])
        self.assertEqual(score["answer_accuracy"], 0.5)

    def test_wire_measurement_reads_tool_result_data_and_call_arguments(self):
        from agent_loop_lab.chat_model import OpenAIChatCompletionsModel
        call = ToolCall("read", {"query": "query_evidence"}, "c")
        result = ToolResult("read", True, "short placeholder", data={"nested": ['quoted "fact"']})
        messages = OpenAIChatCompletionsModel._to_messages([
            Message("assistant", "placeholder", tool_call=call),
            Message("tool", "short placeholder", call_id="c", tool_result=result),
        ])
        text = effective_payload_text(messages)
        self.assertIn('quoted "fact"', text)
        self.assertIn("query_evidence", text)


class ResearchStatisticsTests(unittest.TestCase):
    def test_pass_hat_k_is_all_success_probability(self):
        self.assertEqual(pass_k(2, 3, 3), 0)
        self.assertEqual(pass_k(2, 3, 1), 2 / 3)
        self.assertEqual(pass_k(3, 3, 3), 1)
        self.assertAlmostEqual(pass_k(4, 5, 3), 0.4)
        with self.assertRaises(ValueError):
            pass_k(3, 3, 5)

    def test_missing_strategy_is_not_a_complete_paired_case(self):
        rows = [{"case_id": "a", "family": "lookup", "strategy": "full", "repeat": n, "passed": True}
                for n in range(3)]
        summary = summarize_runs(rows, repeats=3, planned_case_ids=["a", "b"])
        self.assertEqual(summary["complete_paired_cases"], 0)
        self.assertEqual(summary["planned_count"], 24)
        self.assertEqual(summary["observed_count"], 3)
        self.assertEqual(summary["unobserved_count"], 21)

    def test_failures_count_and_paired_contrasts_use_case_clusters(self):
        rows = [{"case_id": case, "family": "lookup", "strategy": strategy, "repeat": n,
                 "passed": strategy == "full"} for case in ["a", "b"]
                for strategy in ["full", "recent"] for n in range(3)]
        summary = summarize_runs(rows, repeats=3, strategies=("full", "recent"), bootstrap_samples=50)
        self.assertEqual(summary["complete_paired_cases"], 2)
        self.assertEqual(summary["strategies"]["recent"]["observed"], 6)
        self.assertEqual(summary["strategies"]["recent"]["success_rate"], 0)
        self.assertEqual(summary["paired_differences"]["full_minus_recent"], {"mean": 1, "ci95": [1, 1]})
        self.assertNotIn("5", summary["strategies"]["full"]["pass_k"])

    def test_duplicate_or_unplanned_runs_are_rejected(self):
        row = {"case_id": "a", "strategy": "full", "repeat": 0, "passed": True}
        with self.assertRaises(ValueError):
            summarize_runs([row, row], repeats=3)
        with self.assertRaises(ValueError):
            summarize_runs([{**row, "repeat": 3}], repeats=3)


class ResearchCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.case = generate_cases(1)[0]
        self.tasks, _ = make_tasks([self.case], strategies=("full", "no_context"), repeats=1)
        task = self.tasks[0]
        fingerprint = ResearchTask(task["id"], task["kind"], tuple(task["messages"]), metadata=task["metadata"]).fingerprint(ResearchConfig())
        self.start = {"event": "attempt_started", "task_id": task["id"], "attempt_id": "a", "fingerprint": fingerprint}
        self.finish = {**self.start, "event": "attempt_finished", "status": "completed", "finish_reason": "stop",
                       "content": json.dumps(dict(self.case.expected_fields)), "error": None}

    def score(self, events):
        return score_checkpoint(self.tasks, [self.case.oracle()],
                                [{"event": "run_started", "config": {"model": "MiniMax-M4", "max_tokens": 32768}}, *events])

    def test_checkpoint_scores_dispatched_only_and_keeps_failed_first_attempt(self):
        failure = {**self.finish, "status": "failed", "error": "transport_timeout"}
        retry_start = {**self.start, "attempt_id": "b"}
        retry_finish = {**self.finish, "attempt_id": "b"}
        records, diagnostics = self.score([self.start, failure, retry_start, retry_finish])
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0]["passed"])
        self.assertEqual(records[0]["answer_accuracy"], 0)
        self.assertEqual(records[0]["evidence_retention"], 1)
        self.assertEqual(diagnostics["undispatched_tasks"], 1)
        self.assertEqual(diagnostics["additional_attempts"], 1)
        self.assertEqual(diagnostics["failed_or_unknown_attempts"], 1)

    def test_unfinished_and_invalid_finish_count_as_failure(self):
        records, diagnostics = self.score([self.start])
        self.assertEqual(diagnostics["unfinished_attempts"], 1)
        self.assertFalse(records[0]["passed"])
        records, _ = self.score([self.start, {**self.finish, "finish_reason": "length"}])
        self.assertFalse(records[0]["passed"])
        self.assertEqual(records[0]["transport_error"], "invalid_finish")

    def test_payload_mutation_and_broken_attempt_provenance_are_rejected(self):
        for events in ([self.finish], [self.start, self.start],
                       [{**self.start, "fingerprint": "wrong-manifest"}],
                       [self.start, {**self.finish, "fingerprint": "changed"}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                self.score(events)
        self.tasks[0]["messages"][0]["content"] = "tampered"
        with self.assertRaises(ValueError):
            self.score([])

    def test_builder_outputs_runner_manifest_and_hidden_oracles(self):
        script = Path(__file__).resolve().parents[1] / "examples" / "build_research_evals.py"
        with tempfile.TemporaryDirectory() as folder:
            subprocess.run([sys.executable, str(script), "--count", "4", "--repeats", "1", "--output-dir", folder],
                           check=True, capture_output=True, text=True)
            runner = json.loads((Path(folder) / "runner-manifest.json").read_text(encoding="utf-8"))
            experiment = json.loads((Path(folder) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(runner["version"], 1)
            self.assertEqual(len(runner["tasks"]), 16)
            self.assertEqual(experiment["runner_manifest_file"], "runner-manifest.json")
            self.assertNotIn("expected_fields", json.dumps(runner))


if __name__ == "__main__":
    unittest.main()
