import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent_loop_lab import research_runner as runner


class _FrozenDict(dict):
    def _reject_mutation(self, *args, **kwargs):
        raise AssertionError("loader mutated an input dictionary")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = _reject_mutation
    __ior__ = _reject_mutation


def _freeze_dicts(value):
    if isinstance(value, dict):
        frozen = _FrozenDict()
        for key, item in value.items():
            dict.__setitem__(frozen, key, _freeze_dicts(item))
        return frozen
    if isinstance(value, list):
        return [_freeze_dicts(item) for item in value]
    return value


def _history():
    return [
        {"role": "developer", "content": "Use tools when helpful."},
        {"role": "user", "content": "What changed?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"query":"M4"}'},
                }
            ],
        },
        {"role": "tool", "content": "The runner changed.", "tool_call_id": "call_1"},
        {"role": "assistant", "content": "A concise answer."},
    ]


class ChatHistoryLoaderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def _manifest(self, payload, name="manifest.json"):
        path = self.directory / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _load(self, task):
        path = self._manifest({"version": 1, "tasks": [task]})
        return runner.load_manifest(path)[0]

    def test_tool_history_round_trip_preserves_developer_and_null_content(self):
        loaded = self._load(
            {"id": "history", "kind": "paper_analysis", "messages": _history()}
        )

        self.assertEqual(tuple(_history()), loaded.messages)
        self.assertEqual("developer", loaded.messages[0]["role"])
        self.assertIsNone(loaded.messages[2]["content"])
        self.assertEqual("call_1", loaded.messages[3]["tool_call_id"])

    def test_metadata_is_preserved_without_alias_overwrite(self):
        loaded = self._load(
            {
                "id": "metadata",
                "kind": "code_review",
                "prompt": "Review this.",
                "metadata": {"pair_id": "metadata-pair", "nested": {"score": 1}},
                "pair_id": "legacy-pair",
                "strategy": "paired",
                "replicate": 2,
            }
        )

        self.assertEqual(
            {"pair_id": "metadata-pair", "nested": {"score": 1}, "strategy": "paired", "replicate": 2},
            loaded.metadata,
        )

    def test_malformed_tool_calls_and_results_are_rejected(self):
        bad_function = _history()
        bad_function[2]["tool_calls"][0]["function"]["extra"] = True
        orphan_result = _history()
        del orphan_result[2]
        mismatched_result = _history()
        mismatched_result[3]["tool_call_id"] = "call_2"
        missing_result = _history()[:3]
        cases = [
            ("call shape", bad_function, "function requires exactly"),
            ("orphan result", orphan_result, "without a pending tool call"),
            ("mismatched result", mismatched_result, "does not match a pending tool call"),
            ("missing result", missing_result, "Tool calls are missing results"),
        ]

        for label, messages, expected in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(ValueError, expected):
                    self._load({"id": "invalid", "kind": "paper_analysis", "messages": messages})

    def test_frozen_manifest_dictionaries_are_not_mutated(self):
        payload = {
            "version": 1,
            "sources": [{"id": "paper", "path": "paper.txt", "title": "Paper"}],
            "tasks": [
                {
                    "id": "frozen-input",
                    "kind": "paper_analysis",
                    "messages": _history(),
                    "context_source_ids": ["paper"],
                    "metadata": {"nested": {"keep": True}},
                }
            ],
        }
        manifest = self._manifest(payload, "frozen.json")
        (self.directory / "paper.txt").write_text("Public excerpt.", encoding="utf-8")
        real_loads, parsed = json.loads, []

        def frozen_loads(text):
            frozen = _freeze_dicts(real_loads(text))
            parsed.append(frozen)
            return frozen

        with mock.patch.object(runner.json, "loads", side_effect=frozen_loads):
            loaded = runner.load_manifest(manifest)[0]

        self.assertEqual(payload, parsed[0])
        self.assertIn("Public excerpt.", loaded.messages[1]["content"])
