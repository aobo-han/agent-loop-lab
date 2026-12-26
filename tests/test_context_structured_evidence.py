from __future__ import annotations

import copy
import json
import unittest

from agent_loop_lab.chat_model import OpenAIChatCompletionsModel
from agent_loop_lab.context import (
    ApproximateTokenEstimator, ContextBudget, ContextBudgetError, ContextManager,
)
from agent_loop_lab.models import Message, ToolCall, ToolResult


def manager(limit=1000):
    return ContextManager(
        ContextBudget(limit, 0, 0, 0),
        estimator=ApproximateTokenEstimator(characters_per_token=1),
        strategy="evidence",
    )


def pair(data, *, arguments=None, call_id="call_1"):
    result = ToolResult("lookup", True, "display", data=data)
    return [
        Message("assistant", "call", tool_call=ToolCall(
            "lookup", arguments or {}, call_id), call_id=call_id),
        Message("tool", "display", "lookup", call_id=call_id, tool_result=result),
    ]


def wire_observation(selection):
    sent = OpenAIChatCompletionsModel._to_messages(selection.messages)
    return json.loads(next(item["content"] for item in sent if item["role"] == "tool"))


class StructuredEvidenceTests(unittest.TestCase):
    def test_relevant_middle_and_end_records_are_retrieved(self):
        for position in (6, 11):
            with self.subTest(position=position):
                records = [{"id": index, "detail": "noise " * 80} for index in range(12)]
                records[position]["detail"] = "target value"
                records[11 if position != 11 else 0]["detail"] = "target " * 40
                history = [*pair({"records": records}), Message("user", "target value?")]
                selected = manager().build(history)
                excerpt = wire_observation(selected)["data"]["excerpt"]
                records_by_path = {item["path"]: item["record"] for item in excerpt["records"]}
                self.assertEqual(records_by_path[f"/records/{position}"], records[position])
                self.assertEqual(selected.source_indices, (0, 1, 2))

    def test_query_without_overlap_uses_deterministic_recent_record(self):
        records = [{"id": index, "detail": "noise " * 80} for index in range(4)]
        selected = manager().build([*pair({"records": records}), Message("user", "absent")])
        observation = wire_observation(selected)
        self.assertEqual([item["path"] for item in observation["data"]["excerpt"]["records"]],
                         ["/records/3"])
        self.assertTrue(observation["truncated"])
        self.assertIn("truncated", observation["data"]["excerpt"]["label"])

    def test_oversized_immutable_call_metadata_is_not_clipped(self):
        arguments = {"query": "x" * 2000}
        history = [*pair({"records": [{"detail": "target"}]}, arguments=arguments),
                   Message("user", "target")]
        self.assertEqual(manager().build(history).messages, (history[-1],))
        self.assertEqual(history[0].tool_call.arguments, arguments)
        self.assertEqual(history[0].tool_call.call_id, "call_1")
        with self.assertRaises(ContextBudgetError):
            manager().build([Message("user", "run"), *history[:2]])

    def test_source_is_unchanged_and_excerpt_is_truncated_on_wire(self):
        data = {"items": [{"id": index, "detail": "noise " * 80} for index in range(4)]}
        data["items"][1]["detail"] = "target"
        arguments = {"filter": "target"}
        history = [*pair(data, arguments=arguments), Message("user", "target")]
        before = copy.deepcopy(history)
        selected = manager().build(history)
        sent = OpenAIChatCompletionsModel._to_messages(selected.messages)
        call, tool = sent[0], next(item for item in sent if item["role"] == "tool")
        observation = json.loads(tool["content"])
        self.assertEqual(history, before)
        self.assertIs(history[1].tool_result.data, data)
        self.assertFalse(history[1].tool_result.truncated)
        self.assertIs(selected.messages[0], history[0])
        self.assertEqual(call["tool_calls"][0]["id"], "call_1")
        self.assertEqual(json.loads(call["tool_calls"][0]["function"]["arguments"]), arguments)
        self.assertTrue(observation["truncated"])
        self.assertLessEqual(len(tool["content"]), 1000)
        self.assertEqual(selected.truncated_tool_results, 1)


if __name__ == "__main__":
    unittest.main()
