from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_loop_lab import Agent, build_default_registry
from agent_loop_lab.async_agent import AsyncAgent
from agent_loop_lab.chat_model import AsyncOpenAIChatCompletionsModel, OpenAIChatCompletionsModel
from agent_loop_lab.models import Message, ToolCall, ToolError, ToolResult


def completion(content="done", *, calls=None, finish="stop", usage=None, reasoning=None):
    return {
        "choices": [{
            "finish_reason": finish,
            "message": {"content": content, "tool_calls": calls, "reasoning_content": reasoning},
        }],
        "usage": usage,
    }


def function_call(name="calculator", arguments='{"expression":"6 * 7"}', call_id="call_1"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class FakeCompletions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def create(self, **request):
        self.requests.append(request)
        return next(self.responses)


class AsyncFakeCompletions(FakeCompletions):
    async def create(self, **request):
        return super().create(**request)


def fake_client(*responses, async_=False):
    factory = AsyncFakeCompletions if async_ else FakeCompletions
    return SimpleNamespace(chat=SimpleNamespace(completions=factory(responses)))


class ChatCompletionsModelTests(unittest.TestCase):
    def test_final_text_ignores_reasoning_and_does_not_cap_tokens(self):
        client = fake_client(completion("  hello  ", reasoning="private reasoning"))
        model = OpenAIChatCompletionsModel("MiniMax-M4", client=client, instructions="Be brief")
        result = model.respond([Message("user", "hi")], [])
        self.assertEqual(result.final_answer, "hello")
        request = client.chat.completions.requests[0]
        self.assertEqual(request["messages"][0], {"role": "system", "content": "Be brief"})
        self.assertNotIn("max_tokens", request)
        self.assertNotIn("max_completion_tokens", request)
        self.assertNotIn("tools", request)
        self.assertNotIn("private reasoning", repr(model.__dict__))

    def test_object_response_is_supported(self):
        response = SimpleNamespace(choices=[SimpleNamespace(
            finish_reason="stop", message=SimpleNamespace(content="answer", tool_calls=None)
        )])
        model = OpenAIChatCompletionsModel("test", client=fake_client(response))
        self.assertEqual(model.respond([], []).final_answer, "answer")

    def test_flat_function_schemas_are_wrapped(self):
        schemas = build_default_registry().schemas()
        client = fake_client(completion())
        OpenAIChatCompletionsModel("test", client=client).respond([], schemas)
        sent = client.chat.completions.requests[0]["tools"]
        self.assertEqual(sent[0]["type"], "function")
        self.assertEqual(sent[0]["function"]["name"], schemas[0]["name"])
        self.assertEqual(sent[0]["function"]["parameters"], schemas[0]["parameters"])
        self.assertTrue(sent[0]["function"]["strict"])
        self.assertNotIn("function", schemas[0])

    def test_function_call_and_batch_preserve_ids(self):
        calls = [function_call(), function_call("word_count", '{"text":"one two"}', "call_2")]
        model = OpenAIChatCompletionsModel("test", client=fake_client(
            completion(None, calls=calls[:1], finish="tool_calls"),
            completion(None, calls=calls, finish="tool_calls"),
        ))
        single = model.respond([], [])
        self.assertEqual(single.tool_call, ToolCall("calculator", {"expression": "6 * 7"}, "call_1"))
        batch = model.respond([], []).requested_tool_calls()
        self.assertEqual([call.call_id for call in batch], ["call_1", "call_2"])
        self.assertEqual(batch[1].arguments, {"text": "one two"})

    def test_agent_round_trip_keeps_tool_results_and_hides_reasoning(self):
        client = fake_client(
            completion(None, calls=[function_call()], finish="tool_calls", reasoning="private reasoning"),
            completion("42", reasoning="another private thought"),
        )
        model = OpenAIChatCompletionsModel("test", client=client)
        run = Agent(model, build_default_registry()).run("calculate 6 * 7")
        self.assertEqual(run.answer, "42")
        messages = client.chat.completions.requests[1]["messages"]
        self.assertEqual(messages[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(messages[2]["tool_call_id"], "call_1")
        self.assertEqual(json.loads(messages[2]["content"])["data"], "42")
        self.assertNotIn("private", repr(run.messages))
        self.assertNotIn("reasoning_content", repr(messages))

    def test_interleaved_calls_preserve_causal_order(self):
        first = ToolCall("calculator", {"expression": "1 + 1"}, "a")
        second = ToolCall("calculator", {"expression": "2 * 3"}, "b")
        converted = OpenAIChatCompletionsModel._to_messages([
            Message("assistant", "internal", tool_call=first),
            Message("tool", "2", call_id="a"),
            Message("assistant", "internal", tool_call=second),
            Message("tool", "6", call_id="b"),
        ])
        self.assertEqual([item["role"] for item in converted], ["assistant", "tool", "assistant", "tool"])
        self.assertEqual(converted[1]["content"], "2")
        self.assertEqual(converted[2]["tool_calls"][0]["function"]["arguments"], '{"expression": "2 * 3"}')

    def test_adjacent_assistant_calls_form_a_batch(self):
        calls = [ToolCall("calculator", {"expression": "1 + 1"}, "a"), ToolCall("word_count", {"text": "你好 world"}, "b")]
        converted = OpenAIChatCompletionsModel._to_messages([
            Message("assistant", "internal", tool_call=calls[0]),
            Message("assistant", "internal", tool_call=calls[1]),
            Message("tool", "2", call_id="a"),
            Message("tool", "2", call_id="b"),
        ])
        self.assertEqual(len(converted), 3)
        self.assertEqual([call["id"] for call in converted[0]["tool_calls"]], ["a", "b"])
        self.assertIn("你好", converted[0]["tool_calls"][1]["function"]["arguments"])

    def test_structured_tool_failure_is_retained(self):
        failure = ToolResult("calculator", False, "slow", attempts=2, error=ToolError("TOOL_TIMEOUT", "slow", True))
        converted = OpenAIChatCompletionsModel._to_messages([
            Message("tool", "fallback", call_id="a", tool_result=failure)
        ])
        payload = json.loads(converted[0]["content"])
        self.assertEqual(payload["error"]["code"], "TOOL_TIMEOUT")
        self.assertEqual(payload["attempts"], 2)
        self.assertFalse(payload["ok"])

    def test_rejects_missing_call_ids_in_history(self):
        invalid = [Message("tool", "result"), Message("assistant", "call", tool_call=ToolCall("calculator"))]
        for message in invalid:
            with self.subTest(message=message), self.assertRaises(ValueError):
                OpenAIChatCompletionsModel._to_messages([message])

    def test_rejects_reasoning_only_or_empty_responses(self):
        for response in [completion(None, reasoning="private"), completion("  "), {"choices": []}, {"choices": [{}]}]:
            with self.subTest(response=response), self.assertRaises(RuntimeError):
                OpenAIChatCompletionsModel("test", client=fake_client(response)).respond([], [])

    def test_rejects_truncation_even_with_parseable_tool_arguments(self):
        for response in [completion("partial", finish="length"), completion(None, calls=[function_call()], finish="length")]:
            with self.subTest(response=response), self.assertRaisesRegex(RuntimeError, "truncated"):
                OpenAIChatCompletionsModel("test", client=fake_client(response)).respond([], [])

    def test_rejects_filtered_response(self):
        model = OpenAIChatCompletionsModel("test", client=fake_client(completion("partial", finish="content_filter")))
        with self.assertRaisesRegex(RuntimeError, "content filter"):
            model.respond([], [])

    def test_rejects_invalid_arguments_and_missing_call_metadata(self):
        calls = [function_call(arguments="bad-json"), function_call(arguments="[]"), function_call(arguments="null"),
                 function_call(name=""), function_call(call_id=None), {"type": "custom", "id": "a"}]
        for call in calls:
            with self.subTest(call=call), self.assertRaises(RuntimeError):
                OpenAIChatCompletionsModel("test", client=fake_client(completion(None, calls=[call]))).respond([], [])

    def test_rejects_duplicate_ids(self):
        model = OpenAIChatCompletionsModel("test", client=fake_client(completion(None, calls=[function_call(), function_call()])))
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            model.respond([], [])

    def test_usage_counts_reasoning_as_completion_subset(self):
        usage = {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140,
                 "completion_tokens_details": {"reasoning_tokens": 30}}
        model = OpenAIChatCompletionsModel("test", client=fake_client(completion(usage=usage), completion(usage=usage)))
        model.respond([], [])
        model.respond([], [])
        self.assertEqual(model.last_usage, {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140, "reasoning_tokens": 30})
        self.assertEqual(model.total_usage["total_tokens"], 280)
        self.assertEqual(model.total_usage["reasoning_tokens"], 60)
        self.assertEqual(model.request_count, 2)
        model.total_usage["total_tokens"] = 0
        self.assertEqual(model.total_usage["total_tokens"], 280)

    def test_usage_is_recorded_for_received_but_invalid_response(self):
        response = completion(None, reasoning="private", usage={"prompt_tokens": 3, "completion_tokens": 7})
        model = OpenAIChatCompletionsModel("test", client=fake_client(response))
        with self.assertRaises(RuntimeError):
            model.respond([], [])
        self.assertEqual(model.total_usage["total_tokens"], 10)
        self.assertEqual(model.request_count, 1)

    def test_missing_usage_resets_last_usage_without_erasing_total(self):
        model = OpenAIChatCompletionsModel("test", client=fake_client(completion(usage={"total_tokens": 20}), completion()))
        model.respond([], [])
        model.respond([], [])
        self.assertEqual(model.last_usage["total_tokens"], 0)
        self.assertEqual(model.total_usage["total_tokens"], 20)

    def test_null_reasoning_usage_details_are_optional(self):
        for details in [None, {"reasoning_tokens": None}]:
            with self.subTest(details=details):
                usage = {"prompt_tokens": 2, "completion_tokens": 5, "completion_tokens_details": details}
                model = OpenAIChatCompletionsModel("test", client=fake_client(completion(usage=usage)))
                model.respond([], [])
                self.assertEqual(model.last_usage["reasoning_tokens"], 0)
                self.assertEqual(model.total_usage["total_tokens"], 7)

    def test_transport_failure_is_not_retried_or_fabricated_as_usage(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = ConnectionError("unavailable")
        model = OpenAIChatCompletionsModel("test", client=client)
        with self.assertRaises(ConnectionError):
            model.respond([], [])
        client.chat.completions.create.assert_called_once()
        self.assertEqual(model.request_count, 0)
        self.assertEqual(model.total_usage["total_tokens"], 0)

    def test_environment_configuration_reaches_sdk(self):
        sdk = MagicMock()
        with patch.dict(sys.modules, {"openai": sdk}), patch.dict(os.environ, {
            "OPENAI_API_KEY": "test-secret", "OPENAI_BASE_URL": "http://localhost:18080/v1",
            "OPENAI_MODEL": "MiniMax-M4", "AGENT_INSTRUCTIONS": "Be brief",
        }, clear=True):
            model = OpenAIChatCompletionsModel.from_env()
        sdk.OpenAI.assert_called_once_with(api_key="test-secret", base_url="http://localhost:18080/v1", timeout=120.0, max_retries=0)
        self.assertEqual(model._model, "MiniMax-M4")
        self.assertEqual(model._instructions, "Be brief")

    def test_missing_model_environment_is_actionable(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "OPENAI_MODEL is required"):
            OpenAIChatCompletionsModel.from_env(client=fake_client(completion()))

    def test_constructor_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            OpenAIChatCompletionsModel(" ", client=fake_client())
        for timeout in [0, -1, float("inf"), float("nan")]:
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                OpenAIChatCompletionsModel("test", timeout_seconds=timeout, client=fake_client())


class AsyncChatCompletionsModelTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_agent_runs_tool_batch_and_observes_usage(self):
        calls = [function_call(), function_call("word_count", '{"text":"one two"}', "call_2")]
        client = fake_client(
            completion(None, calls=calls, finish="tool_calls", usage={"total_tokens": 15}),
            completion("42 and 2", usage={"total_tokens": 8}),
            async_=True,
        )
        model = AsyncOpenAIChatCompletionsModel("test", client=client)
        run = await AsyncAgent(model, build_default_registry()).run("two tasks")
        self.assertEqual(run.answer, "42 and 2")
        messages = client.chat.completions.requests[1]["messages"]
        self.assertEqual([message["tool_call_id"] for message in messages if message["role"] == "tool"], ["call_1", "call_2"])
        self.assertEqual(model.total_usage["total_tokens"], 23)
        self.assertEqual(model.request_count, 2)

    async def test_async_rejects_reasoning_only(self):
        model = AsyncOpenAIChatCompletionsModel("test", client=fake_client(completion(None, reasoning="private"), async_=True))
        with self.assertRaisesRegex(RuntimeError, "public answer"):
            await model.respond([], [])

    async def test_async_sdk_retry_and_timeout_configuration(self):
        sdk = MagicMock()
        with patch.dict(sys.modules, {"openai": sdk}):
            AsyncOpenAIChatCompletionsModel("test", api_key="test-key", base_url="http://localhost/v1", timeout_seconds=45)
        sdk.AsyncOpenAI.assert_called_once_with(api_key="test-key", base_url="http://localhost/v1", timeout=45, max_retries=0)


if __name__ == "__main__":
    unittest.main()
