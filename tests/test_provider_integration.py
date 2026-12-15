from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx
from fastapi.testclient import TestClient

from agent_loop_lab import AgentRun, Message, ToolResult
from agent_loop_lab.api import _default_agent_factory, create_app
from agent_loop_lab.chat_model import AsyncOpenAIChatCompletionsModel, OpenAIChatCompletionsModel
from agent_loop_lab.gateway_usage import GatewayUsageError, fetch_token_usage
from agent_loop_lab.model_factory import async_model_from_env, model_from_env
from agent_loop_lab.openai_model import AsyncOpenAIResponsesModel, OpenAIResponsesModel

spec = importlib.util.spec_from_file_location("minimax_demo", ROOT / "examples" / "minimax_demo.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class ProviderIntegrationTests(unittest.TestCase):
    def test_existing_configuration_defaults_to_responses(self):
        with patch.dict(os.environ, {"OPENAI_MODEL": "test"}, clear=True):
            self.assertIsInstance(model_from_env(client=object()), OpenAIResponsesModel)
            self.assertIsInstance(async_model_from_env(client=object()), AsyncOpenAIResponsesModel)

    def test_chat_protocol_can_be_selected(self):
        with patch.dict(os.environ, {"OPENAI_MODEL": "MiniMax-M4", "AGENT_MODEL_API": "chat_completions"}, clear=True):
            self.assertIsInstance(model_from_env(client=object()), OpenAIChatCompletionsModel)
            self.assertIsInstance(async_model_from_env(client=object()), AsyncOpenAIChatCompletionsModel)

    def test_unknown_protocol_does_not_silently_call_responses(self):
        with patch.dict(os.environ, {"AGENT_MODEL_API": "chat"}, clear=True):
            with self.assertRaisesRegex(ValueError, "AGENT_MODEL_API"):
                model_from_env(client=object())

    def test_service_uses_chat_tool_results_on_next_request(self):
        requests = []

        async def create(**request):
            requests.append(request)
            if len(requests) == 1:
                message = {"content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
                    "name": "calculator", "arguments": '{"expression":"6 * 7"}'}}]}
            else:
                self.assertEqual(request["messages"][-1]["tool_call_id"], "call_1")
                self.assertIn('"data": "42"', request["messages"][-1]["content"])
                message = {"content": "42"}
            return {"choices": [{"message": message, "finish_reason": "tool_calls" if len(requests) == 1 else "stop"}]}

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch.dict(os.environ, {"AGENT_MODEL_API": "chat_completions", "OPENAI_MODEL": "MiniMax-M4"}, clear=True):
            with patch("agent_loop_lab.api.async_model_from_env", side_effect=lambda: async_model_from_env(client=client)):
                with TestClient(create_app(_default_agent_factory)) as http:
                    response = http.post("/v1/chat", json={"session_id": "live-contract", "message": "6 * 7"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "42")
        self.assertEqual(response.json()["steps"], 2)

    def test_service_rejects_nonfinite_timeouts(self):
        for value in ("nan", "inf", "0", "-1"):
            with self.subTest(value=value), patch.dict(os.environ, {"AGENT_MODEL_TIMEOUT_SECONDS": value}, clear=True):
                with self.assertRaises(ValueError):
                    _default_agent_factory()


class QuotaTests(unittest.TestCase):
    payload = {"status": "active", "quota_tokens": 10000000, "used_tokens": 12, "remaining_tokens": 9999988, "request_count": 1}

    def test_free_usage_path_and_authorization(self):
        def handle(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(str(request.url), "http://gateway.test/v1/token/usage")
            self.assertEqual(request.headers["authorization"], "Bearer fake-key")
            return httpx.Response(200, json={**self.payload, "unexpected_field": "excluded"})
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            self.assertEqual(fetch_token_usage("http://gateway.test/v1/", "fake-key", client=client), self.payload)

    def test_errors_do_not_echo_raw_response(self):
        with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(401, text="secret"))) as client:
            with self.assertRaises(GatewayUsageError) as caught:
                fetch_token_usage("http://gateway.test/v1", "fake-key", client=client)
        self.assertEqual(str(caught.exception), "Quota endpoint returned HTTP 401")

    def test_invalid_quota_is_rejected(self):
        for value in (-1, True, "100"):
            with self.subTest(value=value), httpx.Client(transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={**self.payload, "remaining_tokens": value})
            )) as client:
                with self.assertRaises(GatewayUsageError):
                    fetch_token_usage("http://gateway.test/v1", "fake-key", client=client)


class LiveScoringTests(unittest.TestCase):
    def test_correct_answer_without_required_tool_fails(self):
        self.assertTrue(demo.score_run("calculator", AgentRun("42", (), 1, "final_answer")))

    def test_wrong_tool_observation_fails_even_with_correct_answer(self):
        message = Message("tool", "wrong", tool_result=ToolResult("calculator", True, "43"))
        self.assertTrue(demo.score_run("calculator", AgentRun("42", (message,), 2, "final_answer")))

    def test_two_tool_scoring_ignores_tool_order(self):
        messages = tuple(Message("tool", result, tool_result=ToolResult(name, True, result))
                         for name, result in (("word_count", "3"), ("calculator", "42")))
        self.assertEqual(demo.score_run("two-tools", AgentRun("42, 3", messages, 2, "final_answer")), [])


if __name__ == "__main__":
    unittest.main()
