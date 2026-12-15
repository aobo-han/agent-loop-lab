from __future__ import annotations

import asyncio
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient
import httpx

from agent_loop_lab import AsyncAgent, ModelResponse, InMemoryTraceSink
from agent_loop_lab.api import _default_agent_factory, create_app
from agent_loop_lab.guardrails import RunBudget
from agent_loop_lab.mock_model import AsyncScriptedModel
from agent_loop_lab.models import ToolCall
from agent_loop_lab.chat_model import AsyncOpenAIChatCompletionsModel
from agent_loop_lab.openai_model import AsyncOpenAIResponsesModel
from agent_loop_lab.tools import ToolRegistry, ToolSpec, build_default_registry


class RequestLifecycleTests(unittest.TestCase):
    def test_default_factory_closes_request_model_after_success(self):
        model = AsyncMock()
        model.respond.return_value = ModelResponse.final("done")
        with patch.dict(os.environ, {"AGENT_MODEL_API": "chat_completions"}, clear=True):
            with patch("agent_loop_lab.api.async_model_from_env", return_value=model):
                with TestClient(create_app(_default_agent_factory)) as http:
                    response = http.post("/v1/chat", json={"session_id": "demo", "message": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "done")
        model.close.assert_awaited_once()

    def test_model_error_and_timeout_both_close_request_model(self):
        for failure in (RuntimeError("upstream failure"), asyncio.TimeoutError()):
            with self.subTest(failure=type(failure).__name__):
                model = AsyncMock()
                model.respond.side_effect = failure
                with patch.dict(os.environ, {}, clear=True):
                    with patch("agent_loop_lab.api.async_model_from_env", return_value=model):
                        with TestClient(create_app(_default_agent_factory)) as http:
                            response = http.post("/v1/chat", json={"session_id": "demo", "message": "hello"})
                self.assertEqual(response.status_code, 200)
                self.assertIsNone(response.json()["answer"])
                model.close.assert_awaited_once()

    def test_cleanup_failure_does_not_mask_success_or_leak_details(self):
        model = AsyncMock()
        model.respond.return_value = ModelResponse.final("done")
        model.close.side_effect = RuntimeError("sensitive upstream detail")
        with patch.dict(os.environ, {}, clear=True), self.assertLogs("agent_loop_lab.api", "WARNING") as logged:
            with patch("agent_loop_lab.api.async_model_from_env", return_value=model):
                with TestClient(create_app(_default_agent_factory)) as http:
                    response = http.post("/v1/chat", json={"session_id": "demo", "message": "hello"})
        self.assertEqual(response.json()["answer"], "done")
        self.assertNotIn("sensitive", repr(logged.output) + response.text)


class OwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_http_cancellation_during_cleanup_waits_and_preserves_cancellation(self):
        for close_error in (None, RuntimeError("cleanup failed")):
            with self.subTest(close_error=close_error):
                closing = asyncio.Event()
                release = asyncio.Event()
                settled = asyncio.Event()
                model = AsyncMock()
                model.respond.return_value = ModelResponse.final("done")

                async def close():
                    closing.set()
                    try:
                        await release.wait()
                        if close_error is not None:
                            raise close_error
                    finally:
                        settled.set()

                model.close.side_effect = close
                with patch.dict(os.environ, {}, clear=True), patch("agent_loop_lab.api.async_model_from_env", return_value=model):
                    app = create_app(_default_agent_factory)
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                        task = asyncio.create_task(client.post("/v1/chat", json={"session_id": "closing", "message": "hello"}))
                        await asyncio.wait_for(closing.wait(), 1)
                        task.cancel()
                        await asyncio.sleep(0)
                        task.cancel()
                        await asyncio.sleep(0)
                        self.assertFalse(task.done())
                        self.assertFalse(settled.is_set())
                        release.set()
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(task, 1)
                self.assertTrue(settled.is_set())
                model.close.assert_awaited_once()

    async def test_http_cancellation_closes_owned_model_and_propagates(self):
        started = asyncio.Event()
        model = AsyncMock()

        async def respond(messages, tools):
            started.set()
            await asyncio.Future()

        model.respond.side_effect = respond
        with patch.dict(os.environ, {}, clear=True), patch("agent_loop_lab.api.async_model_from_env", return_value=model):
            app = create_app(_default_agent_factory)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                task = asyncio.create_task(client.post("/v1/chat", json={"session_id": "cancelled", "message": "hello"}))
                await asyncio.wait_for(started.wait(), 1)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                session = await client.get("/v1/sessions/cancelled")
        self.assertEqual(session.json()["messages"], [])
        model.close.assert_awaited_once()

    async def test_agent_does_not_close_borrowed_model(self):
        model = AsyncMock()
        agent = AsyncAgent(model, build_default_registry())
        await agent.aclose()
        model.close.assert_not_awaited()

    async def test_owned_agent_closes_once_and_rejects_reuse(self):
        model = AsyncMock()
        agent = AsyncAgent(model, build_default_registry(), owns_model=True)
        await agent.aclose()
        await agent.aclose()
        model.close.assert_awaited_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await agent.run("hello")

    async def test_concurrent_close_calls_share_one_cleanup_task(self):
        closing = asyncio.Event()
        release = asyncio.Event()
        model = AsyncMock()

        async def close():
            closing.set()
            await release.wait()

        model.close.side_effect = close
        agent = AsyncAgent(model, build_default_registry(), owns_model=True)
        first = asyncio.create_task(agent.aclose())
        second = asyncio.create_task(agent.aclose())
        await asyncio.wait_for(closing.wait(), 1)
        release.set()
        await asyncio.gather(first, second)
        model.close.assert_awaited_once()

    async def test_adapters_keep_external_clients_open(self):
        for adapter_type in (AsyncOpenAIChatCompletionsModel, AsyncOpenAIResponsesModel):
            with self.subTest(adapter=adapter_type.__name__):
                client = AsyncMock()
                model = adapter_type("test", client=client)
                agent = AsyncAgent(model, build_default_registry(), owns_model=True)
                await agent.aclose()
                client.close.assert_not_awaited()

    async def test_adapters_close_their_own_sdk_clients_once(self):
        for adapter_type in (AsyncOpenAIChatCompletionsModel, AsyncOpenAIResponsesModel):
            with self.subTest(adapter=adapter_type.__name__):
                client = AsyncMock()
                with patch("openai.AsyncOpenAI", return_value=client):
                    model = adapter_type("test")
                await asyncio.gather(model.close(), model.close())
                client.close.assert_awaited_once()


class DeadlineTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_budget_interrupts_slow_model_before_late_answer(self):
        cancelled = asyncio.Event()

        class SlowModel:
            async def respond(self, messages, tools):
                try:
                    await asyncio.sleep(0.2)
                    return ModelResponse.final("late")
                finally:
                    cancelled.set()

        agent = AsyncAgent(SlowModel(), build_default_registry(), model_timeout_seconds=1,
                           budget=RunBudget(max_wall_time_seconds=0.02))
        run = await asyncio.wait_for(agent.run("hello"), 1)
        self.assertEqual(run.stop_reason, "time_budget")
        self.assertIsNone(run.answer)
        self.assertTrue(cancelled.is_set())

    async def test_budget_preserves_completed_and_cancelled_batch_observations(self):
        slow_cancelled = asyncio.Event()

        async def fast(arguments):
            return "observed"

        async def slow(arguments):
            try:
                await asyncio.Future()
            finally:
                slow_cancelled.set()

        registry = ToolRegistry()
        registry.register(ToolSpec("fast", "fast", {"type": "object"}, fast))
        registry.register(ToolSpec("slow", "slow", {"type": "object"}, slow))
        calls = [ToolCall("slow", {}, "a"), ToolCall("fast", {}, "b")]
        tracer = InMemoryTraceSink()
        agent = AsyncAgent(AsyncScriptedModel([ModelResponse.call_many(calls)]), registry,
                           budget=RunBudget(max_wall_time_seconds=0.03), tracer=tracer)
        run = await asyncio.wait_for(agent.run("batch"), 1)
        self.assertEqual(run.stop_reason, "time_budget")
        self.assertEqual([message.role for message in run.messages], ["user", "assistant", "tool", "assistant", "tool"])
        self.assertEqual([message.call_id for message in run.messages[1:]], ["a", "a", "b", "b"])
        slow_result, fast_result = [message.tool_result for message in run.messages if message.role == "tool"]
        self.assertEqual(slow_result.error.code, "RUN_TIME_BUDGET")
        self.assertTrue(slow_result.error.details["completion_unknown"])
        self.assertTrue(fast_result.ok)
        self.assertEqual(fast_result.data, "observed")
        self.assertTrue(slow_cancelled.is_set())
        self.assertEqual(len([event for event in tracer.events() if event.kind == "tool_finished"]), 2)

    async def test_external_cancellation_reclaims_parallel_tools(self):
        started = [asyncio.Event(), asyncio.Event()]
        cancelled = [asyncio.Event(), asyncio.Event()]
        registry = ToolRegistry()

        def handler(index):
            async def slow(arguments):
                started[index].set()
                try:
                    await asyncio.Future()
                finally:
                    cancelled[index].set()
            return slow

        for index in range(2):
            registry.register(ToolSpec(f"slow{index}", "slow", {"type": "object"}, handler(index)))
        calls = [ToolCall(f"slow{index}", {}, f"call{index}") for index in range(2)]
        agent = AsyncAgent(AsyncScriptedModel([ModelResponse.call_many(calls)]), registry)
        task = asyncio.create_task(agent.run("batch"))
        await asyncio.wait_for(asyncio.gather(*(event.wait() for event in started)), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(all(event.is_set() for event in cancelled))

    async def test_per_model_timeout_remains_distinct_from_run_budget(self):
        model = AsyncMock()

        async def respond(messages, tools):
            await asyncio.Future()

        model.respond.side_effect = respond
        run = await AsyncAgent(model, build_default_registry(), model_timeout_seconds=0.01,
                               budget=RunBudget(max_wall_time_seconds=1)).run("hello")
        self.assertEqual(run.stop_reason, "model_timeout")

    async def test_upstream_timeout_before_deadline_is_not_a_run_budget_failure(self):
        model = AsyncMock()
        model.respond.side_effect = TimeoutError("upstream timed out immediately")
        run = await AsyncAgent(model, build_default_registry(), model_timeout_seconds=120,
                               budget=RunBudget(max_wall_time_seconds=120)).run("hello")
        self.assertEqual(run.stop_reason, "model_timeout")

    async def test_late_model_that_suppresses_cancellation_cannot_return_answer(self):
        class LateModel:
            async def respond(self, messages, tools):
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return ModelResponse.final("late")

        run = await AsyncAgent(LateModel(), build_default_registry(),
                               budget=RunBudget(max_wall_time_seconds=0.01)).run("hello")
        self.assertEqual(run.stop_reason, "time_budget")
        self.assertIsNone(run.answer)

    async def test_suppressed_cancellation_cannot_bypass_per_model_timeout(self):
        class LateModel:
            async def respond(self, messages, tools):
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    return ModelResponse.final("late")

        run = await AsyncAgent(LateModel(), build_default_registry(), model_timeout_seconds=0.01,
                               budget=RunBudget(max_wall_time_seconds=1)).run("hello")
        self.assertEqual(run.stop_reason, "model_timeout")
        self.assertIsNone(run.answer)

    def test_deadline_configuration_rejects_nonfinite_values(self):
        for timeout in (float("nan"), float("inf")):
            with self.subTest(timeout=timeout):
                with self.assertRaises(ValueError):
                    RunBudget(max_wall_time_seconds=timeout)
                with self.assertRaises(ValueError):
                    AsyncAgent(AsyncMock(), build_default_registry(), model_timeout_seconds=timeout)

    async def test_run_budget_interrupts_parallel_tools(self):
        cancelled = asyncio.Event()

        async def slow(arguments):
            try:
                await asyncio.sleep(0.2)
                return "late"
            finally:
                cancelled.set()

        registry = ToolRegistry()
        registry.register(ToolSpec("slow", "slow", {"type": "object"}, slow, timeout_seconds=1))
        agent = AsyncAgent(AsyncScriptedModel([ModelResponse.call("slow", {})]), registry,
                           budget=RunBudget(max_wall_time_seconds=0.02))
        run = await asyncio.wait_for(agent.run("hello"), 1)
        self.assertEqual(run.stop_reason, "time_budget")
        self.assertTrue(cancelled.is_set())
        result = next(message.tool_result for message in run.messages if message.role == "tool")
        self.assertEqual(result.error.code, "RUN_TIME_BUDGET")


if __name__ == "__main__":
    unittest.main()
