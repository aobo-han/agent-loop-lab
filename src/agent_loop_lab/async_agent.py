"""Async agent loop with model/tool timeouts and the same message contract."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import math
from time import perf_counter
from typing import Protocol, Sequence
from uuid import uuid4

from .agent import AgentRun
from .context import ContextManager
from .guardrails import RunBudget, SafeToolApprovalPolicy, ToolApprovalPolicy
from .lifecycle import AsyncCloseOnce
from .models import Message, ModelResponse, ToolCall, ToolError, ToolResult
from .tools import ToolRegistry
from .tracing import TraceEvent, TraceSink


class AsyncModelAdapter(Protocol):
    async def respond(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]],
    ) -> ModelResponse: ...


class AsyncAgent:
    def __init__(
        self,
        model: AsyncModelAdapter,
        tools: ToolRegistry,
        *,
        max_steps: int = 8,
        model_timeout_seconds: float = 30.0,
        tracer: TraceSink | None = None,
        context_manager: ContextManager | None = None,
        budget: RunBudget | None = None,
        approval_policy: ToolApprovalPolicy | None = None,
        owns_model: bool = False,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if not math.isfinite(model_timeout_seconds) or model_timeout_seconds <= 0:
            raise ValueError("model_timeout_seconds must be positive and finite")
        self._model = model
        self._tools = tools
        self._budget = budget or RunBudget(max_steps=max_steps)
        self._model_timeout_seconds = model_timeout_seconds
        self._tracer = tracer
        self._context_manager = context_manager
        self._approval_policy = approval_policy or SafeToolApprovalPolicy()
        self._model_closer = AsyncCloseOnce(getattr(model, "close", None)) if owns_model else None
        self._closed = False

    async def aclose(self) -> None:
        """Close a model owned by this agent; caller-owned models stay open."""
        if self._model_closer is not None:
            self._closed = True
            await self._model_closer.close()

    async def run(
        self,
        user_input: str,
        *,
        history: Sequence[Message] = (),
        memories: Sequence[str] = (),
    ) -> AgentRun:
        if not user_input.strip():
            raise ValueError("user_input cannot be empty")
        if self._closed:
            raise RuntimeError("Agent is closed")

        run_id = uuid4().hex
        messages = list(history)
        messages.append(Message(role="user", content=user_input.strip()))
        self._emit(run_id, "run_started", 0, {"history_messages": len(history)})
        deadline = perf_counter() + self._budget.max_wall_time_seconds
        tool_calls_used = 0

        def time_budget_run(step: int) -> AgentRun:
            self._emit(run_id, "run_finished", step, {"reason": "time_budget"})
            return AgentRun(None, tuple(messages), step, "time_budget", run_id,
                            "Run exceeded its wall-time budget")

        def model_timeout_run(step: int) -> AgentRun:
            self._emit(run_id, "run_finished", step, {"reason": "model_timeout"})
            return AgentRun(
                None, tuple(messages), step, "model_timeout", run_id,
                f"Model request timed out (limit {self._model_timeout_seconds:g}s)",
            )

        for step in range(1, self._budget.max_steps + 1):
            if perf_counter() >= deadline:
                return time_budget_run(step - 1)
            schemas = self._tools.schemas()
            selection = (
                self._context_manager.build(tuple(messages), schemas, memories)
                if self._context_manager is not None
                else (
                    ContextManager().build(tuple(messages), schemas, memories)
                    if memories
                    else None
                )
            )
            model_messages = selection.messages if selection is not None else tuple(messages)
            self._emit(
                run_id,
                "model_requested",
                step,
                {
                    "messages": len(model_messages),
                    "dropped_messages": selection.dropped_messages if selection else 0,
                    "estimated_input_tokens": (
                        selection.estimated_input_tokens if selection else None
                    ),
                    "retrieved_memories": (
                        selection.retrieved_memories if selection else 0
                    ),
                },
            )
            requested_at = perf_counter()
            remaining = deadline - requested_at
            if remaining <= 0:
                return time_budget_run(step - 1)
            budget_limits_model = remaining <= self._model_timeout_seconds
            model_deadline = min(deadline, requested_at + self._model_timeout_seconds)
            try:
                response, wait_timed_out = await self._respond_with_timeout(
                    model_messages, schemas, min(self._model_timeout_seconds, remaining),
                )
            except (TimeoutError, asyncio.TimeoutError):
                return model_timeout_run(step)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                self._emit(run_id, "run_finished", step, {"reason": "model_error"})
                return AgentRun(
                    None,
                    tuple(messages),
                    step,
                    "model_error",
                    run_id,
                    error,
                )

            if wait_timed_out:
                return time_budget_run(step) if budget_limits_model else model_timeout_run(step)
            assert response is not None
            if perf_counter() >= deadline:
                return time_budget_run(step)
            if perf_counter() >= model_deadline:
                return model_timeout_run(step)
            if response.final_answer is not None:
                messages.append(Message(role="assistant", content=response.final_answer))
                self._emit(run_id, "run_finished", step, {"reason": "final_answer"})
                return AgentRun(
                    response.final_answer,
                    tuple(messages),
                    step,
                    "final_answer",
                    run_id,
                )

            calls = response.requested_tool_calls()
            if not calls:
                raise RuntimeError("Model returned neither an answer nor a tool call")
            if tool_calls_used + len(calls) > self._budget.max_tool_calls:
                self._emit(run_id, "run_finished", step, {"reason": "max_tool_calls"})
                return AgentRun(
                    None,
                    tuple(messages),
                    step,
                    "max_tool_calls",
                    run_id,
                    "Run exceeded its tool-call budget",
                )
            tool_calls_used += len(calls)

            prepared_calls = []
            approved_calls = []
            approval_results = {}
            for index, original_call in enumerate(calls, start=1):
                call = original_call
                if call.call_id is None:
                    call = replace(call, call_id=f"call_{run_id}_{step}_{index}")
                prepared_calls.append(call)
                spec = self._tools.get(call.name)
                approved = spec is None or self._approval_policy.approve(call, spec)
                self._emit(
                    run_id,
                    "tool_started",
                    step,
                    {"tool": call.name, "approved": approved},
                )
                if approved:
                    approved_calls.append(call)
                else:
                    approval_results[call.call_id] = self._tools.approval_required(call.name)

            results, budget_expired = await self._execute_tools(approved_calls, deadline)
            executed = iter(results)
            for call in prepared_calls:
                result = approval_results.get(call.call_id) or next(executed)
                messages.append(
                    Message(
                        role="assistant",
                        content=f"tool_call:{call.name} arguments={dict(call.arguments)!r}",
                        tool_call=call,
                        call_id=call.call_id,
                    )
                )
                messages.append(
                    Message(
                        role="tool",
                        name=result.name,
                        content=f"ok={result.ok} content={result.content}",
                        call_id=call.call_id,
                        tool_result=result,
                    )
                )
                self._emit(
                    run_id,
                    "tool_finished",
                    step,
                    {
                        "tool": result.name,
                        "ok": result.ok,
                        "attempts": result.attempts,
                        "duration_ms": result.duration_ms,
                    },
                )

            if budget_expired or perf_counter() >= deadline:
                return time_budget_run(step)

        self._emit(
            run_id,
            "run_finished",
            self._budget.max_steps,
            {"reason": "max_steps"},
        )
        return AgentRun(
            None,
            tuple(messages),
            self._budget.max_steps,
            "max_steps",
            run_id,
        )

    async def _respond_with_timeout(
        self, messages: Sequence[Message], schemas: Sequence[dict[str, object]], timeout: float,
    ) -> tuple[ModelResponse | None, bool]:
        """Distinguish our timer from a provider raising its own TimeoutError."""
        task = asyncio.create_task(self._model.respond(messages, schemas))
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
            if task in done:
                return task.result(), False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return None, True
        except BaseException:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise

    async def _execute_tools(
        self, calls: list[ToolCall], deadline: float,
    ) -> tuple[tuple[ToolResult, ...], bool]:
        """Keep completed observations and settle cancelled tasks before returning."""
        if not calls:
            return (), False
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return tuple(self._budget_tool_result(call, started=False) for call in calls), True
        tasks = [asyncio.create_task(self._tools.execute_async(call)) for call in calls]
        try:
            _, pending = await asyncio.wait(tasks, timeout=remaining)
            for task in pending:
                task.cancel()
            # Waiting for cancellation avoids orphan tasks. Cooperative cleanup
            # may take extra time; running thread work cannot be forcibly stopped.
            await asyncio.gather(*tasks, return_exceptions=True)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        results = tuple(
            self._budget_tool_result(call, started=True)
            if task.cancelled() and task in pending else task.result()
            for call, task in zip(calls, tasks)
        )
        return results, bool(pending)

    @staticmethod
    def _budget_tool_result(call: ToolCall, *, started: bool) -> ToolResult:
        message = (
            "Run deadline cancelled the tool wait; execution outcome is unknown"
            if started else "Run deadline expired before the tool started"
        )
        return ToolResult(
            name=call.name, ok=False, content=message, attempts=0,
            error=ToolError("RUN_TIME_BUDGET", message, details={
                "execution_started": started,
                "completion_unknown": started,
                "attempt_count_unknown": started,
            }),
        )

    def _emit(
        self,
        run_id: str,
        kind: str,
        step: int,
        details: dict[str, object],
    ) -> None:
        if self._tracer is not None:
            self._tracer.emit(TraceEvent(run_id, kind, step, details))
