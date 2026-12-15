"""OpenAI-compatible Chat Completions adapters, including MiniMax-M4.

Only public answer text and structured tool calls enter the agent's history.
Provider reasoning text is deliberately neither retained nor replayed.
"""

from __future__ import annotations

import json
import math
import os
from typing import Any, Mapping, Sequence

from .models import Message, ModelResponse, ToolCall
from .lifecycle import AsyncCloseOnce


_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")


def _get(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _token_count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


class _ChatCompletionsBase:
    def _configure(
        self,
        model: str,
        instructions: str | None,
        timeout_seconds: float,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model cannot be empty")
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive and finite")
        self._model = model.strip()
        self._instructions = instructions
        self._last_usage = dict.fromkeys(_USAGE_KEYS, 0)
        self._total_usage = dict.fromkeys(_USAGE_KEYS, 0)
        self._request_count = 0

    @property
    def last_usage(self) -> dict[str, int]:
        """Usage of the last received response; absent provider fields become zero."""
        return dict(self._last_usage)

    @property
    def total_usage(self) -> dict[str, int]:
        """Usage received by this instance, not the gateway's remaining quota.

        Reasoning tokens are a subset of completion tokens, never added again to
        total_tokens. Failed requests with no response usage cannot be counted.
        """
        return dict(self._total_usage)

    @property
    def request_count(self) -> int:
        return self._request_count

    @classmethod
    def from_env(cls, *, client: Any | None = None) -> Any:
        model = os.getenv("OPENAI_MODEL", "").strip()
        if not model:
            raise RuntimeError("OPENAI_MODEL is required")
        return cls(
            model,
            instructions=os.getenv("AGENT_INSTRUCTIONS") or None,
            api_key=os.getenv("OPENAI_API_KEY") or None,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            client=client,
        )

    def _request(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]],
    ) -> dict[str, Any]:
        chat_messages = self._to_messages(messages)
        if self._instructions:
            chat_messages.insert(0, {"role": "system", "content": self._instructions})
        request: dict[str, Any] = {"model": self._model, "messages": chat_messages}
        if tools:
            request["tools"] = [self._to_tool_schema(tool) for tool in tools]
        # Do not cap max_tokens: reasoning models can exhaust a small limit
        # before producing any public answer or complete tool arguments.
        return request

    @staticmethod
    def _to_tool_schema(tool: Mapping[str, Any]) -> dict[str, Any]:
        if tool.get("type") != "function" or not tool.get("name"):
            raise ValueError("Expected a flat function tool schema")
        return {
            "type": "function",
            "function": {key: value for key, value in tool.items() if key != "type"},
        }

    @staticmethod
    def _to_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for message in messages:
            if message.role == "tool":
                if not message.call_id:
                    raise ValueError("Tool messages require call_id for Chat Completions")
                content = (
                    json.dumps(message.tool_result.to_observation(), ensure_ascii=False, sort_keys=True)
                    if message.tool_result is not None
                    else message.content
                )
                result.append({"role": "tool", "tool_call_id": message.call_id, "content": content})
            elif message.tool_call is not None:
                call = message.tool_call
                if message.role != "assistant":
                    raise ValueError("Tool calls require an assistant message")
                if not call.call_id:
                    raise ValueError("Tool calls require call_id for Chat Completions")
                payload = {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(dict(call.arguments), ensure_ascii=False),
                    },
                }
                # Consecutive assistant call messages can be replayed as a batch.
                # Keep interleaved call/result pairs in order: the local history
                # has no batch marker and later calls may depend on earlier ones.
                if result and result[-1].get("role") == "assistant" and "tool_calls" in result[-1]:
                    result[-1]["tool_calls"].append(payload)
                else:
                    result.append({"role": "assistant", "content": None, "tool_calls": [payload]})
            else:
                result.append({"role": message.role, "content": message.content})
        return result

    def _record_usage(self, response: Any) -> None:
        usage = _get(response, "usage")
        prompt = _token_count(_get(usage, "prompt_tokens"))
        completion = _token_count(_get(usage, "completion_tokens"))
        total = _get(usage, "total_tokens")
        reasoning = _get(_get(usage, "completion_tokens_details"), "reasoning_tokens")
        self._last_usage = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion if total is None else _token_count(total),
            "reasoning_tokens": _token_count(reasoning),
        }
        for key, value in self._last_usage.items():
            self._total_usage[key] += value
        self._request_count += 1

    @staticmethod
    def _parse_response(response: Any) -> ModelResponse:
        choices = _get(response, "choices")
        if not choices:
            raise RuntimeError("Model returned no Chat Completions choices")
        choice = choices[0]
        finish_reason = _get(choice, "finish_reason")
        if finish_reason == "length":
            raise RuntimeError("Model output was truncated; remove or increase the provider's token limit")
        if finish_reason == "content_filter":
            raise RuntimeError("Model output was blocked by the provider's content filter")
        message = _get(choice, "message")
        if message is None:
            raise RuntimeError("Model choice is missing a message")
        calls: list[ToolCall] = []
        call_ids: set[str] = set()
        for raw_call in _get(message, "tool_calls") or ():
            if _get(raw_call, "type") != "function":
                raise RuntimeError("Model returned an unsupported tool-call type")
            function = _get(raw_call, "function")
            name = _get(function, "name")
            call_id = _get(raw_call, "id")
            if not isinstance(name, str) or not name.strip():
                raise RuntimeError("Model function call is missing a name")
            if not isinstance(call_id, str) or not call_id.strip():
                raise RuntimeError("Model function call is missing an id")
            if call_id in call_ids:
                raise RuntimeError("Model returned duplicate tool-call ids")
            call_ids.add(call_id)
            try:
                arguments = json.loads(_get(function, "arguments"))
            except (TypeError, json.JSONDecodeError) as exc:
                raise RuntimeError("Model returned invalid tool arguments JSON") from exc
            if not isinstance(arguments, dict):
                raise RuntimeError("Model tool arguments must decode to an object")
            calls.append(ToolCall(name, arguments, call_id))
        if len(calls) == 1:
            return ModelResponse(tool_call=calls[0])
        if calls:
            return ModelResponse.call_many(calls)
        content = _get(message, "content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model returned neither public answer text nor a tool call")
        return ModelResponse.final(content.strip())


class OpenAIChatCompletionsModel(_ChatCompletionsBase):
    """Synchronous Chat Completions adapter with per-instance token accounting."""

    def __init__(
        self,
        model: str,
        *,
        instructions: str | None = None,
        client: Any | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._configure(model, instructions, timeout_seconds)
        self._owns_client = client is None
        self._closed = False
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - environment dependent.
                raise RuntimeError("Install the OpenAI extra: pip install -e '.[openai]'") from exc
            client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds, max_retries=0)
        self._client = client

    def respond(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]],
    ) -> ModelResponse:
        response = self._client.chat.completions.create(**self._request(messages, tools))
        self._record_usage(response)
        return self._parse_response(response)

    def close(self) -> None:
        if self._owns_client and not self._closed:
            self._client.close()
            self._closed = True


class AsyncOpenAIChatCompletionsModel(_ChatCompletionsBase):
    """Async equivalent used by the HTTP service; SDK retries are disabled."""

    def __init__(
        self,
        model: str,
        *,
        instructions: str | None = None,
        client: Any | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._configure(model, instructions, timeout_seconds)
        self._owns_client = client is None
        self._closed = False
        if client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:  # pragma: no cover - environment dependent.
                raise RuntimeError("Install the OpenAI extra: pip install -e '.[openai]'") from exc
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout_seconds, max_retries=0)
        self._client = client
        self._client_closer = AsyncCloseOnce(client.close) if self._owns_client else None

    async def respond(
        self,
        messages: Sequence[Message],
        tools: Sequence[dict[str, object]],
    ) -> ModelResponse:
        response = await self._client.chat.completions.create(**self._request(messages, tools))
        self._record_usage(response)
        return self._parse_response(response)

    async def close(self) -> None:
        if self._client_closer is not None:
            await self._client_closer.close()
            self._closed = True
