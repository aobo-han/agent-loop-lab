"""Select the wire protocol without coupling the agent loop to a provider."""

from __future__ import annotations

import os
from typing import Any

from .agent import ModelAdapter
from .async_agent import AsyncModelAdapter
from .chat_model import AsyncOpenAIChatCompletionsModel, OpenAIChatCompletionsModel
from .openai_model import AsyncOpenAIResponsesModel, OpenAIResponsesModel


def model_api_from_env() -> str:
    protocol = os.getenv("AGENT_MODEL_API", "responses").strip().lower()
    if protocol not in {"responses", "chat_completions"}:
        raise ValueError("AGENT_MODEL_API must be responses or chat_completions")
    return protocol


def model_from_env(*, client: Any | None = None) -> ModelAdapter:
    if model_api_from_env() == "chat_completions":
        return OpenAIChatCompletionsModel.from_env(client=client)
    return OpenAIResponsesModel.from_env(client=client)


def async_model_from_env(*, client: Any | None = None) -> AsyncModelAdapter:
    if model_api_from_env() == "chat_completions":
        return AsyncOpenAIChatCompletionsModel.from_env(client=client)
    return AsyncOpenAIResponsesModel.from_env(client=client)
