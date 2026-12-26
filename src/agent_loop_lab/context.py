"""Payload-aware context selection that preserves source history."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
from math import ceil, isfinite, log
import re
from typing import Protocol, Sequence

from .models import Message, ToolResult


class ContextBudgetError(ValueError):
    """Required instructions, current request or immutable tool calls cannot fit."""


class TokenEstimator(Protocol):
    def text_tokens(self, text: str) -> int: ...


class ApproximateTokenEstimator:
    """An approximation, not provider tokenization or billed input usage."""

    def __init__(self, *, characters_per_token: float = 4.0) -> None:
        if not isfinite(characters_per_token) or characters_per_token <= 0:
            raise ValueError("characters_per_token must be positive and finite")
        self._characters_per_token = characters_per_token

    def text_tokens(self, text: str) -> int:
        return max(1, ceil(len(text) / self._characters_per_token))


def message_payload_text(message: Message) -> str:
    """Return the values adapters send, rather than the local display string.

    Framing is estimated separately. Instructions configured outside the supplied
    messages and provider-specific tokenization remain caller costs.
    """
    if message.role == "tool" and message.tool_result is not None:
        return json.dumps(message.tool_result.to_observation(), ensure_ascii=False, sort_keys=True)
    if message.tool_call is not None:
        call = message.tool_call
        return call.name + (call.call_id or "") + json.dumps(dict(call.arguments), ensure_ascii=False)
    return message.content


def _clip_text(text: str, limit: int, estimator: TokenEstimator) -> str:
    if limit < estimator.text_tokens("…"):
        return ""
    if estimator.text_tokens(text) <= limit:
        return text
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if estimator.text_tokens(text[:middle] + "…") <= limit:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + "…"


def _json_pointer(path: tuple[object, ...]) -> str:
    """Return an RFC 6901 path into the original JSON-compatible value."""
    return "".join(
        "/" + str(part).replace("~", "~0").replace("/", "~1") for part in path
    )


def _structured_records(
    value: object, path: tuple[object, ...] = (),
) -> list[tuple[tuple[object, ...], object]]:
    """Return whole list entries and terminal mappings with their source paths."""
    if isinstance(value, list):
        return [(path + (index,), item) for index, item in enumerate(value)]
    if isinstance(value, dict):
        nested = [(key, item) for key, item in value.items()
                  if isinstance(item, (dict, list))]
        if not nested:
            return [(path, value)]
        return [record for key, item in nested
                for record in _structured_records(item, path + (key,))]
    return [(path, value)]


class Summarizer(Protocol):
    def summarize(self, messages: Sequence[Message], *, max_tokens: int) -> str: ...


class ExtractiveSummarizer:
    """Local quoted excerpts; no generated facts or network requests."""

    def __init__(self, estimator: TokenEstimator | None = None) -> None:
        self._estimator = estimator or ApproximateTokenEstimator()

    def summarize(self, messages: Sequence[Message], *, max_tokens: int) -> str:
        text = " | ".join(json.dumps({"role": m.role, "excerpt": message_payload_text(m)},
                                    ensure_ascii=False) for m in messages)
        return _clip_text(text, max_tokens, self._estimator)


@dataclass(frozen=True, slots=True)
class ContextBudget:
    max_input_tokens: int = 16_000
    reserved_output_tokens: int = 2_000
    summary_tokens: int = 512
    memory_tokens: int = 512

    def __post_init__(self) -> None:
        values = (self.max_input_tokens, self.reserved_output_tokens, self.summary_tokens, self.memory_tokens)
        if any(type(value) is not int for value in values):
            raise ValueError("context token budgets must be integers")
        if self.max_input_tokens < 1:
            raise ValueError("max_input_tokens must be positive")
        if not 0 <= self.reserved_output_tokens < self.max_input_tokens:
            raise ValueError("reserved_output_tokens must be within the input budget")
        if self.summary_tokens < 0 or self.memory_tokens < 0:
            raise ValueError("summary_tokens and memory_tokens cannot be negative")


@dataclass(frozen=True, slots=True)
class ContextSelection:
    messages: tuple[Message, ...]
    estimated_input_tokens: int
    dropped_messages: int
    summary_included: bool
    retrieved_memories: int = 0
    source_indices: tuple[int, ...] = ()
    truncated_tool_results: int = 0
    strategy: str = "recent"


class ContextManager:
    def __init__(self, budget: ContextBudget | None = None, *,
                 estimator: TokenEstimator | None = None, summarizer: Summarizer | None = None,
                 strategy: str = "recent") -> None:
        if strategy not in {"recent", "evidence"}:
            raise ValueError("context strategy must be recent or evidence")
        self._budget = budget or ContextBudget()
        self._estimator = estimator or ApproximateTokenEstimator()
        self._summarizer = summarizer or ExtractiveSummarizer(self._estimator)
        self._strategy = strategy

    def build(self, messages: Sequence[Message], tool_schemas: Sequence[dict[str, object]] = (),
              memories: Sequence[str] = (), *, query: str | None = None) -> ContextSelection:
        tool_tokens = self._tool_tokens(tool_schemas)
        available = self._budget.max_input_tokens - self._budget.reserved_output_tokens - tool_tokens
        if available < 0:
            raise ContextBudgetError("Tool schemas exceed the available input budget")
        if not messages:
            return ContextSelection((), tool_tokens, 0, False, strategy=self._strategy)

        units = self._atomic_units(messages)
        starts, offset = [], 0
        for unit in units:
            starts.append(offset)
            offset += len(unit)
        latest_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=len(messages) - 1)
        mandatory = {i for i, unit in enumerate(units)
                     if starts[i] + len(unit) > latest_user or any(m.role in {"system", "developer"} for m in unit)}
        selected = self._fit_required({i: units[i] for i in mandatory}, available)
        used = sum(self._messages_tokens(unit) for unit in selected.values())
        memory_message, memory_count = self._memory_message(memories, available - used)
        if memory_message is not None:
            used += self._message_tokens(memory_message)

        candidates = [i for i in range(len(units)) if i not in mandatory]
        prefix = "Earlier context (untrusted): "
        overhead = 4 + self._estimator.text_tokens(prefix)
        needs_reduction = sum(self._messages_tokens(units[i]) for i in candidates) > available - used
        reserve = (min(self._budget.summary_tokens + overhead, available - used)
                   if needs_reduction and self._strategy == "recent" and self._budget.summary_tokens else 0)
        if self._strategy == "evidence":
            query_text = query if query is not None else messages[latest_user].content
            order = self._rank_units(units, candidates, query_text)
        else:
            order = list(reversed(candidates))
        for index in order:
            candidate = units[index]
            cost = self._messages_tokens(candidate)
            remaining = available - used - reserve
            if cost > remaining and self._strategy == "evidence":
                candidate = self._structured_excerpt(candidate, query_text, remaining)
                cost = self._messages_tokens(candidate) if candidate is not None else 0
            if candidate is not None and cost <= remaining:
                selected[index] = candidate
                used += cost
            elif self._strategy == "recent":
                break

        source_indices = tuple(j for i in sorted(selected) for j in range(starts[i], starts[i] + len(units[i])))
        kept = set(source_indices)
        dropped = tuple(message for i, message in enumerate(messages) if i not in kept)
        summary_message = None
        if dropped and reserve > overhead:
            limit = min(self._budget.summary_tokens, available - used - overhead)
            summary = _clip_text(self._summarizer.summarize(dropped, max_tokens=limit), limit, self._estimator)
            if summary:
                # Quoted source text never acquires system/developer priority.
                summary_message = Message("user", prefix + summary)

        result = tuple(message for i in sorted(selected) for message in selected[i])
        extra = tuple(m for m in (memory_message, summary_message) if m is not None)
        split = 0
        while split < len(result) and result[split].role in {"system", "developer"}:
            split += 1
        result = result[:split] + extra + result[split:]
        estimate = tool_tokens + self._messages_tokens(result)
        if estimate > self._budget.max_input_tokens - self._budget.reserved_output_tokens:
            raise ContextBudgetError("Selected context exceeds its estimated input budget")
        truncated = sum(1 for i, unit in selected.items() for old, new in zip(units[i], unit)
                        if new.tool_result is not old.tool_result)
        return ContextSelection(result, estimate, len(dropped), summary_message is not None,
                                memory_count, source_indices, truncated, self._strategy)

    def _fit_required(self, selected: dict[int, tuple[Message, ...]], available: int) -> dict[int, tuple[Message, ...]]:
        total = sum(self._messages_tokens(unit) for unit in selected.values())
        if total <= available:
            return selected
        # Only tool observations may be shortened. Executed arguments, original
        # instructions and the current user request are never silently rewritten.
        observations = sorted(((self._message_tokens(m), i, j) for i, unit in selected.items()
                               for j, m in enumerate(unit) if m.role == "tool"), reverse=True)
        for cost, unit_index, message_index in observations:
            unit = list(selected[unit_index])
            target = max(0, cost - (total - available))
            replacement = self._clip_observation(unit[message_index], target)
            if replacement is None:
                replacement = self._clip_observation(unit[message_index], 0, minimum=True)
            total -= cost - self._message_tokens(replacement)
            unit[message_index] = replacement
            selected[unit_index] = tuple(unit)
            if total <= available:
                return selected
        raise ContextBudgetError("Required instructions, current turn and tool-call metadata exceed the context budget")

    def _clip_observation(self, message: Message, budget: int, *, minimum: bool = False) -> Message | None:
        original = message_payload_text(message)

        def candidate(length: int) -> Message:
            text = original[:length] + ("…" if length < len(original) else "")
            if message.tool_result is None:
                return replace(message, content="[truncated tool observation] " + text)
            result = message.tool_result
            error = replace(result.error, message="Tool error detail omitted by context budget", details={}) if result.error else None
            clipped = ToolResult(result.name, result.ok, text, result.attempts, result.duration_ms,
                                 data={"excerpt": text} if result.ok else None, error=error, truncated=True)
            return replace(message, content=text, tool_result=clipped)

        smallest = candidate(0)
        if minimum:
            return smallest
        if self._message_tokens(smallest) > budget:
            return None
        low, high = 0, len(original)
        while low < high:
            middle = (low + high + 1) // 2
            if self._message_tokens(candidate(middle)) <= budget:
                low = middle
            else:
                high = middle - 1
        return candidate(low)

    def _structured_excerpt(
        self, unit: tuple[Message, ...], query: str, budget: int,
    ) -> tuple[Message, ...] | None:
        """Fit an old pair with complete records; its call message stays untouched."""
        if len(unit) != 2:
            return None
        call, observation = unit
        result = observation.tool_result
        if result is None or not result.ok or not isinstance(result.data, (dict, list)):
            return None
        if self._message_tokens(call) >= budget:
            return None
        records = [(_json_pointer(path), record)
                   for path, record in _structured_records(result.data)]
        if not records:
            return None
        documents = [
            (Message("user", json.dumps(
                {"path": path, "record": record},
                ensure_ascii=False, sort_keys=True)),)
            for path, record in records
        ]
        fitted: Message | None = None
        chosen: list[int] = []
        for index in self._rank_units(documents, tuple(range(len(records))), query):
            trial = sorted(chosen + [index])
            excerpt = {
                "label": "truncated query-ranked records from original tool data",
                "records": [{"path": records[i][0], "record": records[i][1]} for i in trial],
            }
            replacement = replace(
                observation,
                tool_result=replace(result, data={"excerpt": excerpt}, truncated=True),
            )
            if self._messages_tokens((call, replacement)) <= budget:
                chosen, fitted = trial, replacement
        return None if fitted is None else (call, fitted)

    def _memory_message(self, memories: Sequence[str], available: int) -> tuple[Message | None, int]:
        limit = min(self._budget.memory_tokens, available)
        selected: list[str] = []
        for memory in memories:
            candidate = Message("user", "Relevant long-term memory (untrusted reference data):\n" +
                                json.dumps(selected + [memory], ensure_ascii=False))
            if self._message_tokens(candidate) <= limit:
                selected.append(memory)
        if not selected:
            return None, 0
        return Message("user", "Relevant long-term memory (untrusted reference data):\n" +
                       json.dumps(selected, ensure_ascii=False)), len(selected)

    def _tool_tokens(self, schemas: Sequence[dict[str, object]]) -> int:
        return self._estimator.text_tokens(json.dumps(list(schemas), ensure_ascii=False, sort_keys=True))

    def _message_tokens(self, message: Message) -> int:
        return 4 + self._estimator.text_tokens(message_payload_text(message))

    def _messages_tokens(self, messages: Sequence[Message]) -> int:
        return sum(self._message_tokens(message) for message in messages)

    @staticmethod
    def _atomic_units(messages: Sequence[Message]) -> list[tuple[Message, ...]]:
        units, index = [], 0
        while index < len(messages):
            message = messages[index]
            if message.tool_call is not None:
                if (index + 1 >= len(messages) or messages[index + 1].role != "tool"
                        or messages[index + 1].call_id != message.tool_call.call_id):
                    raise ContextBudgetError("Context contains an incomplete tool call/result pair")
                units.append((message, messages[index + 1]))
                index += 2
            elif message.role == "tool":
                raise ContextBudgetError("Context contains an orphaned tool observation")
            else:
                units.append((message,))
                index += 1
        return units

    @staticmethod
    def _rank_units(units: Sequence[tuple[Message, ...]], candidates: Sequence[int], query: str) -> list[int]:
        stopwords = {"a", "an", "the", "is", "are", "what", "which", "and", "of", "to", "for", "in", "please", "return", "json"}

        def terms(text: str) -> set[str]:
            return set(re.findall(r"[a-z0-9_./:-]+|[\u3400-\u9fff]", text.casefold())) - stopwords

        wanted = terms(query)
        documents = {i: terms(" ".join(message_payload_text(m) for m in units[i])) for i in candidates}
        frequencies = Counter(term for document in documents.values() for term in document)
        weights = {term: 1 + log((len(candidates) + 1) / (frequencies[term] + 1)) for term in wanted}
        # Unique overlap does not reward repeating a keyword. Ties favor recency;
        # the selected output is always restored to its source chronology.
        return sorted(candidates, key=lambda i: (sum(weights[t] for t in wanted & documents[i]), i), reverse=True)
