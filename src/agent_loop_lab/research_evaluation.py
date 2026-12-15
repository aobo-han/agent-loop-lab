"""Synthetic, oracle-scored context experiments inspired by recent evaluations.

These fixtures are original and are not a reproduction of any published benchmark.
Gold values are used only by scoring; selectors receive history and query alone.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from math import comb
import random
from statistics import fmean
from typing import Any, Mapping, Sequence

from .chat_model import OpenAIChatCompletionsModel
from .context import ContextBudget, ContextManager
from .models import Message, ToolCall, ToolResult


STRATEGIES = ("full", "recent", "query_evidence", "no_context")
FAMILIES = ("lookup", "multi_fact", "correction", "structured_record")


@dataclass(frozen=True)
class ResearchCase:
    case_id: str
    family: str
    query: str
    history: tuple[Message, ...]
    expected_fields: Mapping[str, str]
    evidence_by_field: Mapping[str, str]
    metadata: Mapping[str, Any]

    def oracle(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id, "family": self.family,
            "expected_fields": dict(self.expected_fields),
            "evidence_by_field": dict(self.evidence_by_field),
            "metadata": dict(self.metadata),
        }


def _secret(rng: random.Random) -> str:
    return "v_" + f"{rng.getrandbits(80):020x}"


def generate_cases(count: int = 120, *, seed: int = 20261215, distractors: int = 64) -> tuple[ResearchCase, ...]:
    if count < 1:
        raise ValueError("count must be positive")
    if type(distractors) is not int or distractors < 8:
        raise ValueError("distractors must be an integer of at least 8")
    cases = []
    for index in range(count):
        rng = random.Random(f"{seed}:{index}")
        family = FAMILIES[index % len(FAMILIES)]
        language = ("en", "zh", "mixed")[(index // 4) % 3]
        position = ("early", "middle", "late")[(index // 12) % 3]
        high_overlap = bool((index // 4) % 2)
        entity = "entity_" + f"{rng.getrandbits(48):012x}"
        fields = ("access_code", "window_code") if language == "en" else (
            ("门禁码", "窗口码") if language == "zh" else ("access_code", "窗口码")
        )
        wanted = fields[:1] if family == "lookup" else fields
        expected = {field: _secret(rng) for field in wanted}

        def record(record_entity, field, value, *, update=False):
            if language == "zh":
                return f"{'明确更新' if update else '记录'}：实体={record_entity}；字段={field}；值={value}。"
            prefix = "EXPLICIT UPDATE" if update else "RECORD"
            return f"{prefix}: entity={record_entity}; field={field}; value={value}."

        noise = []
        for number in range(distractors):
            other = entity + f"_ARCHIVE_{number}" if high_overlap else f"other_{rng.getrandbits(48):012x}"
            noise.append(record(other, fields[number % len(fields)], _secret(rng)))
        evidence = {field: record(entity, field, value) for field, value in expected.items()}
        decisive = list(evidence.values())
        old_value = None
        if family == "correction":
            old_value = _secret(rng)
            decisive[0] = record(entity, fields[0], old_value)
            evidence[fields[0]] = record(entity, fields[0], expected[fields[0]], update=True)
        insertion = {"early": 1, "middle": len(noise) // 2, "late": len(noise) - 1}[position]
        texts = noise[:insertion] + decisive + noise[insertion:]
        if family == "correction":
            # The correction is a later observed write, not an injected final-state answer.
            texts.insert(min(insertion + len(decisive) + 4, len(texts)), evidence[fields[0]])
        history = tuple(Message("user", text) for text in texts)
        if family == "structured_record":
            call = ToolCall("read_records", {"collection": "fixture"}, call_id="fixture_records")
            result = ToolResult("read_records", True, "Records returned", data={"records": texts})
            history = (
                Message("assistant", "Read archive", tool_call=call, call_id=call.call_id),
                Message("tool", result.content, name=call.name, call_id=call.call_id, tool_result=result),
            )
        keys = json.dumps(list(wanted), ensure_ascii=False)
        if language == "zh":
            query = (f"请仅依据实体完全匹配 {entity} 的记录，返回字段 {keys} 的当前值。"
                     "后续明确更新只替换对应字段，其他字段保持不变。仅输出一个JSON对象，"
                     "键名使用所列字段；缺少证据的值填null。归档后缀实体不等于该实体。")
        else:
            query = (f"For exact entity {entity}, return the current values of fields {keys}. "
                     "A later EXPLICIT UPDATE replaces only that field; other fields remain unchanged. "
                     "Return one JSON object with those exact keys, using null where evidence is missing. "
                     "Entities with ARCHIVE suffixes are different entities.")
        if language == "mixed":
            query += " 请保留未被修改的字段，只依据精确实体的记录。"
        case_id = f"{family}-{seed}-{index:04d}" + (f"-d{distractors}" if distractors != 64 else "")
        cases.append(ResearchCase(
            case_id, family, query, history, expected, evidence,
            {"base_case_id": case_id, "seed": seed, "index": index, "language": language,
             "evidence_position": position, "high_overlap": high_overlap, "old_value": old_value,
             "distractor_count": distractors},
        ))
    return tuple(cases)


def build_messages(case: ResearchCase, strategy: str, *, input_budget: int = 1000) -> list[dict[str, Any]]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    if input_budget < 64:
        raise ValueError("input_budget must be at least 64")
    messages = (*case.history, Message("user", case.query))
    if strategy == "no_context":
        chosen = messages[-1:]
    elif strategy == "full":
        chosen = messages
    else:
        manager = ContextManager(
            ContextBudget(max_input_tokens=input_budget, reserved_output_tokens=0, summary_tokens=0, memory_tokens=0),
            strategy="evidence" if strategy == "query_evidence" else "recent",
        )
        chosen = manager.build(messages, query=case.query).messages
    return OpenAIChatCompletionsModel._to_messages(chosen)


def make_tasks(
    cases: Sequence[ResearchCase], *, strategies: Sequence[str] = STRATEGIES,
    repeats: int = 3, input_budget: int = 1000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if repeats < 1:
        raise ValueError("repeats must be positive")
    tasks, requests = [], []
    for case in cases:
        for strategy in strategies:
            messages = build_messages(case, strategy, input_budget=input_budget)
            digest = sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            for repeat in range(repeats):
                run_id = f"{case.case_id}__{strategy}__r{repeat}"
                metadata = {key: value for key, value in case.metadata.items() if key != "old_value"}
                metadata.update({"case_id": case.case_id, "family": case.family, "strategy": strategy,
                                 "repeat": repeat, "input_budget": input_budget, "payload_sha256": digest})
                tasks.append({"id": run_id, "kind": "scored_evaluation", "messages": messages, "metadata": metadata})
                requests.append({"id": run_id, "metadata": metadata,
                                 "request": {"model": "MiniMax-M4", "messages": messages}})
    return tasks, requests


def effective_payload_text(messages: Sequence[Mapping[str, Any]]) -> str:
    """Read what Chat actually receives, including structured tool observations."""
    pieces = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            pieces.append(content)
            # Tool-result JSON escapes nested strings; decode for exact textual evidence.
            if message.get("role") == "tool":
                try:
                    pieces.extend(_string_leaves(json.loads(content)))
                except (ValueError, TypeError):
                    pass
        for call in message.get("tool_calls") or ():
            arguments = call.get("function", {}).get("arguments")
            if isinstance(arguments, str):
                pieces.append(arguments)
                try:
                    pieces.extend(_string_leaves(json.loads(arguments)))
                except (ValueError, TypeError):
                    pass
    return "\n".join(pieces)


def _string_leaves(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for nested in value.values() for text in _string_leaves(nested)]
    if isinstance(value, list):
        return [text for nested in value for text in _string_leaves(nested)]
    return []


def score_answer(oracle: Mapping[str, Any], answer: str | None, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = oracle["expected_fields"]
    if not expected:
        raise ValueError("An oracle must have expected fields")
    error = None
    parsed = None
    try:
        parsed = json.loads(answer or "", object_pairs_hook=_unique_object)
        if not isinstance(parsed, dict):
            raise ValueError("Expected one JSON object")
    except (ValueError, TypeError):
        error = "invalid_json_object"
    correct = {key: isinstance(parsed, dict) and parsed.get(key) == value for key, value in expected.items()}
    unexpected = sorted(set(parsed) - set(expected)) if isinstance(parsed, dict) else []
    payload_text = effective_payload_text(messages)
    retained = {key: fragment in payload_text for key, fragment in oracle["evidence_by_field"].items()}
    old_value = oracle.get("metadata", {}).get("old_value")
    return {
        "passed": error is None and all(correct.values()) and not unexpected,
        "answer_accuracy": fmean(correct.values()), "field_correct": correct,
        "evidence_retention": fmean(retained.values()) if retained else 0.0,
        "field_retained": retained, "error": error, "unexpected_fields": unexpected,
        "stale_answer": bool(old_value and isinstance(parsed, dict) and old_value in parsed.values()),
    }


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def pass_k(successes: int, trials: int, k: int) -> float:
    """tau-bench pass^k: every one of k independent runs succeeds, not pass@k."""
    if not 0 <= successes <= trials or not 1 <= k <= trials:
        raise ValueError("Require 0 <= successes <= trials and 1 <= k <= trials")
    return comb(successes, k) / comb(trials, k) if successes >= k else 0.0


def summarize_runs(
    records: Sequence[Mapping[str, Any]], *, repeats: int,
    strategies: Sequence[str] = STRATEGIES, planned_case_ids: Sequence[str] | None = None,
    bootstrap_samples: int = 2000, seed: int = 0,
) -> dict[str, Any]:
    """Summarize observed outcomes and a fully paired subset without dropping failures.

    Supply a failed record for every dispatched timeout/error. Undispatched work is
    reported through planned_count/observed_count by the manifest consumer. A record
    without a completed status is an unknown transport outcome, not an implicit success.
    """
    if repeats < 1 or bootstrap_samples < 1:
        raise ValueError("repeats and bootstrap_samples must be positive")
    grouped = defaultdict(list)
    seen = set()
    for row in records:
        if row["strategy"] not in strategies or type(row["repeat"]) is not int or not 0 <= row["repeat"] < repeats:
            raise ValueError("Run is outside the planned strategy/repeat matrix")
        identity = (row["case_id"], row["strategy"], row["repeat"])
        if identity in seen:
            raise ValueError(f"Duplicate run: {identity}")
        seen.add(identity)
        grouped[(row["case_id"], row["strategy"])].append(row)
    cases = sorted(set(planned_case_ids) if planned_case_ids is not None else {row["case_id"] for row in records})
    if any(row["case_id"] not in cases for row in records):
        raise ValueError("Observed case is outside the planned case matrix")
    complete = [case_id for case_id in cases if all(
        len(grouped[(case_id, strategy)]) == repeats for strategy in strategies
    )]
    by_strategy = {}
    values_by_strategy = {}
    rng = random.Random(seed)
    for strategy in strategies:
        observed = [row for row in records if row["strategy"] == strategy]
        case_values = [fmean(bool(row["passed"]) for row in grouped[(cid, strategy)]) for cid in complete]
        values_by_strategy[strategy] = case_values
        intervals = _bootstrap_mean(case_values, rng, bootstrap_samples)
        family_values = defaultdict(list)
        for row in observed:
            family_values[row.get("family", "unknown")].append(bool(row["passed"]))
        by_strategy[strategy] = {
            "observed": len(observed), "passed": sum(bool(row["passed"]) for row in observed),
            "success_rate": fmean(bool(row["passed"]) for row in observed) if observed else None,
            "family_macro": fmean(fmean(values) for values in family_values.values()) if family_values else None,
            "by_family": {family: {"observed": len(values), "success_rate": fmean(values)}
                          for family, values in sorted(family_values.items())},
            "complete_case_success_rate": fmean(case_values) if case_values else None,
            "complete_case_ci95": intervals,
            "pass_k": {str(k): fmean(pass_k(sum(bool(r["passed"]) for r in grouped[(cid, strategy)]), repeats, k)
                                            for cid in complete) if complete else None
                       for k in (1, 3, 5) if k <= repeats},
            "mean_field_accuracy": fmean(row.get("answer_accuracy", 0) for row in observed) if observed else None,
            "mean_evidence_retention": fmean(row.get("evidence_retention", 0) for row in observed) if observed else None,
            "stale_answers": sum(bool(row.get("stale_answer")) for row in observed),
            "transport_failures": sum(row.get("status") != "completed" for row in observed),
        }
    contrasts = {}
    if "recent" in values_by_strategy:
        for strategy, values in values_by_strategy.items():
            if strategy == "recent":
                continue
            differences = [left - right for left, right in zip(values, values_by_strategy["recent"])]
            contrasts[f"{strategy}_minus_recent"] = {
                "mean": fmean(differences) if differences else None,
                "ci95": _bootstrap_mean(differences, rng, bootstrap_samples),
            }
    planned_count = len(cases) * len(strategies) * repeats
    return {"planned_count": planned_count, "observed_count": len(records),
            "unobserved_count": planned_count - len(records),
            "complete_paired_cases": len(complete), "complete_case_ids": complete,
            "incomplete_cases": len(cases) - len(complete), "strategies": by_strategy,
            "paired_differences": contrasts}


def _bootstrap_mean(values, rng, samples):
    if not values:
        return None
    means = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(samples))
    return [means[int((samples - 1) * 0.025)], means[int((samples - 1) * 0.975)]]


def _attempt_finished_normally(event: Mapping[str, Any]) -> bool:
    """Whether a finish event completed normally and can be answer-scored."""
    return (
        event.get("status") == "completed"
        and not event.get("error")
        and event.get("finish_reason") == "stop"
    )


def score_checkpoint(
    tasks: Sequence[Mapping[str, Any]], oracles: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score the first dispatched attempt per planned run, including failures.

    Extra attempts are disclosed, never selected for their answer quality. A
    started request lacking a finish event remains a failed dispatched trial.
    Planned tasks without a start event are undispatched, not fabricated runs.
    """
    task_map = {task["id"]: task for task in tasks}
    oracle_map = {oracle["case_id"]: oracle for oracle in oracles}
    if len(task_map) != len(tasks) or len(oracle_map) != len(oracles):
        raise ValueError("Task and oracle IDs must be unique")
    for task in tasks:
        metadata = task["metadata"]
        digest = sha256(json.dumps(task["messages"], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        if metadata["payload_sha256"] != digest:
            raise ValueError("Task payload changed after manifest generation")
        if metadata["case_id"] not in oracle_map:
            raise ValueError("A planned task has no oracle")
    starts, finishes, task_attempts = {}, {}, defaultdict(list)
    ignored_ids = set()
    request_config = None
    for event in events:
        if event.get("event") == "run_started":
            request_config = event.get("config")
            continue
        if event.get("event") not in {"attempt_started", "attempt_finished"}:
            continue
        task_id, attempt_id = event["task_id"], event["attempt_id"]
        if task_id not in task_map:
            ignored_ids.add(task_id)
            continue
        if event["event"] == "attempt_finished":
            start = starts.get(attempt_id)
            if start is None or start["task_id"] != task_id:
                raise ValueError("Finished attempt has no matching start")
        collection = starts if event["event"] == "attempt_started" else finishes
        if attempt_id in collection:
            raise ValueError("Duplicate checkpoint attempt event")
        collection[attempt_id] = event
        if collection is starts:
            if not isinstance(request_config, dict) or not {"model", "max_tokens"} <= set(request_config):
                raise ValueError("Dispatched attempt lacks its runner configuration")
            task = task_map[task_id]
            fingerprint_payload = {
                "task": {"task_id": task_id, "kind": task["kind"], "messages": task["messages"],
                         "sources": [], "metadata": task["metadata"]},
                "model": request_config["model"], "max_tokens": request_config["max_tokens"],
            }
            fingerprint = sha256(json.dumps(fingerprint_payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if fingerprint != event.get("fingerprint"):
                raise ValueError("Dispatched task does not match the frozen evaluation payload")
            task_attempts[task_id].append(attempt_id)
    for attempt_id, event in finishes.items():
        if attempt_id not in starts or starts[attempt_id]["task_id"] != event["task_id"]:
            raise ValueError("Finished attempt has no matching start")
        if event.get("fingerprint") != starts[attempt_id].get("fingerprint"):
            raise ValueError("Attempt fingerprint changed")
    records = []
    for task in tasks:
        attempts = task_attempts[task["id"]]
        if not attempts:
            continue
        attempt_id = attempts[0]
        result = finishes.get(attempt_id, {})
        metadata = task["metadata"]
        status = (result.get("status") or "unknown") if attempt_id in finishes else "unfinished"
        error = result.get("error")
        finished_normally = _attempt_finished_normally(result)
        if not finished_normally and status == "completed":
            status = "failed"
            error = error or "invalid_finish"
        score = score_answer(oracle_map[metadata["case_id"]],
                             result.get("content") if finished_normally else None, task["messages"])
        records.append({**metadata, **score, "task_id": task["id"], "attempt_id": attempt_id,
                        "status": status, "transport_error": error, "attempt_count": len(attempts),
                        "usage": result.get("usage"), "elapsed_seconds": result.get("elapsed_seconds")})
    return records, {
        "attempt_policy": "first dispatched attempt per task; retries never replace it",
        "planned_tasks": len(tasks), "dispatched_tasks": len(records),
        "undispatched_tasks": len(tasks) - len(records), "attempts": len(starts),
        "additional_attempts": len(starts) - len(records),
        "unfinished_attempts": len(set(starts) - set(finishes)),
        "failed_or_unknown_attempts": sum(
            not _attempt_finished_normally(event) for event in finishes.values()
        ),
        "reported_usage_all_attempts": {
            name: sum((row.get("usage") or {}).get(name) or 0 for row in finishes.values())
            for name in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")
        },
        "attempts_missing_total_usage": sum((row.get("usage") or {}).get("total_tokens") is None
                                            for row in finishes.values()) + len(set(starts) - set(finishes)),
        "ignored_unplanned_task_ids": sorted(ignored_ids),
    }
