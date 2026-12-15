import asyncio
from types import SimpleNamespace

from agent_loop_lab.research_runner import StreamingChatTransport, _usage


_SENTINEL_USAGE = {
    "prompt_tokens": None,
    "completion_tokens": None,
    "total_tokens": 0,
    "completion_tokens_details": {"reasoning_tokens": None},
}

_NORMAL_USAGE = {
    "prompt_tokens": 11,
    "completion_tokens": 7,
    "total_tokens": 18,
    "completion_tokens_details": {"reasoning_tokens": 3},
}


class _FakeStream:
    def __init__(self, chunks, error=None):
        self._chunks = list(chunks)
        self._error = error
        self._index = 0
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index < len(self._chunks):
            chunk = self._chunks[self._index]
            self._index += 1
            return chunk
        if self._error is not None:
            error = self._error
            self._error = None
            raise error
        raise StopAsyncIteration

    async def close(self):
        self.closed = True


class _FakeCompletions:
    def __init__(self, stream):
        self._stream = stream

    async def create(self, **kwargs):
        return self._stream


class _FakeClient:
    def __init__(self, stream):
        self.chat = SimpleNamespace(completions=_FakeCompletions(stream))


def _config():
    return SimpleNamespace(model="fake-model", max_tokens=64, timeout_seconds=1)


def _task():
    return SimpleNamespace(messages=[{"role": "user", "content": "question"}])


def _request(stream):
    config = _config()
    transport = StreamingChatTransport(
        "unused", "https://example.invalid", config, client=_FakeClient(stream)
    )
    return asyncio.run(transport.request(_task(), config))


def test_usage_treats_incomplete_zero_only_sentinel_as_unknown():
    assert _usage(_SENTINEL_USAGE) == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
    }


def test_usage_preserves_normal_provider_usage():
    assert _usage(_NORMAL_USAGE) == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "reasoning_tokens": 3,
    }


def test_usage_derives_total_without_double_counting_reasoning():
    usage = dict(_NORMAL_USAGE)
    usage.pop("total_tokens")

    parsed = _usage(usage)

    assert parsed["total_tokens"] == 18
    assert parsed["reasoning_tokens"] == 3


def test_timeout_after_sentinel_usage_is_uncertain():
    stream = _FakeStream(
        [{"choices": [], "usage": _SENTINEL_USAGE}],
        error=TimeoutError("timed out"),
    )

    result = _request(stream)

    assert result.error == "transport_timeout"
    assert result.usage["total_tokens"] is None
    assert result.uncertain_charge is True
    assert stream.closed is True


def test_successful_stream_keeps_normal_usage_certain():
    stream = _FakeStream(
        [
            {
                "choices": [
                    {
                        "delta": {
                            "content": "answer",
                            "reasoning_content": "private reasoning",
                        },
                        "finish_reason": "stop",
                    }
                ]
            },
            {"choices": [], "usage": _NORMAL_USAGE},
        ]
    )

    result = _request(stream)

    assert result.content == "answer"
    assert result.finish_reason == "stop"
    assert result.error is None
    assert result.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
        "reasoning_tokens": 3,
    }
    assert result.uncertain_charge is False
    assert stream.closed is True


# Register the generated function tests with this repository's unittest runner.
def load_tests(loader, tests, pattern):
    import unittest
    return unittest.TestSuite(
        unittest.FunctionTestCase(test)
        for name, test in sorted(globals().items())
        if name.startswith("test_") and callable(test)
    )
