"""Small cancellation-safe lifecycle primitive for request-owned resources."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Callable


class AsyncCloseOnce:
    """Share one cleanup task and finish it before propagating caller cancellation."""

    def __init__(self, close: Callable[[], Any] | None) -> None:
        self._close = close
        self._task: asyncio.Task[None] | None = None

    async def _invoke(self) -> None:
        if self._close is not None:
            result = self._close()
            if inspect.isawaitable(result):
                await result

    async def close(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._invoke())
        cancellation: asyncio.CancelledError | None = None
        while True:
            try:
                await asyncio.shield(self._task)
                break
            except asyncio.CancelledError as exc:
                if self._task.cancelled():
                    raise cancellation or exc
                # Repeated caller cancellation must not orphan the cleanup task.
                cancellation = cancellation or exc
            except BaseException:
                if cancellation is not None:
                    raise cancellation
                raise
        if cancellation is not None:
            raise cancellation
