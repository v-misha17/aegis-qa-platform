"""Retry decorator with exponential backoff and polling WaitEngine."""

from __future__ import annotations

import asyncio
import functools
import inspect
import random
import time
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")


def _compute_delay(attempt: int, base_delay_s: float, max_delay_s: float, jitter: bool) -> float:
    """Calculate delay for a given 1-based failed attempt."""
    raw_delay = min(base_delay_s * (2 ** (attempt - 1)), max_delay_s)
    if jitter:
        return random.uniform(0.0, raw_delay)
    return raw_delay


def retry_with_backoff(
    max_attempts: int = 3,
    base_delay_s: float = 0.2,
    max_delay_s: float = 5.0,
    jitter: bool = False,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Retry a sync or async callable with exponential backoff on specified exceptions."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    def decorator(func: Callable[P, T]) -> Callable[P, T]:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> Any:
                last_exc: Exception | None = None
                for attempt in range(1, max_attempts + 1):
                    try:
                        return await func(*args, **kwargs)
                    except exceptions as exc:
                        last_exc = exc
                        if attempt >= max_attempts:
                            raise
                        delay = _compute_delay(attempt, base_delay_s, max_delay_s, jitter)
                        if delay > 0:
                            await asyncio.sleep(delay)
                if last_exc is not None:  # pragma: no cover
                    raise last_exc
                raise RuntimeError("Unexpected retry state")  # pragma: no cover

            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            last_exc: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt >= max_attempts:
                        raise
                    delay = _compute_delay(attempt, base_delay_s, max_delay_s, jitter)
                    if delay > 0:
                        time.sleep(delay)
            if last_exc is not None:  # pragma: no cover
                raise last_exc
            raise RuntimeError("Unexpected retry state")  # pragma: no cover

        return sync_wrapper

    return decorator


class WaitEngine:
    """Deterministic polling engine for asynchronous conditions."""

    def until(
        self,
        predicate: Callable[[], T | None],
        timeout_s: float,
        poll_s: float = 0.05,
        message: str = "",
    ) -> T:
        """Poll `predicate` until it returns a non-None, non-False value or timeout expires."""
        if timeout_s < 0:
            raise ValueError("timeout_s must be non-negative.")
        if poll_s <= 0:
            raise ValueError("poll_s must be greater than 0.")
        deadline = time.monotonic() + timeout_s
        while True:
            result = predicate()
            if result is not None and result is not False:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                detail = message or f"Timed out after {timeout_s:.2f}s waiting for condition."
                raise TimeoutError(detail)
            time.sleep(min(poll_s, remaining))
