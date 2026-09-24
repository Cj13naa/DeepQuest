from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

logger = logging.getLogger(__name__)
T = TypeVar("T")

RETRYABLE_EXCEPTIONS = (
    APIConnectionError, APITimeoutError, RateLimitError, InternalServerError,
    httpx.TimeoutException, httpx.TransportError,
)


async def retry_forever(operation: Callable[[], Awaitable[T]], *, operation_name: str,
                        initial_delay_seconds: float, max_delay_seconds: float) -> T:
    delay = initial_delay_seconds
    while True:
        try:
            return await operation()
        except asyncio.CancelledError:
            raise
        except RETRYABLE_EXCEPTIONS as exc:
            logger.warning("%s failed temporarily: %s; retrying in %.1fs", operation_name, exc, delay)
        await asyncio.sleep(delay)
        delay = min(delay * 2, max_delay_seconds)
