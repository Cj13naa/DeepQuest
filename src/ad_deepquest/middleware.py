from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agentscope.agent import Agent
from agentscope.middleware import MiddlewareBase

from .config import RetryConfig
from .retry import retry_forever


class ReconnectMiddleware(MiddlewareBase):
    """Retry transient AgentScope model and context-compression failures."""

    def __init__(self, retry_config: RetryConfig) -> None:
        self._retry = retry_config

    async def on_model_call(
        self,
        agent: Agent,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Awaitable[Any]],
    ) -> Any:
        return await retry_forever(
            lambda: next_handler(**input_kwargs),
            operation_name=f"AgentScope model call: {agent.name}",
            initial_delay_seconds=self._retry.initial_delay_seconds,
            max_delay_seconds=self._retry.max_delay_seconds,
        )

    async def on_compress_context(
        self,
        agent: Agent,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Awaitable[None]],
    ) -> None:
        await retry_forever(
            lambda: next_handler(**input_kwargs),
            operation_name=f"AgentScope context compression: {agent.name}",
            initial_delay_seconds=self._retry.initial_delay_seconds,
            max_delay_seconds=self._retry.max_delay_seconds,
        )


class UsageCollectorMiddleware(MiddlewareBase):
    """Accumulate usage from every underlying AgentScope model call."""

    def __init__(self) -> None:
        self._usage = {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens": 0,
        }

    async def on_model_call(
        self,
        agent: Agent,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Awaitable[Any]],
    ) -> Any:
        response = await next_handler(**input_kwargs)
        usage = getattr(response, "usage", None)
        if usage is not None:
            fields = {
                "input_tokens": "input_tokens",
                "cached_input_tokens": "cache_input_tokens",
                "cache_creation_input_tokens": "cache_creation_input_tokens",
                "output_tokens": "output_tokens",
            }
            for target, source in fields.items():
                self._usage[target] += int(getattr(usage, source, 0) or 0)
        return response

    def snapshot(self) -> dict[str, int]:
        return self._usage.copy()
