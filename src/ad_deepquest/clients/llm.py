from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

from agentscope.credential import DeepSeekCredential, OpenAICredential
from agentscope.formatter import OpenAIResponseFormatter
from agentscope.model import DeepSeekChatModel, OpenAIChatModel, OpenAIResponseModel
from openai import AsyncOpenAI

from ..config import AppConfig, ModelProfile


class DMXResponseFormatter(OpenAIResponseFormatter):
    """Format DMX tool history without replaying stored reasoning IDs."""

    async def format(self, msgs: list[Any]) -> list[dict[str, Any]]:
        items = await super().format(msgs)
        return [item for item in items if item.get("type") != "reasoning"]


def _uses_dmx_gpt56(base_url: str, model: str) -> bool:
    hostname = (urlparse(base_url).hostname or "").lower()
    is_dmx = hostname in {"dmxapi.cn", "dmxapi.com"} or hostname.endswith((".dmxapi.cn", ".dmxapi.com"))
    return is_dmx and model.lower().startswith("gpt-5.6")


def supports_temperature(config: AppConfig, profile: ModelProfile) -> bool:
    """Return whether the configured endpoint accepts temperature."""
    return not _uses_dmx_gpt56(config.gateway.base_url, profile.model)


def _is_claude_model(model: str) -> bool:
    return "claude-" in model.lower().replace("_", "-")


def _is_deepseek_model(model: str) -> bool:
    return "deepseek" in model.lower()


def build_async_openai_client(config: AppConfig, profile: ModelProfile) -> AsyncOpenAI:
    try:
        api_key = os.environ[config.gateway.api_key_env]
    except KeyError as exc:
        raise RuntimeError(f"Missing API key environment variable: {config.gateway.api_key_env}") from exc
    return AsyncOpenAI(api_key=api_key, base_url=config.gateway.base_url,
                       timeout=profile.timeout_seconds, max_retries=0)


def build_agentscope_model(
    config: AppConfig,
    profile: ModelProfile,
) -> DeepSeekChatModel | OpenAIChatModel | OpenAIResponseModel:
    try:
        api_key = os.environ[config.gateway.api_key_env]
    except KeyError as exc:
        raise RuntimeError(f"Missing API key environment variable: {config.gateway.api_key_env}") from exc
    parameters: dict[str, Any] = {"max_tokens": profile.max_output_tokens}
    if profile.temperature is not None and supports_temperature(config, profile):
        parameters["temperature"] = profile.temperature
    common = {
        "model": profile.model, "stream": False, "max_retries": 0,
        "context_size": profile.context_size,
        "client_kwargs": {"timeout": profile.timeout_seconds, "max_retries": 0},
    }
    if _is_deepseek_model(profile.model):
        parameters.update(
            thinking_enable=True,
            reasoning_effort=(
                profile.reasoning_effort
                if profile.reasoning_effort in {"high", "max"}
                else "high"
            ),
        )
        return DeepSeekChatModel(
            credential=DeepSeekCredential(
                api_key=api_key,
                base_url=config.gateway.base_url,
            ),
            parameters=DeepSeekChatModel.Parameters(**parameters),
            **common,
        )

    common["credential"] = OpenAICredential(
        api_key=api_key,
        base_url=config.gateway.base_url,
    )
    if _is_claude_model(profile.model):
        return OpenAIChatModel(parameters=OpenAIChatModel.Parameters(**parameters), **common)
    if profile.reasoning_effort is not None:
        parameters.update(thinking_enable=True, reasoning_effort=profile.reasoning_effort)
    return OpenAIResponseModel(
        parameters=OpenAIResponseModel.Parameters(**parameters),
        formatter=DMXResponseFormatter() if _uses_dmx_gpt56(config.gateway.base_url, profile.model) else None,
        **common,
    )
