from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

from agentscope.agent import Agent, ContextConfig, InjectionConfig, ModelConfig, ReActConfig
from agentscope.message import Msg, UserMsg
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit
from agentscope.types import ReplyFinishedReason
from pydantic import BaseModel

from .clients.llm import build_agentscope_model
from .config import AppConfig, ModelProfile
from .middleware import ReconnectMiddleware, UsageCollectorMiddleware

T = TypeVar("T", bound=BaseModel)


class AgentReplyError(RuntimeError):
    pass


def build_function_tools(
    functions: list[Callable[..., Any]],
    *,
    read_only: bool = False,
) -> list[FunctionTool]:
    return [FunctionTool(function, is_concurrency_safe=False, is_read_only=read_only)
            for function in functions]


def build_toolkit(
    functions: list[Callable[..., Any]],
    *,
    read_only: bool = False,
) -> Toolkit:
    return Toolkit(tools=build_function_tools(functions, read_only=read_only))


def build_agent(name: str, system_prompt: str, profile: ModelProfile,
                config: AppConfig, toolkit: Toolkit | None = None) -> Agent:
    usage_collector = UsageCollectorMiddleware()
    agent = Agent(
        name=name, system_prompt=system_prompt,
        model=build_agentscope_model(config, profile), toolkit=toolkit or Toolkit(),
        state=AgentState(permission_context=PermissionContext(mode=PermissionMode.BYPASS)),
        middlewares=[ReconnectMiddleware(config.retry), usage_collector],
        offloader=None, model_config=ModelConfig(max_retries=0),
        context_config=ContextConfig(
            trigger_ratio=config.agentscope.context_trigger_ratio,
            reserve_ratio=config.agentscope.context_reserve_ratio,
            tool_result_limit=config.agentscope.tool_result_limit,
        ),
        react_config=ReActConfig(
            max_iters=config.agentscope.max_iters,
            structured_output_grace_iters=config.agentscope.structured_output_grace_iters,
            stop_on_reject=False,
        ),
        injection_config=InjectionConfig(inject_runtime_state=False),
    )
    agent._deepquest_usage_collector = usage_collector
    return agent


def _usage_snapshot(agent: Agent) -> dict[str, int] | None:
    collector = getattr(agent, "_deepquest_usage_collector", None)
    return collector.snapshot() if collector is not None else None


def _update_usage(
    usage: dict[str, Any] | None,
    before: dict[str, int] | None,
    after: dict[str, int] | None,
    message_usage: Any,
) -> None:
    if usage is None:
        return
    if before is not None and after is not None:
        usage.update({key: after[key] - before[key] for key in after})
    elif message_usage is not None:
        usage.update(message_usage.model_dump())


async def run_structured_task(name: str, system_prompt: str, prompt: str,
                              schema: type[T], profile: ModelProfile, config: AppConfig,
                              usage: dict[str, int] | None = None) -> T:
    agent = build_agent(name, system_prompt, profile, config)
    usage_before = _usage_snapshot(agent)
    msg: Msg = await agent.reply(UserMsg(name="pipeline", content=prompt), structured_schema=schema)
    if msg.finished_reason != ReplyFinishedReason.COMPLETED:
        raise AgentReplyError(f"{name} stopped with {msg.finished_reason}: {msg.error}")
    if msg.structured_output is None:
        raise AgentReplyError(f"{name} returned no structured output")
    _update_usage(usage, usage_before, _usage_snapshot(agent), msg.usage)
    return schema.model_validate(msg.structured_output)


async def reply_structured(
    agent: Agent,
    prompt: str,
    schema: type[T],
    usage: dict[str, Any] | None = None,
) -> T:
    usage_before = _usage_snapshot(agent)
    msg: Msg = await agent.reply(UserMsg(name="pipeline", content=prompt), structured_schema=schema)
    if msg.finished_reason != ReplyFinishedReason.COMPLETED:
        raise AgentReplyError(f"{agent.name} stopped with {msg.finished_reason}: {msg.error}")
    if msg.structured_output is None:
        raise AgentReplyError(f"{agent.name} returned no structured output")
    _update_usage(usage, usage_before, _usage_snapshot(agent), msg.usage)
    return schema.model_validate(msg.structured_output)
