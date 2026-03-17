"""Agent 运行态状态定义。"""

from __future__ import annotations

from typing import Any, NotRequired

from langchain.agents.middleware.types import AgentState


class PsybotAgentState(AgentState[dict[str, Any]], total=False):
    """扩展 LangChain AgentState，补充 Psy-bot 自定义状态字段。"""

    artifacts: NotRequired[dict[str, Any]]
    state: NotRequired[dict[str, Any]]
    tool_trace: NotRequired[list[dict[str, Any]]]
