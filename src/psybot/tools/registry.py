"""工具注册表与 Provider 协议。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from langchain_core.tools import BaseTool


@dataclass
class ToolSelectionContext:
    """描述一次工具选择所需的上下文。"""

    user_input: str
    user_id: str
    thread_id: str
    has_pending_assessment: bool
    has_latest_assessment: bool
    has_latest_report: bool
    recommendation_enabled: bool
    xhs_enabled: bool


@dataclass
class ResolvedToolset:
    """描述一次工具选择的结果。"""

    providers: list[str]
    tools: list[BaseTool]
    reasons: dict[str, str]


class ToolProvider(Protocol):
    """约束工具 Provider 的公共接口。"""

    name: str

    def can_load(self, context: ToolSelectionContext) -> bool:
        """判断当前 Provider 是否具备被加载的前置条件。"""

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """判断当前 Provider 是否应在本轮激活。"""

    def get_tools(self) -> list[BaseTool]:
        """返回当前 Provider 暴露的工具列表。"""

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回当前 Provider 的激活原因。"""


class ToolRegistry:
    """管理全部工具 Provider，并按上下文解析激活结果。"""

    def __init__(self, providers: list[ToolProvider]) -> None:
        """初始化工具注册表。"""

        self._providers = providers

    def get_all_tools(self) -> list[BaseTool]:
        """返回全部可注册的工具列表。"""

        tools: list[BaseTool] = []
        for provider in self._providers:
            tools.extend(provider.get_tools())
        return tools

    def resolve(self, context: ToolSelectionContext) -> ResolvedToolset:
        """按当前上下文选择本轮激活的工具。"""

        providers: list[str] = []
        tools: list[BaseTool] = []
        reasons: dict[str, str] = {}
        for provider in self._providers:
            if not provider.can_load(context):
                continue
            if not provider.should_activate(context):
                continue
            providers.append(provider.name)
            tools.extend(provider.get_tools())
            reasons[provider.name] = provider.get_activation_reason(context)
        return ResolvedToolset(providers=providers, tools=tools, reasons=reasons)
