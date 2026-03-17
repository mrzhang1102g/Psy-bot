"""长期记忆工具与 Provider。"""

from __future__ import annotations

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from ..repositories import MemoryRepository
from .common import ensure_serializable, get_runtime_identifiers
from .registry import ToolProvider, ToolSelectionContext


class MemoryToolProvider(ToolProvider):
    """提供长期记忆读取与写入工具。"""

    name = "memory"

    def __init__(self, memory_repository: MemoryRepository) -> None:
        """初始化记忆工具 Provider。"""

        self._memory_repository = memory_repository

    def can_load(self, context: ToolSelectionContext) -> bool:
        """记忆工具始终允许加载。"""

        return True

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """记忆工具作为基础工具始终激活。"""

        return True

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回记忆工具激活原因。"""

        return "基础轮次默认提供长期记忆读取与写入能力。"

    def get_tools(self) -> list[BaseTool]:
        """返回记忆相关工具。"""

        memory_repository = self._memory_repository

        @tool("get_memory_snapshot")
        def get_memory_snapshot(runtime: ToolRuntime) -> dict:
            """读取当前用户的长期记忆快照。"""

            user_id, _ = get_runtime_identifiers(runtime)
            snapshot = memory_repository.get_snapshot(user_id)
            return ensure_serializable(snapshot)

        @tool("remember_memory_fact")
        def remember_memory_fact(fact: str, runtime: ToolRuntime) -> dict:
            """向长期记忆中追加一条用户事实。"""

            user_id, _ = get_runtime_identifiers(runtime)
            snapshot = memory_repository.remember_fact(user_id, fact)
            return ensure_serializable(snapshot)

        return [get_memory_snapshot, remember_memory_fact]
