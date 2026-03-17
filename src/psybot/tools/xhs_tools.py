"""小红书工具与 Provider。"""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool

from ..integrations.xhs import XhsService
from ..integrations.xhs.client import XhsServiceError
from .registry import ToolProvider, ToolSelectionContext


class XhsToolProvider(ToolProvider):
    """提供真实可调用的小红书工具。"""

    name = "xhs"

    def __init__(self, service: XhsService) -> None:
        """初始化小红书工具 Provider。"""

        self._service = service

    def can_load(self, context: ToolSelectionContext) -> bool:
        """仅在功能开关和运行依赖都满足时允许加载。"""

        if not context.xhs_enabled:
            return False
        available, _ = self._service.is_available()
        return available

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """在小红书相关请求中激活平台工具。"""

        keywords = ["小红书", "xhs", "笔记", "频道", "评论", "搜索", "种草"]
        lowered_input = context.user_input.lower()
        return any(keyword in context.user_input for keyword in keywords) or "xhs" in lowered_input

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回小红书工具激活原因。"""

        return "检测到小红书平台相关请求，激活真实平台工具。"

    def get_tools(self) -> list[BaseTool]:
        """返回小红书相关工具。"""

        service = self._service

        @tool("get_xhs_channels")
        def get_xhs_channels() -> dict:
            """获取小红书主页频道列表。"""

            return service.get_channels()

        @tool("get_xhs_homefeed_recommend")
        def get_xhs_homefeed_recommend(
            require_num: int = 10,
            category: str = "",
        ) -> dict:
            """获取小红书首页推荐笔记。"""

            return service.get_homefeed_recommend(
                require_num=require_num,
                category=category,
            )

        @tool("search_xhs_notes")
        def search_xhs_notes(
            query: str,
            require_num: int = 10,
            sort_type_choice: int = 0,
        ) -> dict:
            """根据关键词搜索小红书笔记。"""

            return service.search_note(
                query,
                require_num=require_num,
                sort_type_choice=sort_type_choice,
            )

        @tool("get_xhs_note_info")
        def get_xhs_note_info(url: str) -> dict:
            """获取小红书笔记详情。"""

            try:
                return service.get_note_info(url)
            except XhsServiceError as exc:
                return {"success": False, "message": str(exc), "note": {}}

        @tool("get_xhs_note_comments")
        def get_xhs_note_comments(
            url: str,
            require_num: int = 10,
        ) -> dict:
            """获取小红书笔记评论。"""

            try:
                return service.get_note_comments(url, require_num=require_num)
            except XhsServiceError as exc:
                return {"success": False, "message": str(exc), "comments": []}

        return [
            get_xhs_channels,
            get_xhs_homefeed_recommend,
            search_xhs_notes,
            get_xhs_note_info,
            get_xhs_note_comments,
        ]
