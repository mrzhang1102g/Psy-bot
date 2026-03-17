"""用户档案工具与 Provider。"""

from __future__ import annotations

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from ..repositories import DynamicProfileRepository, UserProfileRepository
from .common import ensure_serializable, get_runtime_identifiers
from .registry import ToolProvider, ToolSelectionContext


class ProfileToolProvider(ToolProvider):
    """提供静态档案与动态档案相关工具。"""

    name = "profile"

    def __init__(
        self,
        profile_repository: UserProfileRepository,
        dynamic_profile_repository: DynamicProfileRepository,
    ) -> None:
        """初始化档案工具 Provider。"""

        self._profile_repository = profile_repository
        self._dynamic_profile_repository = dynamic_profile_repository

    def can_load(self, context: ToolSelectionContext) -> bool:
        """档案工具始终允许加载。"""

        return True

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """档案工具作为基础工具始终激活。"""

        return True

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回档案工具激活原因。"""

        return "基础轮次默认提供用户档案读取与更新能力。"

    def get_tools(self) -> list[BaseTool]:
        """返回档案相关工具。"""

        profile_repository = self._profile_repository
        dynamic_profile_repository = self._dynamic_profile_repository

        @tool("get_user_profile")
        def get_user_profile(runtime: ToolRuntime) -> dict:
            """读取当前用户的静态用户档案。"""

            user_id, _ = get_runtime_identifiers(runtime)
            profile = profile_repository.get_profile(user_id)
            return ensure_serializable(profile)

        @tool("get_dynamic_profile")
        def get_dynamic_profile(runtime: ToolRuntime) -> dict:
            """读取当前用户的动态档案。"""

            user_id, _ = get_runtime_identifiers(runtime)
            profile = dynamic_profile_repository.get_profile(user_id)
            return ensure_serializable(profile)

        @tool("update_dynamic_profile")
        def update_dynamic_profile(
            summary: str = "",
            recent_topic: str = "",
            preference: str = "",
            support_need: str = "",
            runtime: ToolRuntime = None,
        ) -> dict:
            """按当前回合内容更新动态档案摘要、话题和偏好。"""

            user_id, _ = get_runtime_identifiers(runtime)
            updated = dynamic_profile_repository.merge_profile(
                user_id,
                summary=summary.strip() or None,
                recent_topics=[recent_topic] if recent_topic.strip() else None,
                preferences=[preference] if preference.strip() else None,
                support_needs=[support_need] if support_need.strip() else None,
            )
            return ensure_serializable(updated)

        return [get_user_profile, get_dynamic_profile, update_dynamic_profile]
