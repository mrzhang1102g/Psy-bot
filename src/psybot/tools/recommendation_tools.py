"""支持性推荐工具与 Provider。"""

from __future__ import annotations

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from ..integrations.xhs import XhsService
from ..repositories import (
    DynamicProfileRepository,
    LonelinessRepository,
    RecommendationRepository,
    UserProfileRepository,
)
from ..workflows.recommendation_workflow import generate_support_recommendations
from .common import ensure_serializable, get_runtime_identifiers
from .registry import ToolProvider, ToolSelectionContext


class RecommendationToolProvider(ToolProvider):
    """提供支持性推荐生成工具。"""

    name = "recommendation"

    def __init__(
        self,
        profile_repository: UserProfileRepository,
        dynamic_profile_repository: DynamicProfileRepository,
        loneliness_repository: LonelinessRepository,
        recommendation_repository: RecommendationRepository,
        xhs_service: XhsService | None = None,
    ) -> None:
        """初始化推荐工具 Provider。"""

        self._profile_repository = profile_repository
        self._dynamic_profile_repository = dynamic_profile_repository
        self._loneliness_repository = loneliness_repository
        self._recommendation_repository = recommendation_repository
        self._xhs_service = xhs_service

    def can_load(self, context: ToolSelectionContext) -> bool:
        """仅在推荐功能开启时允许加载。"""

        return context.recommendation_enabled

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """在推荐相关意图下激活。"""

        keywords = ["推荐", "建议", "内容", "活动", "陪伴", "小红书"]
        return any(keyword in context.user_input for keyword in keywords)

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回推荐工具激活原因。"""

        return "检测到推荐、内容建议或陪伴活动意图，激活推荐工具。"

    def get_tools(self) -> list[BaseTool]:
        """返回推荐相关工具。"""

        profile_repository = self._profile_repository
        dynamic_profile_repository = self._dynamic_profile_repository
        loneliness_repository = self._loneliness_repository
        recommendation_repository = self._recommendation_repository
        xhs_service = self._xhs_service

        @tool("generate_support_recommendations")
        def generate_support_recommendations_tool(
            focus: str = "",
            runtime: ToolRuntime = None,
        ) -> dict:
            """根据用户状态生成支持性推荐，并在可用时补充小红书内容。"""

            user_id, _ = get_runtime_identifiers(runtime)
            profile = profile_repository.get_profile(user_id)
            dynamic_profile = dynamic_profile_repository.get_profile(user_id)
            latest_result = loneliness_repository.get_latest_result(user_id)
            xhs_items: list[dict[str, str]] = []
            if xhs_service is not None:
                available, _ = xhs_service.is_available()
                if available:
                    keywords = [focus] if focus.strip() else profile.static_profile.interests[:1]
                    for keyword in keywords:
                        if not keyword:
                            continue
                        search_result = xhs_service.search_note(keyword, require_num=3)
                        xhs_items.extend(search_result.get("notes", [])[:3])
            bundle = generate_support_recommendations(
                profile=profile,
                dynamic_profile=dynamic_profile,
                latest_result=latest_result,
                recommendation_repository=recommendation_repository,
                focus=focus,
                xhs_items=xhs_items,
            )
            return ensure_serializable(bundle)

        @tool("get_latest_support_recommendations")
        def get_latest_support_recommendations(runtime: ToolRuntime) -> dict:
            """读取最近一次生成的支持性推荐结果。"""

            user_id, _ = get_runtime_identifiers(runtime)
            bundle = recommendation_repository.get_latest_bundle(user_id)
            return ensure_serializable(bundle)

        return [
            generate_support_recommendations_tool,
            get_latest_support_recommendations,
        ]
