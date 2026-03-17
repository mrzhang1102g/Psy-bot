"""评估报告工具与 Provider。"""

from __future__ import annotations

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from ..repositories import (
    DynamicProfileRepository,
    LonelinessRepository,
    ReportRepository,
    UserProfileRepository,
)
from ..workflows.report_workflow import generate_loneliness_report
from .common import ensure_serializable, get_runtime_identifiers
from .registry import ToolProvider, ToolSelectionContext


class ReportToolProvider(ToolProvider):
    """提供报告生成与读取工具。"""

    name = "report"

    def __init__(
        self,
        profile_repository: UserProfileRepository,
        loneliness_repository: LonelinessRepository,
        report_repository: ReportRepository,
        dynamic_profile_repository: DynamicProfileRepository,
    ) -> None:
        """初始化报告工具 Provider。"""

        self._profile_repository = profile_repository
        self._loneliness_repository = loneliness_repository
        self._report_repository = report_repository
        self._dynamic_profile_repository = dynamic_profile_repository

    def can_load(self, context: ToolSelectionContext) -> bool:
        """只在已有评估结果时允许加载报告工具。"""

        return context.has_latest_assessment

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """在报告、总结和结果解释意图下激活。"""

        keywords = ["报告", "总结", "结果解释", "解读", "结果"]
        return any(keyword in context.user_input for keyword in keywords)

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回报告工具激活原因。"""

        return "检测到报告或结果解释意图，激活报告工具。"

    def get_tools(self) -> list[BaseTool]:
        """返回报告相关工具。"""

        profile_repository = self._profile_repository
        loneliness_repository = self._loneliness_repository
        report_repository = self._report_repository
        dynamic_profile_repository = self._dynamic_profile_repository

        @tool("generate_loneliness_report")
        def generate_loneliness_report_tool(runtime: ToolRuntime) -> dict:
            """根据最近一次量表结果生成评估报告。"""

            user_id, _ = get_runtime_identifiers(runtime)
            profile = profile_repository.get_profile(user_id)
            latest_result = loneliness_repository.get_latest_result(user_id)
            if latest_result is None:
                raise ValueError("当前用户还没有可生成报告的量表结果。")
            report = generate_loneliness_report(
                profile,
                latest_result,
                report_repository,
            )
            dynamic_profile_repository.merge_profile(
                user_id,
                latest_report_id=report.report_id,
            )
            return ensure_serializable(report)

        @tool("get_latest_loneliness_report")
        def get_latest_loneliness_report(runtime: ToolRuntime) -> dict:
            """读取最近一次生成的量表报告。"""

            user_id, _ = get_runtime_identifiers(runtime)
            report = report_repository.get_latest_report(user_id)
            return ensure_serializable(report)

        return [generate_loneliness_report_tool, get_latest_loneliness_report]
