"""孤独量表工具与 Provider。"""

from __future__ import annotations

from langchain.tools import ToolRuntime
from langchain_core.tools import BaseTool, tool

from ..domain import LonelinessAnswer, LonelinessAnswerChoice, calculate_assessment_result
from ..repositories import DynamicProfileRepository, LonelinessRepository
from ..repositories.base import utc_now_iso
from ..workflows.assessment_workflow import (
    get_assessment_status,
    get_assessment_summary_text,
    start_assessment,
    submit_assessment_answers,
)
from .common import ensure_serializable, get_runtime_identifiers
from .registry import ToolProvider, ToolSelectionContext


class LonelinessToolProvider(ToolProvider):
    """提供量表开始、续答、评分和解释工具。"""

    name = "loneliness"

    def __init__(
        self,
        loneliness_repository: LonelinessRepository,
        dynamic_profile_repository: DynamicProfileRepository,
    ) -> None:
        """初始化量表工具 Provider。"""

        self._loneliness_repository = loneliness_repository
        self._dynamic_profile_repository = dynamic_profile_repository

    def can_load(self, context: ToolSelectionContext) -> bool:
        """量表工具始终允许加载。"""

        return True

    def should_activate(self, context: ToolSelectionContext) -> bool:
        """在基础轮次和量表相关轮次激活量表工具。"""

        keywords = ["量表", "评估", "测试", "11题", "打分", "孤独"]
        return context.has_pending_assessment or any(
            keyword in context.user_input for keyword in keywords
        ) or True

    def get_activation_reason(self, context: ToolSelectionContext) -> str:
        """返回量表工具激活原因。"""

        if context.has_pending_assessment:
            return "检测到进行中的量表草稿，优先继续评估流程。"
        return "基础轮次默认提供量表开始、续答与解释能力。"

    def get_tools(self) -> list[BaseTool]:
        """返回量表相关工具。"""

        loneliness_repository = self._loneliness_repository
        dynamic_profile_repository = self._dynamic_profile_repository

        @tool("start_loneliness_assessment")
        def start_loneliness_assessment(runtime: ToolRuntime) -> dict:
            """启动或恢复 11 题孤独量表。"""

            user_id, thread_id = get_runtime_identifiers(runtime)
            payload = start_assessment(
                user_id,
                thread_id,
                loneliness_repository,
                dynamic_profile_repository,
            )
            return ensure_serializable(payload)

        @tool("submit_loneliness_assessment_answers")
        def submit_loneliness_assessment_answers(
            answer_text: str,
            runtime: ToolRuntime,
        ) -> dict:
            """向正在进行的量表提交自然语言答案。"""

            user_id, thread_id = get_runtime_identifiers(runtime)
            payload = submit_assessment_answers(
                user_id,
                thread_id,
                answer_text,
                loneliness_repository,
                dynamic_profile_repository,
            )
            return ensure_serializable(payload)

        @tool("get_loneliness_assessment_status")
        def get_loneliness_assessment_status(runtime: ToolRuntime) -> dict:
            """读取当前线程的量表状态。"""

            user_id, thread_id = get_runtime_identifiers(runtime)
            payload = get_assessment_status(
                user_id,
                thread_id,
                loneliness_repository,
            )
            return ensure_serializable(payload)

        @tool("score_loneliness_assessment")
        def score_loneliness_assessment(
            answers: list[str],
            runtime: ToolRuntime,
        ) -> dict:
            """直接按 11 题答案计算结构化量表结果。"""

            if len(answers) != 11:
                raise ValueError("量表答案必须恰好包含 11 项。")
            user_id, thread_id = get_runtime_identifiers(runtime)
            normalized_answers = [
                LonelinessAnswer(
                    question_id=index + 1,
                    choice=LonelinessAnswerChoice.from_text(answer),
                )
                for index, answer in enumerate(answers)
            ]
            result = calculate_assessment_result(
                user_id=user_id,
                thread_id=thread_id,
                answers=normalized_answers,
                created_at=utc_now_iso(),
            )
            loneliness_repository.save_result(result)
            dynamic_profile_repository.merge_profile(
                user_id,
                latest_assessment_id=result.assessment_id,
                current_state_patch={"assessment": {"status": "completed"}},
            )
            return ensure_serializable(result)

        @tool("explain_loneliness_assessment")
        def explain_loneliness_assessment(runtime: ToolRuntime) -> dict:
            """返回最近一次量表结果的自然语言解释。"""

            user_id, _ = get_runtime_identifiers(runtime)
            result = loneliness_repository.get_latest_result(user_id)
            return {
                "summary": get_assessment_summary_text(result),
                "result": ensure_serializable(result),
            }

        return [
            start_loneliness_assessment,
            submit_loneliness_assessment_answers,
            get_loneliness_assessment_status,
            explain_loneliness_assessment,
        ]
