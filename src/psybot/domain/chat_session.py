"""Studio Chat 线程会话、三值评测状态与异步后处理状态模型。"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator

from .loneliness_scale import get_question


class ChatIntent(str, Enum):
    """定义当前回合的聊天 / 检索意图分类。"""

    DIRECT = "direct"
    ACTIVE_SEARCH = "active_search"
    PASSIVE_SEARCH = "passive_search"


class AssessmentAnswerChoice(str, Enum):
    """定义 demo 评测内部使用的显式三值作答状态。"""

    UNANSWERED = "unanswered"
    YES = "yes"
    MORE_OR_LESS = "more_or_less"
    NO = "no"


def _normalize_assessment_answer_choice(value: str | None) -> AssessmentAnswerChoice:
    """将任意字符串收敛成合法的评测作答状态。"""

    try:
        return AssessmentAnswerChoice(str(value or AssessmentAnswerChoice.UNANSWERED.value))
    except ValueError:
        return AssessmentAnswerChoice.UNANSWERED


def _answer_choice_to_binary_value(
    *,
    question_id: int,
    answer_choice: AssessmentAnswerChoice,
) -> int | None:
    """将三值作答映射为兼容旧链路的二值投影。"""

    if answer_choice == AssessmentAnswerChoice.UNANSWERED:
        return None
    if answer_choice == AssessmentAnswerChoice.MORE_OR_LESS:
        return 1

    question = get_question(question_id)
    if question.direction.value == "negative":
        return 1 if answer_choice == AssessmentAnswerChoice.YES else 0
    return 0 if answer_choice == AssessmentAnswerChoice.YES else 1


def _binary_value_to_answer_choice(
    *,
    question_id: int,
    value: int | None,
) -> AssessmentAnswerChoice:
    """将旧二值状态回填成显式三值作答。"""

    if value not in {0, 1}:
        return AssessmentAnswerChoice.UNANSWERED

    question = get_question(question_id)
    if question.direction.value == "negative":
        return AssessmentAnswerChoice.YES if value == 1 else AssessmentAnswerChoice.NO
    return AssessmentAnswerChoice.NO if value == 1 else AssessmentAnswerChoice.YES


class AssessmentQuestionState(BaseModel):
    """定义单道量表题在 demo 流程中的状态。"""

    question_id: int
    value: int | None = None
    answer_choice: str = AssessmentAnswerChoice.UNANSWERED.value
    evidence: str = ""
    updated_at: str | None = None
    attempt_count: int = 0
    last_probe_turn: int | None = None
    last_probe_summary: str = ""
    status: str = "open"
    resolution_source: str = ""

    @model_validator(mode="after")
    def _sync_answer_state(self) -> "AssessmentQuestionState":
        """在模型加载后同步三值作答和兼容二值投影。"""

        choice = _normalize_assessment_answer_choice(self.answer_choice)
        if choice == AssessmentAnswerChoice.UNANSWERED and self.value in {0, 1}:
            choice = _binary_value_to_answer_choice(
                question_id=self.question_id,
                value=self.value,
            )
        self.answer_choice = choice.value
        self.value = _answer_choice_to_binary_value(
            question_id=self.question_id,
            answer_choice=choice,
        )
        return self

    def is_answered(self) -> bool:
        """返回当前题是否已经有明确作答状态。"""

        return self.answer_choice != AssessmentAnswerChoice.UNANSWERED.value


class RetrievalSummary(BaseModel):
    """定义单轮检索摘要。"""

    intent: str = ChatIntent.DIRECT.value
    rewritten_query: str = ""
    source: str = "none"
    category: str = ""
    note_count: int = 0
    note_titles: list[str] = Field(default_factory=list)
    degraded_reason: str = ""
    used_details: bool = False
    used_comments: bool = False


class IntentPipelineResult(BaseModel):
    """定义意图检测链的统一输出结果。"""

    intent: str = ChatIntent.DIRECT.value
    rewritten_query: str = ""
    should_retrieve: bool = False
    retrieval_mode: str = "none"
    retrieval_source_preference: str = "none"
    retrieval_summary: str = ""
    need_detail: bool = False
    need_comments: bool = False
    detail_used: bool = False
    comment_used: bool = False
    failure_reason: str = ""


class AssessmentGuidance(BaseModel):
    """兼容旧字段名的评测指导模型。"""

    question_id: int | None = None
    question_text: str = ""
    guidance_text: str = ""
    push_mode: bool = False
    reason: str = ""


class AssessmentUpdateResult(BaseModel):
    """兼容旧字段名的评测更新结果模型。"""

    question_id: int | None = None
    value: int | None = None
    evidence: str = ""
    progressed: bool = False
    completion_ratio: float = 0.0
    stagnation_turns: int = 0
    failure_reason: str = ""


class NextAssessmentQuestion(BaseModel):
    """定义下一轮适合侧面推进的评测问题。"""

    question_id: int | None = None
    question_text: str = ""
    target_signal: str = ""
    bridge_from_current_topic: str = ""
    probe_style: str = ""
    must_appear_in_reply: bool = False
    avoid_repeating_probe: bool = False
    repeat_guard_note: str = ""
    guidance_text: str = ""
    push_mode: bool = False
    reason: str = ""


class AssessmentAgentResult(BaseModel):
    """定义隐藏评测 Agent 的同步规划结果。"""

    question_id: int | None = None
    assessment_goal: str = ""
    response_goal: str = ""
    should_probe: bool = False
    retrieval_hint: str = "none"
    retrieval_reason: str = ""
    avoid_repeating_probe: bool = False
    next_assessment_question: NextAssessmentQuestion | None = Field(default=None)
    failure_reason: str = ""


class RetrievalAdvice(BaseModel):
    """定义隐藏评测协调结果中的检索建议。"""

    intent: str = ChatIntent.DIRECT.value
    should_retrieve: bool = False
    rewritten_query: str = ""
    source_preference: str = "none"
    reason: str = ""


class RepeatGuard(BaseModel):
    """定义当前回合用于避免重复追问的约束。"""

    avoid_repeating_probe: bool = False
    note: str = ""


class ReplyContract(BaseModel):
    """定义主聊天回复在本轮必须遵守的结构化约束。"""

    response_goal: str = ""
    response_mode: str = "direct"
    should_reference_retrieval: bool = False
    retrieval_use_style: str = "light"
    must_include_empathy: bool = True
    must_include_context_hook: bool = True
    must_include_probe: bool = False
    probe_target_signal: str = ""
    probe_bridge: str = ""
    probe_strength: str = "light"
    question_budget: int = 1
    min_substance_level: str = "medium"
    must_weave_assessment_theme: bool = False
    assessment_goal: str = ""
    ask_strength: str = "light"
    max_questions: int = 1
    avoid_repeating_probe: bool = False
    style_focus: str = ""
    banned_terms: list[str] = Field(
        default_factory=lambda: [
            "看资料",
            "检索",
            "评测",
            "测评",
            "测试",
            "小测评",
            "问卷",
            "量表",
            "工具",
            "模型",
            "agent",
            "AI",
            "AI程序",
            "我是个AI",
            "档案",
            "系统",
            "线程",
            "工作流",
        ]
    )


class DynamicProfilePatch(BaseModel):
    """定义一轮对话后建议写入动态档案的稳定信息补丁。"""

    should_update: bool = False
    summary: str = ""
    preferences: list[str] = Field(default_factory=list)
    recent_topics: list[str] = Field(default_factory=list)
    current_state_patch: dict[str, Any] = Field(default_factory=dict)
    support_needs: list[str] = Field(default_factory=list)
    memory_summary: str = ""
    memory_facts: list[str] = Field(default_factory=list)
    reason: str = ""


class CoachReviewResult(BaseModel):
    """定义主回复生成后的教练审阅与轻改写结果。"""

    triggered: bool = False
    passed: bool = True
    should_rewrite: bool = False
    issue_summary: str = ""
    missing_requirements: list[str] = Field(default_factory=list)
    rewritten_reply: str = ""
    failure_reason: str = ""


class AssessmentPostUpdateResult(BaseModel):
    """定义回复后异步评测更新的结构化结果。"""

    question_id: int | None = None
    question_targeted: bool = False
    value: int | None = None
    answer_choice: str = AssessmentAnswerChoice.UNANSWERED.value
    evidence: str = ""
    progressed: bool = False
    completion_ratio: float = 0.0
    stagnation_turns: int = 0
    close_current_question: bool = False
    close_as_zero: bool = False
    resolution_source: str = ""
    next_assessment_question: NextAssessmentQuestion = Field(
        default_factory=NextAssessmentQuestion
    )
    forced_completion: bool = False
    completion_result: dict[str, Any] | None = None
    failure_reason: str = ""


class AssessmentCoordinatorResult(BaseModel):
    """定义统一的隐藏评测协调结果。"""

    current_question_id: int | None = None
    current_question_semantic_focus: str = ""
    turn_phase: str = "natural_probe"
    should_probe_this_turn: bool = False
    should_run_coach_revision: bool = False
    stagnation_window: int = 0
    coach_trigger_reason: str = ""
    current_turn_evaluation: AssessmentPostUpdateResult = Field(
        default_factory=AssessmentPostUpdateResult
    )
    next_question_id: int | None = None
    next_question_signal: str = ""
    next_assessment_question: NextAssessmentQuestion = Field(
        default_factory=NextAssessmentQuestion
    )
    reply_contract: ReplyContract = Field(default_factory=ReplyContract)
    retrieval_advice: RetrievalAdvice = Field(default_factory=RetrievalAdvice)
    repeat_guard: RepeatGuard = Field(default_factory=RepeatGuard)
    dynamic_profile_patch: DynamicProfilePatch = Field(default_factory=DynamicProfilePatch)
    failure_reason: str = ""


class TurnAnalysisResult(BaseModel):
    """定义当前轮同步轻分析的结构化结果。"""

    intent: str = ChatIntent.DIRECT.value
    should_retrieve: bool = False
    rewritten_query: str = ""
    retrieval_source_preference: str = "search"
    retrieval_reason: str = ""
    reply_contract: ReplyContract = Field(default_factory=ReplyContract)
    dynamic_profile_patch: DynamicProfilePatch = Field(default_factory=DynamicProfilePatch)
    assessment_goal: str = ""
    confidence: float = 0.0
    used_model_judgement: bool = False
    failure_reason: str = ""


class ReplyInputBundle(BaseModel):
    """定义汇总后交给回复 Agent 的统一输入包。"""

    user_input: str = ""
    turn_phase: str = "opening"
    turn_count: int = 0
    completion_ratio: float = 0.0
    assessment_coordination: dict[str, Any] = Field(default_factory=dict)
    intent_pipeline: dict[str, Any] = Field(default_factory=dict)
    retrieval: dict[str, Any] = Field(default_factory=dict)
    retrieval_notes: list[dict[str, Any]] = Field(default_factory=list)
    next_assessment_question: dict[str, Any] = Field(default_factory=dict)
    reply_contract: dict[str, Any] = Field(default_factory=dict)


class AsyncJobRecord(BaseModel):
    """定义后台异步后处理任务的运行状态。"""

    job_id: str
    job_type: str
    status: str = "queued"
    created_at: str
    updated_at: str
    summary: str = ""
    error: str = ""


class ThreadContextCache(BaseModel):
    """定义线程级上下文缓存快照。"""

    static_profile: dict[str, Any] = Field(default_factory=dict)
    dynamic_profile: dict[str, Any] = Field(default_factory=dict)
    memory_snapshot: dict[str, Any] = Field(default_factory=dict)
    latest_assessment: dict[str, Any] | None = None
    latest_report: dict[str, Any] | None = None
    latest_recommendation: dict[str, Any] | None = None
    next_assessment_question: NextAssessmentQuestion | None = None
    last_assessment_coordination: AssessmentCoordinatorResult | None = None
    last_assessment_plan: AssessmentAgentResult | None = None
    last_analysis_result: TurnAnalysisResult | None = None
    last_async_trace: list[dict[str, Any]] = Field(default_factory=list)
    dirty_flags: dict[str, bool] = Field(default_factory=dict)
    last_loaded_at: str | None = None
    last_synced_at: str | None = None


class ChatSessionState(BaseModel):
    """定义线程级会话状态。"""

    thread_id: str
    user_id: str
    created_at: str
    updated_at: str
    turn_count: int = 0
    first_turn_retrieval_completed: bool = False
    current_intent: str = ChatIntent.DIRECT.value
    direct_turn_streak: int = 0
    last_query: str = ""
    last_retrieval_turn: int | None = None
    latest_retrieval: RetrievalSummary = Field(default_factory=RetrievalSummary)
    stagnation_turns: int = 0
    last_selected_question_id: int | None = None
    latest_assessment_id: str | None = None
    latest_report_id: str | None = None
    completion_ratio: float = 0.0
    assessment_items: list[AssessmentQuestionState] = Field(default_factory=list)
    next_assessment_question: NextAssessmentQuestion | None = None
    last_assessment_coordination: AssessmentCoordinatorResult | None = None
    last_assessment_plan: AssessmentAgentResult | None = None
    last_analysis_result: TurnAnalysisResult | None = None
    pending_async_jobs: list[AsyncJobRecord] = Field(default_factory=list)
    cache: ThreadContextCache | None = None
    last_async_trace: list[dict[str, Any]] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def build_default(
        cls,
        *,
        thread_id: str,
        user_id: str,
        created_at: str,
        total_questions: int = 11,
    ) -> "ChatSessionState":
        """构建一个新的默认线程会话状态。"""

        return cls(
            thread_id=thread_id,
            user_id=user_id,
            created_at=created_at,
            updated_at=created_at,
            assessment_items=[
                AssessmentQuestionState(question_id=index)
                for index in range(1, total_questions + 1)
            ],
        )

    def get_question_state(self, question_id: int) -> AssessmentQuestionState | None:
        """按题号返回当前题目状态。"""

        for item in self.assessment_items:
            if item.question_id == question_id:
                return item
        return None

    def answered_count(self) -> int:
        """返回当前已完成判定的题目数量。"""

        return sum(1 for item in self.assessment_items if item.is_answered())

    def is_completed(self) -> bool:
        """返回当前 demo 评测是否已经完成。"""

        return self.answered_count() == len(self.assessment_items)

    def unanswered_question_ids(self) -> list[int]:
        """返回当前尚未完成判定的题号列表。"""

        return [
            item.question_id
            for item in self.assessment_items
            if not item.is_answered()
        ]

    def covered_question_ids(self) -> list[int]:
        """返回当前已经至少被融入并尝试评测过一次的题号列表。"""

        return [
            item.question_id
            for item in self.assessment_items
            if item.is_answered() or item.attempt_count > 0
        ]

    def uncovered_question_ids(self) -> list[int]:
        """返回当前尚未被触达过的题号列表。"""

        covered = set(self.covered_question_ids())
        return [
            item.question_id
            for item in self.assessment_items
            if item.question_id not in covered
        ]
