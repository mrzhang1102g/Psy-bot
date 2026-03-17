"""Studio Chat 线程会话与上下文缓存工作流。"""

from __future__ import annotations

from typing import Any

from ..domain import (
    AssessmentAnswerChoice,
    ChatSessionState,
    LonelinessAnswer,
    LonelinessAnswerChoice,
    ThreadContextCache,
    UserProfileDocument,
    calculate_assessment_result,
    get_question,
)
from ..repositories import (
    ChatSessionRepository,
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
    UserProfileRepository,
)
from ..repositories.base import utc_now_iso
from ..utils.logger import get_logger
from .report_workflow import generate_loneliness_report

logger = get_logger("studio_chat_workflow")


def _build_completion_ratio(session: ChatSessionState) -> float:
    """计算当前评测完成度。"""

    total = len(session.assessment_items)
    if total == 0:
        return 0.0
    return round(session.answered_count() / total, 4)


def _build_assessment_answers(
    session: ChatSessionState,
    *,
    force_missing_to_more_or_less: bool,
) -> tuple[list[LonelinessAnswer], list[int]]:
    """将 demo 量表状态转换为正式评分所需的标准答案。"""

    answers: list[LonelinessAnswer] = []
    forced_question_ids: list[int] = []
    for item in session.assessment_items:
        choice = AssessmentAnswerChoice(item.answer_choice)
        if choice == AssessmentAnswerChoice.UNANSWERED:
            if not force_missing_to_more_or_less:
                raise ValueError("当前量表仍有未完成题目。")
            choice = AssessmentAnswerChoice.MORE_OR_LESS
            forced_question_ids.append(item.question_id)

        answers.append(
            LonelinessAnswer(
                question_id=item.question_id,
                choice=LonelinessAnswerChoice(choice.value),
            )
        )
    return answers, forced_question_ids


def _finalize_assessment_item_with_more_or_less(
    item,
    *,
    evidence: str,
    resolution_source: str,
    updated_at: str,
):
    """将未回答题收尾为 more_or_less，避免继续留空。"""

    return item.model_copy(
        update={
            "answer_choice": AssessmentAnswerChoice.MORE_OR_LESS.value,
            "value": 1,
            "evidence": evidence,
            "updated_at": updated_at,
            "status": "closed",
            "resolution_source": resolution_source,
        }
    )


def resolve_or_create_session(
    *,
    thread_id: str,
    explicit_user_id: str | None,
    session_repository: ChatSessionRepository,
    profile_repository: UserProfileRepository,
) -> tuple[ChatSessionState, bool]:
    """读取或创建线程会话，并返回是否为新线程。"""

    existing = session_repository.get_session(thread_id)
    if existing is not None:
        return existing, False

    session = session_repository.get_or_create_session(
        thread_id=thread_id,
        explicit_user_id=explicit_user_id,
        available_user_ids=profile_repository.list_user_ids(),
    )
    logger.info(
        "thread session created: thread_id={} user_id={}",
        thread_id,
        session.user_id,
    )
    return session, True


def build_thread_context_cache(
    *,
    user_id: str,
    profile_repository: UserProfileRepository,
    dynamic_profile_repository: DynamicProfileRepository,
    memory_repository: MemoryRepository,
    loneliness_repository: LonelinessRepository,
    report_repository: ReportRepository,
    recommendation_repository: RecommendationRepository,
    previous_cache: ThreadContextCache | None = None,
) -> ThreadContextCache:
    """从仓储构建线程级上下文缓存。"""

    built_at = utc_now_iso()
    cache = ThreadContextCache(
        static_profile=profile_repository.get_profile(user_id).model_dump(mode="json"),
        dynamic_profile=dynamic_profile_repository.get_profile(user_id).model_dump(mode="json"),
        memory_snapshot=memory_repository.get_snapshot(user_id).model_dump(mode="json"),
        latest_assessment=(
            loneliness_repository.get_latest_result(user_id).model_dump(mode="json")
            if loneliness_repository.get_latest_result(user_id) is not None
            else None
        ),
        latest_report=(
            report_repository.get_latest_report(user_id).model_dump(mode="json")
            if report_repository.get_latest_report(user_id) is not None
            else None
        ),
        latest_recommendation=(
            recommendation_repository.get_latest_bundle(user_id).model_dump(mode="json")
            if recommendation_repository.get_latest_bundle(user_id) is not None
            else None
        ),
        next_assessment_question=(
            previous_cache.next_assessment_question
            if previous_cache is not None
            else None
        ),
        last_assessment_coordination=(
            previous_cache.last_assessment_coordination
            if previous_cache is not None
            else None
        ),
        last_assessment_plan=(
            previous_cache.last_assessment_plan
            if previous_cache is not None
            else None
        ),
        last_analysis_result=(
            previous_cache.last_analysis_result
            if previous_cache is not None
            else None
        ),
        last_async_trace=(
            list(previous_cache.last_async_trace)
            if previous_cache is not None
            else []
        ),
        dirty_flags={},
        last_loaded_at=built_at,
        last_synced_at=built_at,
    )
    return cache


def hydrate_session_cache(
    *,
    session: ChatSessionState,
    profile_repository: UserProfileRepository,
    dynamic_profile_repository: DynamicProfileRepository,
    memory_repository: MemoryRepository,
    loneliness_repository: LonelinessRepository,
    report_repository: ReportRepository,
    recommendation_repository: RecommendationRepository,
    force_reload: bool = False,
) -> ChatSessionState:
    """确保会话中存在可用的线程级上下文缓存。"""

    if (
        not force_reload
        and session.cache is not None
        and session.cache.static_profile
        and session.cache.dynamic_profile
        and session.cache.memory_snapshot
    ):
        return session

    cache = build_thread_context_cache(
        user_id=session.user_id,
        profile_repository=profile_repository,
        dynamic_profile_repository=dynamic_profile_repository,
        memory_repository=memory_repository,
        loneliness_repository=loneliness_repository,
        report_repository=report_repository,
        recommendation_repository=recommendation_repository,
        previous_cache=session.cache,
    )
    return session.model_copy(
        update={
            "cache": cache,
            "next_assessment_question": cache.next_assessment_question,
            "last_assessment_coordination": cache.last_assessment_coordination,
            "last_assessment_plan": cache.last_assessment_plan,
            "last_analysis_result": cache.last_analysis_result,
            "last_async_trace": cache.last_async_trace,
            "updated_at": utc_now_iso(),
        }
    )


def sync_session_cache(
    *,
    session: ChatSessionState,
    cache: ThreadContextCache,
) -> ChatSessionState:
    """将更新后的缓存同步回会话状态。"""

    return session.model_copy(
        update={
            "cache": cache,
            "next_assessment_question": cache.next_assessment_question,
            "last_assessment_coordination": cache.last_assessment_coordination,
            "last_assessment_plan": cache.last_assessment_plan,
            "last_analysis_result": cache.last_analysis_result,
            "last_async_trace": cache.last_async_trace,
            "updated_at": utc_now_iso(),
        }
    )


def complete_assessment_if_needed(
    *,
    session: ChatSessionState,
    profile: UserProfileDocument,
    loneliness_repository: LonelinessRepository,
    report_repository: ReportRepository,
    max_turns: int,
) -> tuple[ChatSessionState, dict[str, Any] | None]:
    """在量表完成或达到轮数上限时生成正式结果与报告。"""

    if session.latest_assessment_id is not None:
        return session, None

    organic_answered_count = session.answered_count()
    forced_completion = (
        not session.is_completed()
        and session.turn_count >= max_turns
    )
    if not session.is_completed() and not forced_completion:
        return session, None

    answers, forced_endgame_more_or_less_question_ids = _build_assessment_answers(
        session,
        force_missing_to_more_or_less=forced_completion,
    )
    now = utc_now_iso()
    attempt_limit_more_or_less_question_ids = [
        item.question_id
        for item in session.assessment_items
        if item.answer_choice == AssessmentAnswerChoice.MORE_OR_LESS.value
        and item.resolution_source == "attempt_limit_more_or_less"
    ]
    finalized_items = [
        item
        if item.is_answered()
        else _finalize_assessment_item_with_more_or_less(
            item,
            evidence="max_turn_more_or_less",
            resolution_source="forced_endgame_more_or_less",
            updated_at=now,
        )
        for item in session.assessment_items
    ]

    result = calculate_assessment_result(
        user_id=session.user_id,
        thread_id=session.thread_id,
        answers=answers,
        created_at=now,
    )
    loneliness_repository.save_result(result)
    report = generate_loneliness_report(profile, result, report_repository)
    updated_session = session.model_copy(
        update={
            "assessment_items": finalized_items,
            "latest_assessment_id": result.assessment_id,
            "latest_report_id": report.report_id,
            "completion_ratio": 1.0,
            "last_selected_question_id": None,
            "next_assessment_question": None,
            "updated_at": now,
        }
    )
    logger.info(
        "assessment completed: thread_id={} user_id={} assessment_id={} forced_completion={} attempt_limit_more_or_less={} forced_endgame_more_or_less={}",
        session.thread_id,
        session.user_id,
        result.assessment_id,
        forced_completion,
        attempt_limit_more_or_less_question_ids,
        forced_endgame_more_or_less_question_ids,
    )
    return updated_session, {
        "assessment_result": result.model_dump(mode="json"),
        "report": report.model_dump(mode="json"),
        "forced_completion": forced_completion,
        "filled_question_ids": forced_endgame_more_or_less_question_ids,
        "attempt_limit_more_or_less_question_ids": attempt_limit_more_or_less_question_ids,
        "forced_endgame_more_or_less_question_ids": forced_endgame_more_or_less_question_ids,
        "organic_answered_count": organic_answered_count,
        "finalized_answered_count": len(finalized_items),
        "max_turns": max_turns,
    }
