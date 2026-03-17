"""孤独量表评估工作流。"""

from __future__ import annotations

import re

from ..domain import (
    DynamicUserProfile,
    LonelinessAnswer,
    LonelinessAnswerChoice,
    LonelinessAssessmentDraft,
    LonelinessAssessmentResult,
    calculate_assessment_result,
    get_next_unanswered_question,
    list_questions,
)
from ..repositories import DynamicProfileRepository, LonelinessRepository
from ..repositories.base import utc_now_iso


def parse_answer_choices(answer_text: str) -> list[LonelinessAnswerChoice]:
    """从自然语言中抽取量表答案序列。"""

    pattern = re.compile(r"说不清\s*/\s*或多或少|或多或少|说不清|[123]|是|否")
    matches = pattern.findall(answer_text)
    choices: list[LonelinessAnswerChoice] = []
    for match in matches:
        try:
            choices.append(LonelinessAnswerChoice.from_text(match))
        except ValueError:
            continue
    return choices


def build_assessment_state_payload(
    draft: LonelinessAssessmentDraft | None,
    result: LonelinessAssessmentResult | None = None,
) -> dict[str, object]:
    """构建适合写回动态档案的评估状态快照。"""

    next_question = get_next_unanswered_question(draft.answers) if draft else None
    answered_question_ids = [answer.question_id for answer in draft.answers] if draft else []
    payload: dict[str, object] = {
        "status": "completed" if result else ("in_progress" if draft else "idle"),
        "draft_id": draft.draft_id if draft else None,
        "answered_question_ids": answered_question_ids,
        "next_question_id": next_question.question_id if next_question else None,
        "latest_assessment_id": result.assessment_id if result else None,
    }
    return payload


def start_assessment(
    user_id: str,
    thread_id: str,
    loneliness_repository: LonelinessRepository,
    dynamic_profile_repository: DynamicProfileRepository,
) -> dict[str, object]:
    """启动或恢复一份进行中的孤独量表。"""

    existing_draft = loneliness_repository.get_draft(user_id, thread_id)
    if existing_draft is None:
        now = utc_now_iso()
        existing_draft = LonelinessAssessmentDraft(
            user_id=user_id,
            thread_id=thread_id,
            created_at=now,
            updated_at=now,
        )
        loneliness_repository.save_draft(existing_draft)

    next_question = get_next_unanswered_question(existing_draft.answers)
    dynamic_profile_repository.merge_profile(
        user_id,
        current_state_patch={
            "assessment": build_assessment_state_payload(existing_draft),
        },
    )
    return {
        "status": "in_progress",
        "draft_id": existing_draft.draft_id,
        "answered_count": len(existing_draft.answers),
        "total_questions": len(list_questions()),
        "next_question": (
            {
                "question_id": next_question.question_id,
                "text": next_question.text,
                "choices": ["是", "说不清 / 或多或少", "否"],
            }
            if next_question
            else None
        ),
        "message": (
            f"量表已开始，当前请回答第 {next_question.question_id} 题。"
            if next_question
            else "量表草稿已存在，但没有可继续的题目。"
        ),
    }


def submit_assessment_answers(
    user_id: str,
    thread_id: str,
    answer_text: str,
    loneliness_repository: LonelinessRepository,
    dynamic_profile_repository: DynamicProfileRepository,
) -> dict[str, object]:
    """向进行中的量表草稿写入自然语言答案。"""

    draft = loneliness_repository.get_draft(user_id, thread_id)
    if draft is None:
        start_payload = start_assessment(
            user_id,
            thread_id,
            loneliness_repository,
            dynamic_profile_repository,
        )
        return {
            "status": "needs_answer",
            "message": "尚未找到进行中的量表，已为你创建新的量表草稿。",
            "start": start_payload,
        }

    choices = parse_answer_choices(answer_text)
    if not choices:
        next_question = get_next_unanswered_question(draft.answers)
        return {
            "status": "invalid_answer",
            "message": "未能从输入中识别到标准答案，请使用“是 / 说不清 / 或多或少 / 否”中的一种表达。",
            "next_question": (
                {
                    "question_id": next_question.question_id,
                    "text": next_question.text,
                }
                if next_question
                else None
            ),
        }

    answer_map = draft.get_answer_map()
    unanswered_questions = [
        question
        for question in list_questions()
        if question.question_id not in answer_map
    ]
    for question, choice in zip(unanswered_questions, choices, strict=False):
        answer_map[question.question_id] = choice

    updated_draft = draft.model_copy(
        update={
            "answers": [
                LonelinessAnswer(question_id=question_id, choice=choice)
                for question_id, choice in sorted(answer_map.items())
            ],
            "updated_at": utc_now_iso(),
        }
    )

    next_question = get_next_unanswered_question(updated_draft.answers)
    if next_question is None:
        result = calculate_assessment_result(
            user_id=user_id,
            thread_id=thread_id,
            answers=updated_draft.answers,
            created_at=utc_now_iso(),
        )
        loneliness_repository.save_result(result)
        loneliness_repository.clear_draft(user_id, thread_id)
        dynamic_profile_repository.merge_profile(
            user_id,
            current_state_patch={
                "assessment": build_assessment_state_payload(None, result),
            },
            latest_assessment_id=result.assessment_id,
        )
        return {
            "status": "completed",
            "assessment_result": result.model_dump(mode="json"),
            "message": "量表已完成，可以继续查看解释、生成报告或获取推荐。",
        }

    loneliness_repository.save_draft(updated_draft)
    dynamic_profile_repository.merge_profile(
        user_id,
        current_state_patch={
            "assessment": build_assessment_state_payload(updated_draft),
        },
    )
    return {
        "status": "in_progress",
        "draft_id": updated_draft.draft_id,
        "answered_count": len(updated_draft.answers),
        "total_questions": len(list_questions()),
        "next_question": {
            "question_id": next_question.question_id,
            "text": next_question.text,
            "choices": ["是", "说不清 / 或多或少", "否"],
        },
        "message": f"已记录答案，请继续回答第 {next_question.question_id} 题。",
    }


def get_assessment_status(
    user_id: str,
    thread_id: str,
    loneliness_repository: LonelinessRepository,
) -> dict[str, object]:
    """返回指定线程的量表状态。"""

    draft = loneliness_repository.get_draft(user_id, thread_id)
    latest_result = loneliness_repository.get_latest_result(user_id)
    next_question = get_next_unanswered_question(draft.answers) if draft else None
    return {
        "draft": draft.model_dump(mode="json") if draft else None,
        "next_question": (
            {
                "question_id": next_question.question_id,
                "text": next_question.text,
            }
            if next_question
            else None
        ),
        "latest_result": latest_result.model_dump(mode="json") if latest_result else None,
    }


def get_assessment_summary_text(
    result: LonelinessAssessmentResult | None,
) -> str:
    """返回适合自然回复使用的量表结果摘要。"""

    if result is None:
        return "暂时还没有完成的量表结果。"
    return (
        f"总分 {result.total_score}/11，情感孤独 {result.emotional_loneliness_score}/6，"
        f"社会孤独 {result.social_loneliness_score}/5，等级为{result.level}。{result.interpretation}"
    )
