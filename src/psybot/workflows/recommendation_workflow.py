"""支持性推荐生成工作流。"""

from __future__ import annotations

from ..domain import (
    DynamicUserProfile,
    LonelinessAssessmentResult,
    RecommendationBundle,
    SupportRecommendation,
    UserProfileDocument,
)
from ..repositories import RecommendationRepository
from ..repositories.base import utc_now_iso


def _build_query_keywords(
    profile: UserProfileDocument,
    dynamic_profile: DynamicUserProfile | None,
    result: LonelinessAssessmentResult | None,
    focus: str,
) -> list[str]:
    """根据档案和量表结果生成查询关键词。"""

    keywords: list[str] = []
    if focus.strip():
        keywords.append(focus.strip())
    if result and result.emotional_loneliness_score >= 4:
        keywords.append("低压力陪伴活动")
    if result and result.social_loneliness_score >= 3:
        keywords.append("同城兴趣社交")
    keywords.extend(profile.static_profile.interests[:2])
    if dynamic_profile:
        keywords.extend(dynamic_profile.recent_topics[-2:])

    unique_keywords: list[str] = []
    for keyword in keywords:
        cleaned = keyword.strip()
        if cleaned and cleaned not in unique_keywords:
            unique_keywords.append(cleaned)
    return unique_keywords[:5]


def _build_local_recommendations(
    query_keywords: list[str],
    result: LonelinessAssessmentResult | None,
) -> list[SupportRecommendation]:
    """生成本地启发式推荐内容。"""

    recommendations = [
        SupportRecommendation(
            title="安排一次低门槛联系",
            reason="先恢复一条稳定的人际连接，比一次性扩大社交圈更可执行。",
            action_hint="从一位最不费力联系的人开始，发一条近况消息。",
        ),
        SupportRecommendation(
            title="为孤独时刻准备固定动作",
            reason="固定动作可以降低情绪波动时的决策成本。",
            action_hint="提前准备一个 15 分钟可完成的动作，例如散步、播客或记一段日记。",
        ),
    ]
    if result and result.social_loneliness_score >= 3:
        recommendations.append(
            SupportRecommendation(
                title="尝试兴趣场景中的轻社交",
                reason="社会孤独偏高时，更适合从兴趣连接而不是强关系建立开始。",
                action_hint="优先找同城、节奏慢、可随时退出的小型活动。",
            )
        )
    if query_keywords:
        recommendations.append(
            SupportRecommendation(
                title=f"围绕“{query_keywords[0]}”寻找陪伴内容",
                reason="把推荐主题贴近你当前最关心的方向，更容易实际使用。",
                action_hint=f"先从与“{query_keywords[0]}”相关的内容里挑一个最容易执行的点。",
            )
        )
    return recommendations


def generate_support_recommendations(
    *,
    profile: UserProfileDocument,
    dynamic_profile: DynamicUserProfile | None,
    latest_result: LonelinessAssessmentResult | None,
    recommendation_repository: RecommendationRepository,
    focus: str = "",
    xhs_items: list[dict[str, str]] | None = None,
) -> RecommendationBundle:
    """生成并保存支持性推荐结果。"""

    query_keywords = _build_query_keywords(profile, dynamic_profile, latest_result, focus)
    recommendations = _build_local_recommendations(query_keywords, latest_result)
    for item in xhs_items or []:
        recommendations.append(
            SupportRecommendation(
                title=item.get("title", "小红书推荐内容"),
                reason="这是根据当前关注方向补充的外部内容候选。",
                action_hint=item.get("note_url", "查看内容详情"),
                source="xhs",
                metadata={
                    "author": item.get("nickname", ""),
                    "note_url": item.get("note_url", ""),
                },
            )
        )

    bundle = RecommendationBundle(
        user_id=profile.static_profile.role_id,
        thread_id=latest_result.thread_id if latest_result else "thread-default",
        assessment_id=latest_result.assessment_id if latest_result else None,
        query_keywords=query_keywords,
        recommendations=recommendations,
        created_at=utc_now_iso(),
    )
    return recommendation_repository.save_bundle(bundle)
