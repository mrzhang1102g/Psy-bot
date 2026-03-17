"""支持性推荐领域模型。"""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field


def _new_recommendation_id() -> str:
    """生成新的推荐记录 ID。"""

    return f"recommendation-{uuid.uuid4().hex[:12]}"


class SupportRecommendation(BaseModel):
    """定义单条支持性推荐内容。"""

    title: str
    reason: str
    action_hint: str
    source: str = "local"
    metadata: dict[str, str] = Field(default_factory=dict)


class RecommendationBundle(BaseModel):
    """定义一次推荐生成的整体结果。"""

    recommendation_id: str = Field(default_factory=_new_recommendation_id)
    user_id: str
    thread_id: str
    assessment_id: str | None = None
    query_keywords: list[str] = Field(default_factory=list)
    recommendations: list[SupportRecommendation] = Field(default_factory=list)
    created_at: str
