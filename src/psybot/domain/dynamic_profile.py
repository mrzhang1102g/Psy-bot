"""动态用户档案领域模型。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DynamicUserProfile(BaseModel):
    """定义运行期会持续更新的用户动态档案。"""

    user_id: str
    summary: str = ""
    preferences: list[str] = Field(default_factory=list)
    recent_topics: list[str] = Field(default_factory=list)
    current_state: dict[str, Any] = Field(default_factory=dict)
    support_needs: list[str] = Field(default_factory=list)
    latest_assessment_id: str | None = None
    latest_report_id: str | None = None
    updated_at: str
    extra: dict[str, Any] = Field(default_factory=dict)

    def merge_updates(
        self,
        *,
        summary: str | None = None,
        preferences: list[str] | None = None,
        recent_topics: list[str] | None = None,
        current_state: dict[str, Any] | None = None,
        support_needs: list[str] | None = None,
        latest_assessment_id: str | None = None,
        latest_report_id: str | None = None,
        updated_at: str,
        extra: dict[str, Any] | None = None,
    ) -> "DynamicUserProfile":
        """返回一个合并更新后的新档案对象。"""

        return self.model_copy(
            update={
                "summary": summary if summary is not None else self.summary,
                "preferences": preferences if preferences is not None else self.preferences,
                "recent_topics": recent_topics if recent_topics is not None else self.recent_topics,
                "current_state": current_state if current_state is not None else self.current_state,
                "support_needs": support_needs if support_needs is not None else self.support_needs,
                "latest_assessment_id": (
                    latest_assessment_id
                    if latest_assessment_id is not None
                    else self.latest_assessment_id
                ),
                "latest_report_id": (
                    latest_report_id
                    if latest_report_id is not None
                    else self.latest_report_id
                ),
                "updated_at": updated_at,
                "extra": extra if extra is not None else self.extra,
            }
        )


class DynamicProfileDocument(BaseModel):
    """定义动态档案文件的持久化结构。"""

    dynamic_profile: DynamicUserProfile
