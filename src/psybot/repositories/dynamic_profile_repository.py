"""动态用户档案仓储实现。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import get_settings
from ..domain import DynamicProfileDocument, DynamicUserProfile
from .base import read_json, utc_now_iso, write_json


def _merge_unique(existing: list[str], additions: list[str]) -> list[str]:
    """合并列表并保持原顺序去重。"""

    merged = list(existing)
    for item in additions:
        cleaned = item.strip()
        if cleaned and cleaned not in merged:
            merged.append(cleaned)
    return merged


class DynamicProfileRepository:
    """基于本地 JSON 文件的动态档案仓储。"""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        """初始化动态档案仓储。"""

        settings = get_settings()
        self._base_dir = (
            Path(base_dir)
            if base_dir is not None
            else settings.paths.dynamic_profiles_dir
        )
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def _build_path(self, user_id: str) -> Path:
        """返回指定用户的动态档案路径。"""

        return self._base_dir / f"{user_id}.json"

    def _build_default_profile(self, user_id: str) -> DynamicUserProfile:
        """在动态档案不存在时构建默认对象。"""

        return DynamicUserProfile(user_id=user_id, updated_at=utc_now_iso())

    def get_profile(self, user_id: str) -> DynamicUserProfile:
        """读取动态档案，不存在时返回默认档案。"""

        payload = read_json(self._build_path(user_id))
        if payload is None:
            return self._build_default_profile(user_id)
        return DynamicProfileDocument.model_validate(payload).dynamic_profile

    def save_profile(self, profile: DynamicUserProfile) -> DynamicUserProfile:
        """保存动态档案。"""

        document = DynamicProfileDocument(dynamic_profile=profile)
        write_json(self._build_path(profile.user_id), document.model_dump(mode="json"))
        return profile

    def merge_profile(
        self,
        user_id: str,
        *,
        summary: str | None = None,
        preferences: list[str] | None = None,
        recent_topics: list[str] | None = None,
        current_state_patch: dict[str, Any] | None = None,
        support_needs: list[str] | None = None,
        latest_assessment_id: str | None = None,
        latest_report_id: str | None = None,
        extra_patch: dict[str, Any] | None = None,
    ) -> DynamicUserProfile:
        """按字段合并并保存动态档案。"""

        current_profile = self.get_profile(user_id)
        merged_current_state = dict(current_profile.current_state)
        if current_state_patch:
            merged_current_state.update(current_state_patch)

        merged_extra = dict(current_profile.extra)
        if extra_patch:
            merged_extra.update(extra_patch)

        updated_profile = current_profile.merge_updates(
            summary=summary if summary is not None else current_profile.summary,
            preferences=_merge_unique(
                current_profile.preferences,
                preferences or [],
            ),
            recent_topics=_merge_unique(
                current_profile.recent_topics,
                recent_topics or [],
            )[-10:],
            current_state=merged_current_state,
            support_needs=_merge_unique(
                current_profile.support_needs,
                support_needs or [],
            )[-10:],
            latest_assessment_id=(
                latest_assessment_id
                if latest_assessment_id is not None
                else current_profile.latest_assessment_id
            ),
            latest_report_id=(
                latest_report_id
                if latest_report_id is not None
                else current_profile.latest_report_id
            ),
            updated_at=utc_now_iso(),
            extra=merged_extra,
        )
        return self.save_profile(updated_profile)
