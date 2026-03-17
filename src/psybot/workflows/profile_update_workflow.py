"""动态档案与长期记忆补丁应用工作流。"""

from __future__ import annotations

from ..domain import DynamicProfilePatch, DynamicUserProfile, MemorySnapshot
from ..repositories import DynamicProfileRepository, MemoryRepository


def apply_dynamic_profile_patch(
    *,
    user_id: str,
    patch: DynamicProfilePatch,
    dynamic_profile_repository: DynamicProfileRepository,
    latest_assessment_id: str | None = None,
    latest_report_id: str | None = None,
) -> DynamicUserProfile:
    """将结构化补丁合并到动态档案。"""

    return dynamic_profile_repository.merge_profile(
        user_id,
        summary=patch.summary or None,
        preferences=patch.preferences or None,
        recent_topics=patch.recent_topics or None,
        current_state_patch=patch.current_state_patch or None,
        support_needs=patch.support_needs or None,
        latest_assessment_id=latest_assessment_id,
        latest_report_id=latest_report_id,
    )


def apply_memory_patch(
    *,
    user_id: str,
    patch: DynamicProfilePatch,
    memory_repository: MemoryRepository,
) -> MemorySnapshot:
    """将结构化补丁中的稳定信息写入长期记忆。"""

    snapshot = memory_repository.get_snapshot(user_id)
    if patch.memory_summary:
        snapshot = memory_repository.update_summary(user_id, patch.memory_summary)
    for fact in patch.memory_facts:
        snapshot = memory_repository.remember_fact(user_id, fact)
    return snapshot
