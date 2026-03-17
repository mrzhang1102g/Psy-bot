"""孤独量表草稿与结果仓储实现。"""

from __future__ import annotations

from pathlib import Path

from ..config import get_settings
from ..domain import LonelinessAssessmentDraft, LonelinessAssessmentResult
from .base import read_json, write_json


class LonelinessRepository:
    """按用户保存量表草稿和完成后的结果。"""

    def __init__(self, runtime_users_dir: str | Path | None = None) -> None:
        """初始化量表仓储。"""

        settings = get_settings()
        self._runtime_users_dir = (
            Path(runtime_users_dir)
            if runtime_users_dir is not None
            else settings.paths.runtime_users_dir
        )
        self._runtime_users_dir.mkdir(parents=True, exist_ok=True)

    def _build_assessment_dir(self, user_id: str) -> Path:
        """返回指定用户的量表目录。"""

        return self._runtime_users_dir / user_id / "assessments"

    def _build_draft_path(self, user_id: str, thread_id: str) -> Path:
        """返回指定线程的量表草稿路径。"""

        return self._build_assessment_dir(user_id) / f"draft-{thread_id}.json"

    def _build_result_path(self, user_id: str, assessment_id: str) -> Path:
        """返回指定结果的存储路径。"""

        return self._build_assessment_dir(user_id) / f"{assessment_id}.json"

    def get_draft(
        self,
        user_id: str,
        thread_id: str,
    ) -> LonelinessAssessmentDraft | None:
        """读取指定线程的量表草稿。"""

        payload = read_json(self._build_draft_path(user_id, thread_id))
        if payload is None:
            return None
        return LonelinessAssessmentDraft.model_validate(payload)

    def save_draft(
        self,
        draft: LonelinessAssessmentDraft,
    ) -> LonelinessAssessmentDraft:
        """保存量表草稿。"""

        write_json(
            self._build_draft_path(draft.user_id, draft.thread_id),
            draft.model_dump(mode="json"),
        )
        return draft

    def clear_draft(self, user_id: str, thread_id: str) -> None:
        """删除指定线程的量表草稿。"""

        draft_path = self._build_draft_path(user_id, thread_id)
        if draft_path.exists():
            draft_path.unlink()

    def save_result(
        self,
        result: LonelinessAssessmentResult,
    ) -> LonelinessAssessmentResult:
        """保存量表评估结果。"""

        write_json(
            self._build_result_path(result.user_id, result.assessment_id),
            result.model_dump(mode="json"),
        )
        return result

    def get_result(
        self,
        user_id: str,
        assessment_id: str,
    ) -> LonelinessAssessmentResult | None:
        """按评估 ID 读取量表结果。"""

        payload = read_json(self._build_result_path(user_id, assessment_id))
        if payload is None:
            return None
        return LonelinessAssessmentResult.model_validate(payload)

    def list_results(self, user_id: str) -> list[LonelinessAssessmentResult]:
        """列出用户的全部量表结果。"""

        results: list[LonelinessAssessmentResult] = []
        assessment_dir = self._build_assessment_dir(user_id)
        if not assessment_dir.exists():
            return results

        for file_path in sorted(assessment_dir.glob("assessment-*.json")):
            payload = read_json(file_path)
            if payload:
                results.append(LonelinessAssessmentResult.model_validate(payload))
        return results

    def get_latest_result(self, user_id: str) -> LonelinessAssessmentResult | None:
        """读取最近一次量表结果。"""

        results = self.list_results(user_id)
        if not results:
            return None
        return sorted(results, key=lambda item: item.created_at)[-1]
