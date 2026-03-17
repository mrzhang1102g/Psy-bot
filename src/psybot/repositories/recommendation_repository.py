"""支持性推荐仓储实现。"""

from __future__ import annotations

from pathlib import Path

from ..config import get_settings
from ..domain import RecommendationBundle
from .base import read_json, write_json


class RecommendationRepository:
    """按用户保存推荐结果。"""

    def __init__(self, runtime_users_dir: str | Path | None = None) -> None:
        """初始化推荐仓储。"""

        settings = get_settings()
        self._runtime_users_dir = (
            Path(runtime_users_dir)
            if runtime_users_dir is not None
            else settings.paths.runtime_users_dir
        )
        self._runtime_users_dir.mkdir(parents=True, exist_ok=True)

    def _build_dir(self, user_id: str) -> Path:
        """返回指定用户的推荐目录。"""

        return self._runtime_users_dir / user_id / "recommendations"

    def _build_path(self, user_id: str, recommendation_id: str) -> Path:
        """返回指定推荐结果路径。"""

        return self._build_dir(user_id) / f"{recommendation_id}.json"

    def save_bundle(self, bundle: RecommendationBundle) -> RecommendationBundle:
        """保存推荐结果。"""

        write_json(
            self._build_path(bundle.user_id, bundle.recommendation_id),
            bundle.model_dump(mode="json"),
        )
        return bundle

    def get_latest_bundle(self, user_id: str) -> RecommendationBundle | None:
        """读取最近一次推荐结果。"""

        directory = self._build_dir(user_id)
        if not directory.exists():
            return None
        bundles: list[RecommendationBundle] = []
        for file_path in sorted(directory.glob("recommendation-*.json")):
            payload = read_json(file_path)
            if payload:
                bundles.append(RecommendationBundle.model_validate(payload))
        if not bundles:
            return None
        return sorted(bundles, key=lambda item: item.created_at)[-1]
