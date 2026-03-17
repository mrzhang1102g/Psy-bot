"""长期记忆仓储实现。"""

from __future__ import annotations

from pathlib import Path

from ..config import get_settings
from ..domain import MemorySnapshot
from .base import read_json, utc_now_iso, write_json


class MemoryRepository:
    """按用户保存长期记忆摘要和事实列表。"""

    def __init__(self, runtime_users_dir: str | Path | None = None) -> None:
        """初始化长期记忆仓储。"""

        settings = get_settings()
        self._runtime_users_dir = (
            Path(runtime_users_dir)
            if runtime_users_dir is not None
            else settings.paths.runtime_users_dir
        )
        self._runtime_users_dir.mkdir(parents=True, exist_ok=True)

    def _build_path(self, user_id: str) -> Path:
        """返回指定用户的记忆文件路径。"""

        return self._runtime_users_dir / user_id / "memory.json"

    def _build_default_snapshot(self, user_id: str) -> MemorySnapshot:
        """在记忆不存在时构建默认对象。"""

        return MemorySnapshot(user_id=user_id, updated_at=utc_now_iso())

    def get_snapshot(self, user_id: str) -> MemorySnapshot:
        """读取用户记忆，不存在时返回默认对象。"""

        payload = read_json(self._build_path(user_id))
        if payload is None:
            return self._build_default_snapshot(user_id)
        return MemorySnapshot.model_validate(payload)

    def save_snapshot(self, snapshot: MemorySnapshot) -> MemorySnapshot:
        """保存用户记忆。"""

        write_json(self._build_path(snapshot.user_id), snapshot.model_dump(mode="json"))
        return snapshot

    def remember_fact(self, user_id: str, fact: str) -> MemorySnapshot:
        """追加一条长期事实记忆。"""

        snapshot = self.get_snapshot(user_id)
        cleaned_fact = fact.strip()
        facts = list(snapshot.facts)
        if cleaned_fact and cleaned_fact not in facts:
            facts.append(cleaned_fact)
        updated = snapshot.model_copy(
            update={
                "facts": facts[-20:],
                "updated_at": utc_now_iso(),
            }
        )
        return self.save_snapshot(updated)

    def update_summary(self, user_id: str, summary: str) -> MemorySnapshot:
        """更新用户记忆摘要。"""

        snapshot = self.get_snapshot(user_id)
        updated = snapshot.model_copy(
            update={
                "summary": summary.strip(),
                "updated_at": utc_now_iso(),
            }
        )
        return self.save_snapshot(updated)
