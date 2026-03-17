"""用户静态档案仓储实现。"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import get_settings
from ..domain.user_profile import UserProfileDocument


class UserProfileRepository:
    """基于本地 JSON 文件的静态用户档案仓储。"""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        """初始化用户档案仓储。"""

        settings = get_settings()
        self._base_dir = (
            Path(base_dir)
            if base_dir is not None
            else settings.paths.static_profiles_dir
        )

    def get_profile(self, user_id: str) -> UserProfileDocument:
        """按用户 ID 读取静态用户档案。"""

        profile_path = self._base_dir / f"{user_id}.json"
        if not profile_path.exists():
            raise FileNotFoundError(f"未找到用户档案：{profile_path}")

        with profile_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return UserProfileDocument.model_validate(payload)

    def list_user_ids(self) -> list[str]:
        """返回当前静态档案目录下的全部用户 ID。"""

        return sorted(
            path.stem
            for path in self._base_dir.glob("*.json")
            if path.is_file()
        )
