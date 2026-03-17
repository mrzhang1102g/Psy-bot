"""Studio Chat 线程会话仓储实现。"""

from __future__ import annotations

from pathlib import Path
import random

from ..config import get_settings
from ..domain import ChatSessionState
from .base import read_json, utc_now_iso, write_json


class ChatSessionRepository:
    """负责按线程保存随机用户绑定与会话状态。"""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        """初始化线程会话仓储。"""

        settings = get_settings()
        self._base_dir = (
            Path(base_dir)
            if base_dir is not None
            else settings.paths.threads_dir
        )
        self._base_dir.mkdir(parents=True, exist_ok=True)
        self._random = random.SystemRandom()

    def _build_path(self, thread_id: str) -> Path:
        """返回指定线程会话文件路径。"""

        return self._base_dir / f"{thread_id}.json"

    def get_session(self, thread_id: str) -> ChatSessionState | None:
        """读取指定线程的会话状态。"""

        payload = read_json(self._build_path(thread_id))
        if payload is None:
            return None
        return ChatSessionState.model_validate(payload)

    def save_session(self, session: ChatSessionState) -> ChatSessionState:
        """保存线程会话状态。"""

        write_json(
            self._build_path(session.thread_id),
            session.model_dump(mode="json"),
        )
        return session

    def get_or_create_session(
        self,
        *,
        thread_id: str,
        explicit_user_id: str | None,
        available_user_ids: list[str],
    ) -> ChatSessionState:
        """读取或创建线程会话，并在需要时随机分配用户。"""

        existing = self.get_session(thread_id)
        if existing is not None:
            return existing

        if explicit_user_id:
            user_id = explicit_user_id
        else:
            if not available_user_ids:
                raise ValueError("静态用户档案为空，无法为新线程分配用户。")
            user_id = self._random.choice(available_user_ids)

        session = ChatSessionState.build_default(
            thread_id=thread_id,
            user_id=user_id,
            created_at=utc_now_iso(),
        )
        return self.save_session(session)
