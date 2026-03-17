"""对话历史仓储实现。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import get_settings
from ..domain import ConversationMessageRecord
from .base import append_jsonl, read_jsonl


class ConversationRepository:
    """按用户和线程保存对话历史。"""

    def __init__(self, runtime_users_dir: str | Path | None = None) -> None:
        """初始化对话历史仓储。"""

        settings = get_settings()
        self._runtime_users_dir = (
            Path(runtime_users_dir)
            if runtime_users_dir is not None
            else settings.paths.runtime_users_dir
        )
        self._runtime_users_dir.mkdir(parents=True, exist_ok=True)

    def _build_thread_path(self, user_id: str, thread_id: str) -> Path:
        """返回指定线程的 JSONL 路径。"""

        return (
            self._runtime_users_dir
            / user_id
            / "conversations"
            / f"{thread_id}.jsonl"
        )

    def append_message(
        self,
        user_id: str,
        thread_id: str,
        message: ConversationMessageRecord,
    ) -> ConversationMessageRecord:
        """向指定线程追加一条消息。"""

        append_jsonl(
            self._build_thread_path(user_id, thread_id),
            message.model_dump(mode="json"),
        )
        return message

    def append_messages(
        self,
        user_id: str,
        thread_id: str,
        messages: list[ConversationMessageRecord],
    ) -> list[ConversationMessageRecord]:
        """向指定线程批量追加多条消息。"""

        for message in messages:
            self.append_message(user_id, thread_id, message)
        return messages

    def read_messages(
        self,
        user_id: str,
        thread_id: str,
        *,
        limit: int | None = None,
    ) -> list[ConversationMessageRecord]:
        """读取指定线程的消息列表。"""

        records = [
            ConversationMessageRecord.model_validate(payload)
            for payload in read_jsonl(self._build_thread_path(user_id, thread_id))
        ]
        if limit is None:
            return records
        return records[-limit:]

    def read_message_payloads(
        self,
        user_id: str,
        thread_id: str,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """返回适合直接传给模型的消息载荷。"""

        records = self.read_messages(user_id, thread_id, limit=limit)
        payloads: list[dict[str, Any]] = []
        for record in records:
            payload = {
                "role": record.role,
                "content": record.content,
            }
            if record.name:
                payload["name"] = record.name
            payloads.append(payload)
        return payloads
