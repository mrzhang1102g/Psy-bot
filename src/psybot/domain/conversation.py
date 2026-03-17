"""对话历史领域模型。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ConversationMessageRecord(BaseModel):
    """定义一条可持久化的对话消息。"""

    role: str
    content: str
    timestamp: str
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
