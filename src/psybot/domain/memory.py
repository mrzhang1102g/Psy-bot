"""对话记忆领域模型。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class MemorySnapshot(BaseModel):
    """定义用户级长期记忆快照。"""

    user_id: str
    summary: str = ""
    facts: list[str] = Field(default_factory=list)
    updated_at: str
