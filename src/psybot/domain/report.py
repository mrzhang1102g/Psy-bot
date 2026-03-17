"""评估报告领域模型。"""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field


def _new_report_id() -> str:
    """生成新的报告记录 ID。"""

    return f"report-{uuid.uuid4().hex[:12]}"


class LonelinessReport(BaseModel):
    """定义一次孤独评估后的报告对象。"""

    report_id: str = Field(default_factory=_new_report_id)
    assessment_id: str
    user_id: str
    thread_id: str
    title: str
    markdown: str
    summary: str
    sections: list[dict[str, str]]
    created_at: str
