"""评估报告仓储实现。"""

from __future__ import annotations

from pathlib import Path

from ..config import get_settings
from ..domain import LonelinessReport
from .base import read_json, write_json


class ReportRepository:
    """按用户保存 Markdown 和 JSON 形式的评估报告。"""

    def __init__(self, runtime_users_dir: str | Path | None = None) -> None:
        """初始化报告仓储。"""

        settings = get_settings()
        self._runtime_users_dir = (
            Path(runtime_users_dir)
            if runtime_users_dir is not None
            else settings.paths.runtime_users_dir
        )
        self._runtime_users_dir.mkdir(parents=True, exist_ok=True)

    def _build_report_dir(self, user_id: str) -> Path:
        """返回指定用户的报告目录。"""

        return self._runtime_users_dir / user_id / "reports"

    def _build_json_path(self, user_id: str, report_id: str) -> Path:
        """返回 JSON 报告路径。"""

        return self._build_report_dir(user_id) / f"{report_id}.json"

    def _build_markdown_path(self, user_id: str, report_id: str) -> Path:
        """返回 Markdown 报告路径。"""

        return self._build_report_dir(user_id) / f"{report_id}.md"

    def save_report(self, report: LonelinessReport) -> LonelinessReport:
        """同时保存 JSON 和 Markdown 形式的报告。"""

        report_dir = self._build_report_dir(report.user_id)
        report_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            self._build_json_path(report.user_id, report.report_id),
            report.model_dump(mode="json"),
        )
        markdown_path = self._build_markdown_path(report.user_id, report.report_id)
        markdown_path.write_text(report.markdown, encoding="utf-8")
        return report

    def get_report(self, user_id: str, report_id: str) -> LonelinessReport | None:
        """按报告 ID 读取报告。"""

        payload = read_json(self._build_json_path(user_id, report_id))
        if payload is None:
            return None
        return LonelinessReport.model_validate(payload)

    def get_latest_report(self, user_id: str) -> LonelinessReport | None:
        """读取最近一次保存的报告。"""

        report_dir = self._build_report_dir(user_id)
        if not report_dir.exists():
            return None
        reports: list[LonelinessReport] = []
        for file_path in sorted(report_dir.glob("report-*.json")):
            payload = read_json(file_path)
            if payload:
                reports.append(LonelinessReport.model_validate(payload))
        if not reports:
            return None
        return sorted(reports, key=lambda item: item.created_at)[-1]
