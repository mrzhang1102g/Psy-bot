"""提示词模块导出。"""

from .report_prompt import build_report_prompt
from .system_prompt import build_system_prompt

__all__ = ["build_report_prompt", "build_system_prompt"]
