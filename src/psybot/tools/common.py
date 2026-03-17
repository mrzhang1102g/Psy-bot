"""工具层通用辅助函数。"""

from __future__ import annotations

from typing import Any

from langchain.tools import ToolRuntime

from ..config import get_settings


def get_runtime_identifiers(runtime: ToolRuntime) -> tuple[str, str]:
    """从工具运行时配置中解析用户和线程标识。"""

    settings = get_settings()
    configurable = runtime.config.get("configurable", {})
    user_id = str(configurable.get("user_id") or settings.default_user_id)
    thread_id = str(configurable.get("thread_id") or settings.default_thread_id)
    return user_id, thread_id


def ensure_serializable(value: Any) -> Any:
    """将 Pydantic 模型等对象转换为 JSON 友好结构。"""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [ensure_serializable(item) for item in value]
    if isinstance(value, dict):
        return {key: ensure_serializable(item) for key, item in value.items()}
    return value
