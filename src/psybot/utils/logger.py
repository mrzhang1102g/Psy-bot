"""基于 loguru 的日志工具模块。"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger as _logger

from ..config import get_settings


class LogManager:
    """负责统一配置并提供项目日志记录器。"""

    _configured = False
    _default_format = (
        "{time:YYYY-MM-DD HH:mm:ss} | "
        "{level: <8} | "
        "{extra[name]} | "
        "{message}"
    )

    @classmethod
    def configure(
        cls,
        *,
        level: str | None = None,
        log_dir: str | Path | None = None,
        filename: str | None = None,
        serialize: bool | None = None,
    ):
        """初始化日志输出目标，并返回底层日志实例。"""

        settings = get_settings()
        log_settings = settings.log

        target_dir = Path(log_dir) if log_dir else log_settings.directory
        target_dir.mkdir(parents=True, exist_ok=True)
        target_file = target_dir / (filename or log_settings.filename)

        _logger.remove()
        _logger.add(
            sys.stderr,
            level=(level or log_settings.level).upper(),
            enqueue=True,
            backtrace=False,
            diagnose=False,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{extra[name]}</cyan> | "
                "<level>{message}</level>"
            ),
        )
        _logger.add(
            target_file,
            level=(level or log_settings.level).upper(),
            rotation=log_settings.rotation,
            retention=log_settings.retention,
            serialize=log_settings.serialize if serialize is None else serialize,
            enqueue=True,
            backtrace=False,
            diagnose=False,
            encoding="utf-8",
            format=cls._default_format,
        )
        cls._configured = True
        return _logger

    @classmethod
    def get_logger(cls, name: str = "psybot"):
        """获取带组件名称绑定信息的日志记录器。"""

        if not cls._configured:
            cls.configure()
        return _logger.bind(name=name)


def get_logger(name: str = "psybot"):
    """按名称返回一个已经绑定上下文信息的日志记录器。"""

    return LogManager.get_logger(name)
