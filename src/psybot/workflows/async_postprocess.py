"""本地单线程异步后处理执行器。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
import os
from typing import Any

from ..utils.logger import get_logger

logger = get_logger("async_postprocess")

_EXECUTOR = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="psybot-postprocess",
)


def should_run_inline(runtime_configurable: Mapping[str, Any] | None = None) -> bool:
    """判断当前环境是否应以内联模式执行异步后处理。"""

    if runtime_configurable and runtime_configurable.get("async_mode") == "inline":
        return True
    normalized = str(os.environ.get("PSYBOT_ASYNC_MODE", "")).strip().lower()
    return normalized == "inline"


def run_or_submit(
    *,
    task_name: str,
    fn: Callable[[], None],
    inline: bool = False,
) -> Future[Any] | None:
    """以内联或后台线程方式执行异步后处理任务。"""

    if inline:
        logger.info("async job running inline: {}", task_name)
        fn()
        return None

    logger.info("async job submitted: {}", task_name)
    return _EXECUTOR.submit(fn)
