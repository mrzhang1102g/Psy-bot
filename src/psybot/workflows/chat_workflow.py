"""自然对话主工作流。"""

from __future__ import annotations

from typing import Any

from ..config import get_settings
from ..interfaces.langgraph_app import make_graph
from ..repositories import ConversationRepository


def _build_run_config(
    user_id: str,
    thread_id: str,
    *,
    model=None,
) -> dict[str, Any]:
    """构建 LangGraph 调用配置。"""

    return {
        "configurable": {
            "user_id": user_id,
            "thread_id": thread_id,
            "model": model,
        }
    }


def run_chat_turn(
    user_input: str,
    user_id: str | None = None,
    thread_id: str | None = None,
    *,
    model=None,
) -> dict[str, Any]:
    """执行一轮完整的自然对话流程。"""

    settings = get_settings()
    effective_user_id = user_id or settings.default_user_id
    effective_thread_id = thread_id or settings.default_thread_id
    conversation_repository = ConversationRepository()
    history_payloads = conversation_repository.read_message_payloads(
        effective_user_id,
        effective_thread_id,
        limit=8,
    )
    graph = make_graph()
    return graph.invoke(
        {
            "messages": history_payloads
            + [
                {
                    "role": "user",
                    "content": user_input,
                }
            ]
        },
        config=_build_run_config(
            effective_user_id,
            effective_thread_id,
            model=model,
        ),
    )
