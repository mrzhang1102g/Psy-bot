"""Psy-bot 工具选择与状态持久化中间件。"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_config

from ...config import get_settings
from ...domain import ConversationMessageRecord
from ...repositories import (
    ConversationRepository,
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
)
from ...repositories.base import utc_now_iso
from ...tools import ToolRegistry, ToolSelectionContext
from ...utils.logger import get_logger
from ...workflows.profile_update_workflow import update_profile_from_turn

logger = get_logger("tool_selection_middleware")


def _message_text(message: BaseMessage) -> str:
    """提取消息中的纯文本内容。"""

    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


def _role_from_message(message: BaseMessage) -> str:
    """将 LangChain 消息类型转换成项目内部角色名。"""

    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, ToolMessage):
        return "tool"
    if isinstance(message, AIMessage):
        return "assistant"
    return "system"


def _build_tool_trace(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """从消息列表中提取工具调用轨迹。"""

    trace: list[dict[str, Any]] = []
    last_tool_calls: dict[str, dict[str, Any]] = {}
    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []):
                last_tool_calls[tool_call["id"]] = {
                    "tool_name": tool_call["name"],
                    "args": tool_call.get("args", {}),
                    "output": None,
                }
        elif isinstance(message, ToolMessage):
            tool_entry = last_tool_calls.get(message.tool_call_id, {})
            trace.append(
                {
                    "tool_name": tool_entry.get("tool_name", getattr(message, "name", "unknown_tool")),
                    "args": tool_entry.get("args", {}),
                    "output": message.content,
                }
            )
    return trace


def _model_supports_tools(model: BaseChatModel) -> bool:
    """判断当前模型是否实现了工具绑定能力。"""

    return model.__class__.bind_tools is not BaseChatModel.bind_tools


def _build_state_snapshot(
    *,
    user_id: str,
    thread_id: str,
    dynamic_profile_repository: DynamicProfileRepository,
    memory_repository: MemoryRepository,
    loneliness_repository: LonelinessRepository,
    report_repository: ReportRepository,
    recommendation_repository: RecommendationRepository,
) -> dict[str, Any]:
    """加载当前用户的运行态快照。"""

    dynamic_profile = dynamic_profile_repository.get_profile(user_id)
    memory = memory_repository.get_snapshot(user_id)
    latest_result = loneliness_repository.get_latest_result(user_id)
    latest_report = report_repository.get_latest_report(user_id)
    latest_recommendation = recommendation_repository.get_latest_bundle(user_id)
    draft = loneliness_repository.get_draft(user_id, thread_id)
    return {
        "dynamic_profile": dynamic_profile.model_dump(mode="json"),
        "memory": memory.model_dump(mode="json"),
        "latest_assessment": latest_result.model_dump(mode="json") if latest_result else None,
        "latest_report": latest_report.model_dump(mode="json") if latest_report else None,
        "latest_recommendation": (
            latest_recommendation.model_dump(mode="json")
            if latest_recommendation
            else None
        ),
        "assessment_draft": draft.model_dump(mode="json") if draft else None,
    }


class PsybotToolSelectionMiddleware(AgentMiddleware):
    """按用户输入渐进式选择工具，并在回合结束后写回状态。"""

    def __init__(
        self,
        *,
        tool_registry: ToolRegistry,
        conversation_repository: ConversationRepository,
        dynamic_profile_repository: DynamicProfileRepository,
        memory_repository: MemoryRepository,
        loneliness_repository: LonelinessRepository,
        report_repository: ReportRepository,
        recommendation_repository: RecommendationRepository,
    ) -> None:
        """初始化 Psy-bot 工具选择中间件。"""

        self._tool_registry = tool_registry
        self.tools = tool_registry.get_all_tools()
        self._conversation_repository = conversation_repository
        self._dynamic_profile_repository = dynamic_profile_repository
        self._memory_repository = memory_repository
        self._loneliness_repository = loneliness_repository
        self._report_repository = report_repository
        self._recommendation_repository = recommendation_repository

    def _resolve_ids(self) -> tuple[str, str]:
        """从当前运行配置中解析用户和线程标识。"""

        config = get_config()
        configurable = config.get("configurable", {})
        user_id = str(configurable.get("user_id", "U001"))
        thread_id = str(configurable.get("thread_id", "thread-default"))
        return user_id, thread_id

    def _build_selection_context(self, user_input: str) -> ToolSelectionContext:
        """根据当前运行态构建工具选择上下文。"""

        user_id, thread_id = self._resolve_ids()
        draft = self._loneliness_repository.get_draft(user_id, thread_id)
        latest_result = self._loneliness_repository.get_latest_result(user_id)
        latest_report = self._report_repository.get_latest_report(user_id)
        settings = get_settings()
        return ToolSelectionContext(
            user_input=user_input,
            user_id=user_id,
            thread_id=thread_id,
            has_pending_assessment=draft is not None,
            has_latest_assessment=latest_result is not None,
            has_latest_report=latest_report is not None,
            recommendation_enabled=settings.flags.enable_recommendation,
            xhs_enabled=settings.flags.enable_xhs_tools,
        )

    def before_agent(self, state: dict[str, Any], runtime) -> dict[str, Any]:
        """在 Agent 执行前加载初始状态快照。"""

        user_id, thread_id = self._resolve_ids()
        snapshot = _build_state_snapshot(
            user_id=user_id,
            thread_id=thread_id,
            dynamic_profile_repository=self._dynamic_profile_repository,
            memory_repository=self._memory_repository,
            loneliness_repository=self._loneliness_repository,
            report_repository=self._report_repository,
            recommendation_repository=self._recommendation_repository,
        )
        logger.info(
            "before_agent: user_id={} thread_id={} history_message_count={}",
            user_id,
            thread_id,
            max(len(state["messages"]) - 1, 0),
        )
        return {
            "artifacts": snapshot,
            "state": {
                "history_message_count": max(len(state["messages"]) - 1, 0),
                "active_tool_names": [],
                "active_provider_names": [],
                "selection_reasons": {},
            },
            "tool_trace": [],
        }

    def wrap_model_call(self, request: ModelRequest, handler):
        """在模型调用前按当前输入动态选择本轮工具。"""

        user_input = ""
        for message in reversed(request.messages):
            if isinstance(message, HumanMessage):
                user_input = _message_text(message)
                break

        resolved = self._tool_registry.resolve(self._build_selection_context(user_input))
        selected_tools = resolved.tools if _model_supports_tools(request.model) else []
        state_payload = dict(request.state)
        state_snapshot = dict(state_payload.get("state", {}))
        state_snapshot.update(
            {
                "active_tool_names": [tool.name for tool in selected_tools],
                "active_provider_names": resolved.providers,
                "selection_reasons": resolved.reasons,
            }
        )
        state_payload["state"] = state_snapshot
        system_message_text = request.system_prompt or ""
        tool_hint_lines = [
            f"- {provider}: {reason}"
            for provider, reason in resolved.reasons.items()
        ]
        enhanced_system_message = SystemMessage(
            content="\n\n".join(
                part
                for part in [
                    system_message_text,
                    "本轮可用工具："
                    + (
                        "\n" + "\n".join(tool_hint_lines)
                        if tool_hint_lines
                        else "\n- 当前仅保留基础回复能力。"
                    ),
                ]
                if part
            )
        )
        logger.info(
            "wrap_model_call: providers={} tools={} user_input={}",
            resolved.providers,
            [tool.name for tool in selected_tools],
            user_input[:120],
        )
        return handler(
            request.override(
                tools=selected_tools,
                system_message=enhanced_system_message,
                state=state_payload,
            )
        )

    def after_agent(self, state: dict[str, Any], runtime) -> dict[str, Any]:
        """在 Agent 执行后持久化消息、刷新快照并写回工具轨迹。"""

        user_id, thread_id = self._resolve_ids()
        history_message_count = state.get("state", {}).get("history_message_count", 0)
        new_messages = state["messages"][history_message_count:]
        records: list[ConversationMessageRecord] = []
        for message in new_messages:
            if not isinstance(message, BaseMessage):
                continue
            metadata: dict[str, Any] = {}
            if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
                metadata["tool_calls"] = message.tool_calls
            if isinstance(message, ToolMessage):
                metadata["tool_call_id"] = message.tool_call_id
            records.append(
                ConversationMessageRecord(
                    role=_role_from_message(message),
                    content=_message_text(message),
                    timestamp=utc_now_iso(),
                    name=getattr(message, "name", None),
                    metadata=metadata,
                )
            )

        if records:
            self._conversation_repository.append_messages(user_id, thread_id, records)

        latest_user_message = next(
            (record.content for record in reversed(records) if record.role == "user"),
            "",
        )
        latest_assistant_message = next(
            (record.content for record in reversed(records) if record.role == "assistant"),
            "",
        )
        latest_assessment = self._loneliness_repository.get_latest_result(user_id)
        latest_report = self._report_repository.get_latest_report(user_id)
        if latest_user_message or latest_assistant_message:
            update_profile_from_turn(
                user_id=user_id,
                user_message=latest_user_message,
                assistant_message=latest_assistant_message,
                dynamic_profile_repository=self._dynamic_profile_repository,
                memory_repository=self._memory_repository,
                latest_assessment_id=(
                    latest_assessment.assessment_id if latest_assessment else None
                ),
                latest_report_id=(
                    latest_report.report_id if latest_report else None
                ),
            )

        snapshot = _build_state_snapshot(
            user_id=user_id,
            thread_id=thread_id,
            dynamic_profile_repository=self._dynamic_profile_repository,
            memory_repository=self._memory_repository,
            loneliness_repository=self._loneliness_repository,
            report_repository=self._report_repository,
            recommendation_repository=self._recommendation_repository,
        )
        tool_trace = _build_tool_trace(state["messages"])
        state_payload = dict(state.get("state", {}))
        state_payload["tool_trace_count"] = len(tool_trace)
        logger.info(
            "after_agent: user_id={} thread_id={} new_record_count={} tool_trace_count={}",
            user_id,
            thread_id,
            len(records),
            len(tool_trace),
        )
        return {
            "artifacts": snapshot,
            "state": state_payload,
            "tool_trace": tool_trace,
        }
