"""LangGraph Studio Chat 优先入口。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import uuid
from collections.abc import Mapping
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_config
from langgraph.graph import END, START, MessagesState, StateGraph

from psybot.agents import build_chat_model, create_chat_agent
from psybot.config import get_settings
from psybot.domain import (
    AssessmentAgentResult,
    AssessmentCoordinatorResult,
    AsyncJobRecord,
    ChatIntent,
    ChatSessionState,
    ConversationMessageRecord,
    DynamicUserProfile,
    DynamicProfilePatch,
    IntentPipelineResult,
    LonelinessAssessmentResult,
    MemorySnapshot,
    NextAssessmentQuestion,
    RecommendationBundle,
    ReplyInputBundle,
    ReplyContract,
    RetrievalSummary,
    ThreadContextCache,
    UserProfileDocument,
)
from psybot.integrations.xhs import XhsService
from psybot.interfaces.studio_tool_labels import get_studio_tool_display_name
from psybot.repositories import (
    ChatSessionRepository,
    ConversationRepository,
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
    UserProfileRepository,
)
from psybot.repositories.base import utc_now_iso
from psybot.utils.logger import get_logger
from psybot.workflows.async_postprocess import run_or_submit, should_run_inline
from psybot.workflows.profile_update_workflow import (
    apply_dynamic_profile_patch,
    apply_memory_patch,
)
from psybot.workflows.studio_chat_workflow import (
    complete_assessment_if_needed,
    hydrate_session_cache,
    resolve_or_create_session,
    sync_session_cache,
)
from psybot.workflows.turn_analysis_workflow import (
    apply_assessment_post_update,
    coordinate_assessment_turn,
    resolve_remaining_questions_from_history,
    run_intent_pipeline,
    review_reply_with_coach,
)

logger = get_logger("langgraph_app")


class StudioGraphState(MessagesState):
    """定义 LangGraph Studio 使用的图状态。"""

    artifacts: dict[str, Any]
    state: dict[str, Any]
    tool_trace: list[dict[str, Any]]


def _coerce_message(message: BaseMessage | dict[str, Any]) -> BaseMessage:
    """将输入消息统一转换为 LangChain 消息对象。"""

    if isinstance(message, BaseMessage):
        return message

    role = str(message.get("role", "user"))
    content = message.get("content", "")
    if role == "assistant":
        return AIMessage(content=content, name=message.get("name"))
    if role == "tool":
        return ToolMessage(
            content=content,
            tool_call_id=str(message.get("tool_call_id", f"tool-{uuid.uuid4().hex[:8]}")),
            name=message.get("name"),
        )
    if role == "system":
        return SystemMessage(content=content, name=message.get("name"))
    return HumanMessage(content=content, name=message.get("name"))


def _coerce_messages(messages: list[BaseMessage | dict[str, Any]]) -> list[BaseMessage]:
    """将消息列表统一转换为 LangChain 消息对象列表。"""

    return [_coerce_message(message) for message in messages]


def _message_text(message: BaseMessage | Any) -> str:
    """提取消息中的纯文本内容。"""

    content = getattr(message, "content", message)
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


def _extract_latest_user_message(messages: list[BaseMessage]) -> str:
    """返回当前回合最后一条用户消息。"""

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return _message_text(message)
    return ""


def _extract_latest_assistant_message(messages: list[BaseMessage]) -> str:
    """返回当前回合最后一条助手消息。"""

    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            return _message_text(message)
    return ""


def _filter_agent_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """过滤出需要继续喂给主聊天 Agent 的对话历史。"""

    filtered: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            filtered.append(message)
            continue
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            filtered.append(message)
    return filtered


def _resolve_runtime_identifiers(
    state: StudioGraphState,
) -> tuple[str | None, str]:
    """解析当前回合使用的用户和线程标识。"""

    settings = get_settings()
    runtime_config = get_config()
    configurable = dict(runtime_config.get("configurable", {}))
    previous_state = dict(state.get("state", {}))

    explicit_user_id = configurable.get("user_id") or previous_state.get("user_id")
    thread_id = (
        configurable.get("thread_id")
        or previous_state.get("thread_id")
        or f"thread-{uuid.uuid4().hex[:12]}"
    )
    return (
        str(explicit_user_id) if explicit_user_id else None,
        str(thread_id or settings.default_thread_id),
    )


def _serialize_tool_output(output: Any) -> str:
    """将工具输出序列化为适合 ToolMessage 展示的字符串。"""

    if isinstance(output, str):
        return output
    return json.dumps(output, ensure_ascii=False, default=str)


def _replace_latest_assistant_message(
    messages: list[BaseMessage],
    *,
    new_text: str,
) -> list[BaseMessage]:
    """替换消息列表中最后一条纯助手文本。"""

    replaced_messages = list(messages)
    for index in range(len(replaced_messages) - 1, -1, -1):
        message = replaced_messages[index]
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            replaced_messages[index] = message.model_copy(update={"content": new_text})
            break
    return replaced_messages


def _contains_identity_leak(text: str) -> bool:
    """判断助手回复是否暴露了系统或模型身份。"""

    if not text:
        return False
    leak_patterns = (
        r"我是\s*psy[- ]?bot",
        r"我姓\s*psy",
        r"我叫\s*psy",
        r"我是\s*psy",
        r"我是\s*(?:ai|人工智能|系统|助手|客服)",
        r"作为\s*(?:ai|人工智能|系统|助手)",
        r"我作为\s*(?:ai|人工智能|系统|助手)",
        r"\bpsy[- ]?bot\b",
    )
    lowered = text.lower()
    return any(re.search(pattern, lowered, flags=re.IGNORECASE) for pattern in leak_patterns)


def _sanitize_assistant_identity_reply(text: str) -> str:
    """移除会暴露身份的句子，避免把后台身份信息发给用户。"""

    if not _contains_identity_leak(text):
        return text

    segments = re.split(r"([。！？!?；;\n]+)", text)
    cleaned_parts: list[str] = []
    for index in range(0, len(segments), 2):
        sentence = segments[index].strip()
        delimiter = segments[index + 1] if index + 1 < len(segments) else ""
        if not sentence:
            continue
        if _contains_identity_leak(sentence):
            continue
        cleaned_parts.append(f"{sentence}{delimiter}".strip())

    cleaned = "\n".join(part for part in cleaned_parts if part).strip()
    if cleaned:
        return cleaned
    return "先不说这个了，咱们接着聊。"


def _question_mark_count(text: str) -> int:
    """统计文本中的直接问号数量。"""

    return str(text).count("?") + str(text).count("？")


def _user_asked_directly(user_input: str) -> bool:
    """判断用户当前轮是否明确以问题或求推荐的方式发起对话。"""

    compact = re.sub(r"\s+", " ", str(user_input)).strip()
    if not compact:
        return False
    if _question_mark_count(compact) > 0:
        return True
    markers = ("你呢", "有推荐", "怎么", "有没有", "能不能", "知道吗", "推荐下", "推荐一下")
    return any(marker in compact for marker in markers)


def _split_reply_sentences(text: str) -> list[str]:
    """将回复拆成便于做风格收口的短句列表。"""

    sentences: list[str] = []
    normalized = str(text).replace("\r\n", "\n")
    for paragraph in normalized.split("\n"):
        stripped = paragraph.strip()
        if not stripped:
            continue
        for sentence in re.split(r"(?<=[。！？!?])", stripped):
            compact = sentence.strip()
            if compact:
                sentences.append(compact)
    return sentences


def _question_to_statement(sentence: str) -> str:
    """在只能保留一句时，将问句轻量改成陈述句。"""

    compact = sentence.strip()
    compact = re.sub(r"[？?]+$", "", compact)
    compact = re.sub(r"(吗|呢|么|吧)\s*$", "", compact)
    compact = compact.rstrip("，, ")
    if not compact:
        return "先顺着这个往下聊。"
    if compact.endswith(("。", "！")):
        return compact
    return f"{compact}。"


def _apply_reply_style_guard(
    text: str,
    *,
    user_input: str,
    messages: list[BaseMessage],
    turn_phase: str,
) -> str:
    """在最终发送前压缩问句密度，避免回复长期变成盘问。"""

    cleaned = _sanitize_assistant_identity_reply(text).strip()
    if not cleaned:
        return text

    user_asked = _user_asked_directly(user_input)
    recent_replies = [
        _message_text(message)
        for message in reversed(messages)
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None)
    ]
    recent_question_count = sum(
        1 for reply in recent_replies[:2] if _question_mark_count(reply) > 0
    )

    max_questions = 1
    if not user_asked:
        if turn_phase in {"opening", "natural_probe"}:
            max_questions = 0
        elif recent_question_count >= 1:
            max_questions = 0
        else:
            max_questions = 1

    if _question_mark_count(cleaned) <= max_questions:
        return cleaned

    sentences = _split_reply_sentences(cleaned)
    if not sentences:
        return cleaned

    kept: list[str] = []
    kept_questions = 0
    for sentence in sentences:
        is_question = _question_mark_count(sentence) > 0
        if not is_question:
            kept.append(sentence)
            continue
        if kept_questions < max_questions:
            kept.append(sentence)
            kept_questions += 1

    if not kept:
        return _question_to_statement(sentences[0])

    if max_questions == 0 and _question_mark_count(kept[-1]) > 0:
        kept[-1] = _question_to_statement(kept[-1])

    return "\n\n".join(sentence for sentence in kept if sentence).strip() or cleaned


def _sanitize_latest_assistant_message(messages: list[BaseMessage]) -> list[BaseMessage]:
    """对最后一条助手文本做身份泄露清洗。"""

    latest_reply = _extract_latest_assistant_message(messages)
    if not latest_reply:
        return messages
    sanitized_reply = _sanitize_assistant_identity_reply(latest_reply)
    if sanitized_reply == latest_reply:
        return messages
    return _replace_latest_assistant_message(messages, new_text=sanitized_reply)


def _postprocess_agent_reply(
    *,
    model: Any,
    user_input: str,
    input_messages: list[BaseMessage],
    agent_messages: list[BaseMessage],
    agent_new_messages: list[BaseMessage],
    coordination: AssessmentCoordinatorResult | None,
    retrieval_notes: list[dict[str, Any]],
    turn_count: int,
    completion_ratio: float,
    wrapper_trace: list[dict[str, Any]],
) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """统一处理主回复的身份清洗、教练修订与发送前风格收口。"""

    agent_messages = _sanitize_latest_assistant_message(agent_messages)
    agent_new_messages = _sanitize_latest_assistant_message(agent_new_messages)

    if coordination is not None:
        coach_review = review_reply_with_coach(
            model=model,
            user_input=user_input,
            draft_reply=_extract_latest_assistant_message(agent_new_messages),
            messages=input_messages,
            coordination=coordination,
            retrieval_notes=retrieval_notes[:5],
            turn_count=turn_count,
            completion_ratio=completion_ratio,
        )
        if coach_review.should_rewrite and coach_review.rewritten_reply:
            agent_messages = _replace_latest_assistant_message(
                agent_messages,
                new_text=coach_review.rewritten_reply,
            )
            agent_new_messages = _replace_latest_assistant_message(
                agent_new_messages,
                new_text=coach_review.rewritten_reply,
            )
        agent_messages = _sanitize_latest_assistant_message(agent_messages)
        agent_new_messages = _sanitize_latest_assistant_message(agent_new_messages)
        if coach_review.triggered:
            wrapper_trace.append(
                {
                    "tool_name": "coach_reply_revision",
                    "args": {"turn_count": turn_count},
                    "output": {
                        "passed": coach_review.passed,
                        "should_rewrite": coach_review.should_rewrite,
                        "issue_summary": coach_review.issue_summary,
                        "failure_reason": coach_review.failure_reason,
                    },
                }
            )

    final_reply = _extract_latest_assistant_message(agent_new_messages)
    guarded_reply = _apply_reply_style_guard(
        final_reply,
        user_input=user_input,
        messages=input_messages,
        turn_phase=coordination.turn_phase if coordination is not None else "opening",
    )
    if guarded_reply and guarded_reply != final_reply:
        logger.info("Applied reply style guard before sending final reply.")
        agent_messages = _replace_latest_assistant_message(
            agent_messages,
            new_text=guarded_reply,
        )
        agent_new_messages = _replace_latest_assistant_message(
            agent_new_messages,
            new_text=guarded_reply,
        )

    return agent_messages, agent_new_messages


def _find_latest_event(
    events: list[dict[str, Any]],
    tool_names: set[str],
) -> dict[str, Any] | None:
    """返回指定事件集合中最后出现的一条。"""

    for event in reversed(events):
        if str(event.get("tool_name", "")) in tool_names:
            return event
    return None


def _aggregate_synthetic_trace(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将细粒度内部事件合并为 Studio 更易读的阶段摘要。"""

    aggregated: list[dict[str, Any]] = []

    for tool_name in ("get_user_profile", "get_dynamic_profile"):
        event = _find_latest_event(events, {tool_name})
        if event is not None:
            aggregated.append(event)

    planning_event = _find_latest_event(events, {"assessment_coordinator", "assessment_turn_plan"})
    if planning_event is not None:
        output = dict(planning_event.get("output", {}))
        current_evaluation = dict(output.get("current_turn_evaluation", {}))
        next_question = dict(output.get("next_assessment_question", {}))
        aggregated.append(
            {
                "tool_name": "assessment_coordinator",
                "args": planning_event.get("args", {}),
                "output": {
                    "turn_phase": output.get("turn_phase", ""),
                    "should_probe_this_turn": output.get("should_probe_this_turn"),
                    "should_run_coach_revision": output.get("should_run_coach_revision"),
                    "coach_trigger_reason": output.get("coach_trigger_reason", ""),
                    "current_question_id": output.get("current_question_id"),
                    "current_question_semantic_focus": output.get("current_question_semantic_focus", ""),
                    "current_answer_choice": current_evaluation.get("answer_choice"),
                    "current_value": current_evaluation.get("value"),
                    "current_progressed": current_evaluation.get("progressed"),
                    "next_question_id": next_question.get("question_id"),
                    "next_question_signal": next_question.get("target_signal", ""),
                    "failure_reason": output.get("failure_reason", ""),
                },
            }
        )

    intent_event = _find_latest_event(events, {"intent_classification"})
    query_event = _find_latest_event(events, {"query_rewrite"})
    if intent_event is not None:
        aggregated.append(
            {
                "tool_name": "intent_classification",
                "args": {
                    "user_input": intent_event.get("args", {}).get("user_input", ""),
                },
                "output": {
                    "intent": intent_event.get("output", {}).get("intent", ""),
                    "should_retrieve": intent_event.get("output", {}).get("should_retrieve"),
                    "failure_reason": intent_event.get("output", {}).get("failure_reason", ""),
                },
            }
        )
    if query_event is not None:
        aggregated.append(query_event)

    for tool_name in (
        "opening_retrieval",
        "active_content_retrieval",
        "passive_content_retrieval",
        "get_xhs_note_info",
        "get_xhs_note_comments",
    ):
        event = _find_latest_event(events, {tool_name})
        if event is not None:
            aggregated.append(event)

    coach_event = _find_latest_event(events, {"coach_reply_revision", "reply_quality_check"})
    if coach_event is not None:
        coach_output = dict(coach_event.get("output", {}))
        aggregated.append(
            {
                "tool_name": "coach_reply_revision",
                "args": coach_event.get("args", {}),
                "output": {
                    "passed": coach_output.get("passed"),
                    "should_rewrite": coach_output.get("should_rewrite"),
                    "issue_summary": coach_output.get("issue_summary", ""),
                    "failure_reason": coach_output.get("failure_reason", ""),
                },
            }
        )

    profile_event = _find_latest_event(events, {"dynamic_profile_post_update"})
    memory_event = _find_latest_event(events, {"memory_post_update"})
    if profile_event or memory_event:
        aggregated.append(
            {
                "tool_name": "dynamic_profile_post_update",
                "args": (profile_event or memory_event).get("args", {}),
                "output": {
                    "summary": (profile_event or {}).get("output", {}).get("summary", ""),
                    "recent_topics": (profile_event or {}).get("output", {}).get("recent_topics", []),
                    "support_needs": (profile_event or {}).get("output", {}).get("support_needs", []),
                    "memory_summary": (memory_event or {}).get("output", {}).get("memory_summary", ""),
                    "memory_facts": (memory_event or {}).get("output", {}).get("memory_facts", []),
                },
            }
        )

    history_event = _find_latest_event(events, {"conversation_persist"})
    if history_event is not None:
        aggregated.append(history_event)

    return aggregated


def _build_tool_call_messages(events: list[dict[str, Any]]) -> list[BaseMessage]:
    """将内部事件转换为 Studio 可见的 synthetic tool calls。"""

    messages: list[BaseMessage] = []
    for event in _aggregate_synthetic_trace(events):
        tool_call_id = f"call_{uuid.uuid4().hex[:10]}"
        tool_name = str(event.get("tool_name", "unknown_tool"))
        display_name = get_studio_tool_display_name(tool_name)
        args = event.get("args", {})
        output = event.get("output", {})
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": tool_call_id,
                        "name": display_name,
                        "args": args,
                        "type": "tool_call",
                    }
                ],
                additional_kwargs={"synthetic": True},
            )
        )
        messages.append(
            ToolMessage(
                content=_serialize_tool_output(output),
                tool_call_id=tool_call_id,
                name=display_name,
                additional_kwargs={"synthetic": True},
            )
        )
    return messages


def _build_tool_trace(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """从消息列表中提取真实工具调用轨迹。"""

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
                    "output": _message_text(message),
                }
            )
    return trace


def _build_agent_run_config(
    *,
    user_id: str,
    thread_id: str,
    turn_context: dict[str, Any],
) -> dict[str, Any]:
    """构建主聊天 Agent 的运行配置。"""

    return {
        "configurable": {
            "user_id": user_id,
            "thread_id": thread_id,
            "turn_context": turn_context,
        }
    }


def _build_public_state(
    *,
    session_payload: dict[str, Any],
    retrieval_payload: dict[str, Any],
    new_thread: bool,
    completion_result: dict[str, Any] | None,
) -> dict[str, Any]:
    """构建返回给 Studio 的状态摘要。"""

    return {
        "user_id": session_payload["user_id"],
        "thread_id": session_payload["thread_id"],
        "new_thread": new_thread,
        "turn_count": session_payload["turn_count"],
        "first_turn_retrieval_completed": session_payload["first_turn_retrieval_completed"],
        "current_intent": session_payload["current_intent"],
        "completion_ratio": session_payload["completion_ratio"],
        "stagnation_turns": session_payload["stagnation_turns"],
        "last_selected_question_id": session_payload.get("last_selected_question_id"),
        "latest_retrieval": retrieval_payload,
        "forced_completion": bool(completion_result and completion_result.get("forced_completion")),
        "pending_async_jobs": session_payload.get("pending_async_jobs", []),
    }


def _build_turn_context_session_payload(session: ChatSessionState) -> dict[str, Any]:
    """构建传给主聊天 Agent 的轻量会话摘要。"""

    return {
        "user_id": session.user_id,
        "thread_id": session.thread_id,
        "turn_count": session.turn_count,
        "first_turn_retrieval_completed": session.first_turn_retrieval_completed,
        "current_intent": session.current_intent,
        "completion_ratio": session.completion_ratio,
        "stagnation_turns": session.stagnation_turns,
        "direct_turn_streak": session.direct_turn_streak,
        "last_selected_question_id": session.last_selected_question_id,
        "last_retrieval_turn": session.last_retrieval_turn,
    }


def _build_compat_assessment_plan(
    coordination: AssessmentCoordinatorResult,
) -> AssessmentAgentResult:
    """将统一协调结果转换为兼容旧提示词的评测规划载荷。"""

    next_question = coordination.next_assessment_question or NextAssessmentQuestion()
    retrieval_advice = coordination.retrieval_advice or RetrievalAdvice()
    repeat_guard = coordination.repeat_guard or RepeatGuard()
    return AssessmentAgentResult(
        question_id=coordination.current_question_id,
        assessment_goal=coordination.current_question_semantic_focus,
        response_goal=coordination.reply_contract.response_goal,
        should_probe=coordination.should_probe_this_turn,
        retrieval_hint=(
            retrieval_advice.intent
            if retrieval_advice.intent in {ChatIntent.ACTIVE_SEARCH.value, ChatIntent.PASSIVE_SEARCH.value}
            else "none"
        ),
        retrieval_reason=retrieval_advice.reason,
        avoid_repeating_probe=repeat_guard.avoid_repeating_probe,
        next_assessment_question=next_question,
        failure_reason=coordination.failure_reason,
    )


def _build_compat_turn_analysis(
    coordination: AssessmentCoordinatorResult,
) -> TurnAnalysisResult:
    """将统一协调结果转换为兼容旧提示词的回合分析载荷。"""

    retrieval_advice = coordination.retrieval_advice or RetrievalAdvice()
    return TurnAnalysisResult(
        intent=retrieval_advice.intent or ChatIntent.DIRECT.value,
        should_retrieve=retrieval_advice.should_retrieve,
        rewritten_query=retrieval_advice.rewritten_query,
        retrieval_source_preference=retrieval_advice.source_preference,
        retrieval_reason=retrieval_advice.reason,
        reply_contract=coordination.reply_contract or ReplyContract(),
        dynamic_profile_patch=coordination.dynamic_profile_patch or DynamicProfilePatch(),
        assessment_goal=coordination.current_question_semantic_focus,
        confidence=1.0 if not coordination.failure_reason else 0.0,
        used_model_judgement=not bool(coordination.failure_reason),
        failure_reason=coordination.failure_reason,
    )


def _build_assessment_coordinator_trace_output(
    coordination: AssessmentCoordinatorResult,
) -> dict[str, Any]:
    """构建评测协调规划的可展示摘要。"""

    evaluation = coordination.current_turn_evaluation
    next_question = coordination.next_assessment_question
    return {
        "turn_phase": coordination.turn_phase,
        "current_question_id": coordination.current_question_id,
        "current_focus": str(coordination.current_question_semantic_focus or "")[:18],
        "current_answer_choice": evaluation.answer_choice,
        "current_value": evaluation.value,
        "progressed": evaluation.progressed,
        "completion_ratio": evaluation.completion_ratio,
        "stagnation_turns": evaluation.stagnation_turns,
        "should_run_coach_revision": coordination.should_run_coach_revision,
        "next_question_id": coordination.next_question_id,
        "next_question_signal": str(next_question.target_signal or coordination.next_question_signal or "")[:20],
        "failure_reason": str(coordination.failure_reason or evaluation.failure_reason or "")[:24],
    }


def _build_intent_pipeline_trace_events(
    intent_result: IntentPipelineResult,
) -> list[dict[str, Any]]:
    """构建意图检测链的可展示事件。"""

    if not intent_result:
        return []
    events: list[dict[str, Any]] = [
        {
            "tool_name": "intent_classification",
            "args": {},
            "output": {
                "intent": intent_result.intent,
                "should_retrieve": intent_result.should_retrieve,
                "retrieval_mode": intent_result.retrieval_mode,
                "need_detail": intent_result.need_detail,
                "need_comments": intent_result.need_comments,
                "failure_reason": intent_result.failure_reason,
            },
        }
    ]
    if intent_result.rewritten_query:
        events.append(
            {
                "tool_name": "query_rewrite",
                "args": {"intent": intent_result.intent},
                "output": {"query": intent_result.rewritten_query},
            }
        )
    return events


def _build_reply_input_bundle(
    *,
    user_input: str,
    session: ChatSessionState,
    coordination: AssessmentCoordinatorResult | None,
    intent_result: IntentPipelineResult | None,
    retrieval_summary: RetrievalSummary,
    retrieval_notes: list[dict[str, Any]],
) -> ReplyInputBundle:
    """将两条分支结果汇总成统一回复输入。"""

    next_question = (
        coordination.next_assessment_question.model_dump(mode="json")
        if coordination is not None and coordination.next_assessment_question is not None
        else (
            session.next_assessment_question.model_dump(mode="json")
            if session.next_assessment_question is not None
            else {}
        )
    )
    reply_contract = (
        coordination.reply_contract.model_dump(mode="json")
        if coordination is not None
        else {}
    )
    return ReplyInputBundle(
        user_input=user_input,
        turn_phase=(
            coordination.turn_phase
            if coordination is not None
            else ("opening" if session.turn_count <= 1 else "natural_probe")
        ),
        turn_count=session.turn_count,
        completion_ratio=session.completion_ratio,
        assessment_coordination=(
            coordination.model_dump(mode="json") if coordination is not None else {}
        ),
        intent_pipeline=(
            intent_result.model_dump(mode="json") if intent_result is not None else {}
        ),
        retrieval=retrieval_summary.model_dump(mode="json"),
        retrieval_notes=retrieval_notes[:5],
        next_assessment_question=next_question,
        reply_contract=reply_contract,
    )


def _cache_to_models(
    cache: ThreadContextCache,
) -> tuple[
    UserProfileDocument,
    DynamicUserProfile,
    MemorySnapshot,
    LonelinessAssessmentResult | None,
    RecommendationBundle | None,
]:
    """将缓存中的 JSON 快照恢复为领域模型。"""

    profile = UserProfileDocument.model_validate(cache.static_profile)
    dynamic_profile = DynamicUserProfile.model_validate(cache.dynamic_profile)
    memory = MemorySnapshot.model_validate(cache.memory_snapshot)
    latest_assessment = (
        LonelinessAssessmentResult.model_validate(cache.latest_assessment)
        if cache.latest_assessment
        else None
    )
    latest_recommendation = (
        RecommendationBundle.model_validate(cache.latest_recommendation)
        if cache.latest_recommendation
        else None
    )
    return profile, dynamic_profile, memory, latest_assessment, latest_recommendation


def _perform_retrieval(
    *,
    intent_result: IntentPipelineResult,
    session: ChatSessionState,
    settings,
    xhs_service: XhsService,
    force_opening_retrieval: bool = False,
) -> tuple[RetrievalSummary, list[dict[str, Any]], list[dict[str, Any]]]:
    """根据同步分析结果执行检索。"""

    trace_events: list[dict[str, Any]] = []
    retrieval_kind = "opening" if force_opening_retrieval else intent_result.intent
    if not force_opening_retrieval and not intent_result.should_retrieve:
        summary = RetrievalSummary(intent=intent_result.intent, source="none")
        return summary, [], trace_events

    cooldown_remaining = _calculate_retrieval_cooldown_remaining(
        session=session,
        settings=settings,
    )
    if (
        not force_opening_retrieval
        and intent_result.intent != ChatIntent.ACTIVE_SEARCH.value
        and cooldown_remaining > 0
    ):
        summary = RetrievalSummary(
            intent=intent_result.intent,
            rewritten_query=intent_result.rewritten_query,
            source="none",
            degraded_reason=f"retrieval_cooldown:{cooldown_remaining}",
        )
        return summary, [], trace_events

    available, reason = xhs_service.is_available()
    if not available:
        summary = RetrievalSummary(
            intent=intent_result.intent,
            rewritten_query=intent_result.rewritten_query,
            source="fallback",
            degraded_reason=reason,
        )
        return summary, [], trace_events

    notes: list[dict[str, Any]] = []
    summary = RetrievalSummary(
        intent=retrieval_kind,
        rewritten_query=intent_result.rewritten_query,
    )
    use_specific_retrieval = False
    attempted_tool_name = ""
    attempted_args: dict[str, Any] = {}
    try:
        if force_opening_retrieval:
            attempted_tool_name = "opening_retrieval"
            attempted_args = {"require_num": 10, "category": ""}
            feed_result = xhs_service.get_homefeed_recommend(require_num=10)
            notes = list(feed_result.get("notes", []))[:10]
            summary.source = "homefeed"
            summary.category = "opening"
            trace_events.append(
                {
                    "tool_name": attempted_tool_name,
                    "args": attempted_args,
                    "output": {
                        "count": len(notes),
                        "titles": [item.get("title", "") for item in notes[:3]],
                    },
                }
            )
        elif (
            intent_result.intent == ChatIntent.ACTIVE_SEARCH.value
            and intent_result.rewritten_query.strip()
        ):
            attempted_tool_name = "active_content_retrieval"
            attempted_args = {"query": intent_result.rewritten_query, "require_num": 10}
            search_result = xhs_service.search_note(
                intent_result.rewritten_query,
                require_num=10,
            )
            notes = list(search_result.get("notes", []))[:10]
            summary.source = "search"
            trace_events.append(
                {
                    "tool_name": attempted_tool_name,
                    "args": attempted_args,
                    "output": {
                        "count": len(notes),
                        "titles": [item.get("title", "") for item in notes[:3]],
                    },
                }
            )
        else:
            attempted_tool_name = "passive_content_retrieval"
            attempted_args = {"require_num": 10, "category": ""}
            feed_result = xhs_service.get_homefeed_recommend(require_num=10)
            notes = list(feed_result.get("notes", []))[:10]
            summary.source = "homefeed"
            summary.category = "passive"
            trace_events.append(
                {
                    "tool_name": attempted_tool_name,
                    "args": attempted_args,
                    "output": {
                        "count": len(notes),
                        "titles": [item.get("title", "") for item in notes[:3]],
                    },
                }
            )

        if notes and use_specific_retrieval:
            note_url = str(notes[0].get("note_url", "")).strip()
            if note_url:
                detail_result = xhs_service.get_note_info(note_url)
                detail_note = dict(detail_result.get("note", {}))
                notes[0] = {**notes[0], **detail_note}
                summary.used_details = True
                trace_events.append(
                    {
                        "tool_name": "get_xhs_note_info",
                        "args": {"note_url": note_url},
                        "output": {
                            "title": detail_note.get("title", ""),
                            "nickname": detail_note.get("nickname", ""),
                        },
                    }
                )
                if intent_result.intent == ChatIntent.ACTIVE_SEARCH.value:
                    comments_result = xhs_service.get_note_comments(note_url, require_num=5)
                    comments = list(comments_result.get("comments", []))[:5]
                    notes[0]["comments"] = comments
                    summary.used_comments = bool(comments)
                    trace_events.append(
                        {
                            "tool_name": "get_xhs_note_comments",
                            "args": {"note_url": note_url, "require_num": 5},
                            "output": {
                                "count": len(comments),
                                "sample": [item.get("content", "") for item in comments[:2]],
                            },
                        }
                    )
    except Exception as exc:  # pragma: no cover
        summary.source = "fallback"
        summary.degraded_reason = str(exc)
        if attempted_tool_name:
            trace_events.append(
                {
                    "tool_name": attempted_tool_name,
                    "args": attempted_args,
                    "output": {
                        "count": 0,
                        "titles": [],
                        "error": str(exc),
                    },
                }
            )
        trace_events.append(
            {
                "tool_name": "retrieval_decision",
                "args": {
                    "intent": retrieval_kind,
                    "query": intent_result.rewritten_query,
                },
                "output": {
                    "action": "fallback",
                    "reason": str(exc),
                },
            }
        )
        return summary, [], trace_events

    summary.note_count = len(notes)
    summary.note_titles = [item.get("title", "") for item in notes[:3]]
    trace_events.append(
        {
            "tool_name": "retrieval_decision",
            "args": {
                "intent": retrieval_kind,
                "query": intent_result.rewritten_query,
            },
            "output": {
                "action": "use_results" if notes else "fallback",
                "note_count": len(notes),
                "enough_for_reply": len(notes) >= 3,
                "reason": intent_result.retrieval_summary,
            },
        }
    )
    return summary, notes, trace_events


def _message_record_from_message(message: BaseMessage) -> ConversationMessageRecord:
    """将 LangChain 消息转换为项目内部的对话记录。"""

    metadata: dict[str, Any] = {}
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        metadata["tool_calls"] = message.tool_calls
    if isinstance(message, ToolMessage):
        metadata["tool_call_id"] = message.tool_call_id
    role = "user"
    if isinstance(message, ToolMessage):
        role = "tool"
    elif isinstance(message, AIMessage):
        role = "assistant"
    return ConversationMessageRecord(
        role=role,
        content=_message_text(message),
        timestamp=utc_now_iso(),
        name=getattr(message, "name", None),
        metadata=metadata,
    )


def _persist_session_job_status(
    *,
    session_repository: ChatSessionRepository,
    session: ChatSessionState,
    job_id: str,
    status: str,
    summary: str = "",
    error: str = "",
) -> ChatSessionState:
    """更新异步任务状态并持久化会话。"""

    updated_jobs = []
    for job in session.pending_async_jobs:
        if job.job_id == job_id:
            updated_jobs.append(
                job.model_copy(
                    update={
                        "status": status,
                        "summary": summary,
                        "error": error,
                        "updated_at": utc_now_iso(),
                    }
                )
            )
        else:
            updated_jobs.append(job)
    updated_session = session.model_copy(
        update={
            "pending_async_jobs": updated_jobs,
            "updated_at": utc_now_iso(),
        }
    )
    session_repository.save_session(updated_session)
    return updated_session


def _build_cached_context_payload(cache: ThreadContextCache) -> dict[str, Any]:
    """构建传给主聊天 Agent 的缓存上下文载荷。"""

    return {
        "profile": cache.static_profile,
        "dynamic_profile": cache.dynamic_profile,
        "memory": cache.memory_snapshot,
        "latest_assessment": cache.latest_assessment,
        "latest_report": cache.latest_report,
        "latest_recommendation": cache.latest_recommendation,
    }


def _calculate_retrieval_cooldown_remaining(
    *,
    session: ChatSessionState,
    settings,
) -> int:
    """计算当前线程还剩多少检索冷却轮次。"""

    if session.last_retrieval_turn is None or settings.retrieval_cooldown_turns <= 0:
        return 0
    elapsed_turns = max(session.turn_count - session.last_retrieval_turn, 0)
    return max(settings.retrieval_cooldown_turns - elapsed_turns, 0)


def _advance_direct_turn_streak(
    *,
    previous_streak: int,
    intent_result: IntentPipelineResult | None,
) -> int:
    """根据当前轮意图结果更新连续 direct 计数。"""

    if intent_result is None:
        return previous_streak
    if intent_result.intent == ChatIntent.DIRECT.value:
        return previous_streak + 1
    return 0


def _run_post_turn_async_update(
    *,
    session_repository: ChatSessionRepository,
    conversation_repository: ConversationRepository,
    dynamic_profile_repository: DynamicProfileRepository,
    memory_repository: MemoryRepository,
    profile_repository: UserProfileRepository,
    session: ChatSessionState,
    dynamic_patch: DynamicProfilePatch,
    current_turn_messages: list[BaseMessage],
    job_id: str,
) -> tuple[ChatSessionState, list[dict[str, Any]]]:
    """执行回复后的异步档案、记忆与历史写回。"""

    working_session = _persist_session_job_status(
        session_repository=session_repository,
        session=session,
        job_id=job_id,
        status="running",
        summary="开始异步后处理。",
    )
    if working_session.cache is None:
        working_session = hydrate_session_cache(
            session=working_session,
            profile_repository=profile_repository,
            dynamic_profile_repository=dynamic_profile_repository,
            memory_repository=memory_repository,
            loneliness_repository=loneliness_repository,
            report_repository=report_repository,
            recommendation_repository=recommendation_repository,
            force_reload=True,
        )

    profile, dynamic_profile, memory, _, _ = _cache_to_models(working_session.cache)
    trace_events: list[dict[str, Any]] = []

    records = [_message_record_from_message(message) for message in current_turn_messages]
    if records:
        conversation_repository.append_messages(
            working_session.user_id,
            working_session.thread_id,
            records,
        )
        trace_events.append(
            {
                "tool_name": "conversation_persist",
                "args": {"thread_id": working_session.thread_id},
                "output": {"record_count": len(records)},
            }
        )

    if dynamic_patch.should_update:
        updated_dynamic_profile = apply_dynamic_profile_patch(
            user_id=working_session.user_id,
            patch=dynamic_patch,
            dynamic_profile_repository=dynamic_profile_repository,
            latest_assessment_id=working_session.latest_assessment_id,
            latest_report_id=working_session.latest_report_id,
        )
        updated_memory = apply_memory_patch(
            user_id=working_session.user_id,
            patch=dynamic_patch,
            memory_repository=memory_repository,
        )
        trace_events.append(
            {
                "tool_name": "dynamic_profile_post_update",
                "args": {"user_id": working_session.user_id},
                "output": {
                    "summary": dynamic_patch.summary,
                    "recent_topics": dynamic_patch.recent_topics,
                    "support_needs": dynamic_patch.support_needs,
                },
            }
        )
        trace_events.append(
            {
                "tool_name": "memory_post_update",
                "args": {"user_id": working_session.user_id},
                "output": {
                    "memory_summary": dynamic_patch.memory_summary,
                    "memory_facts": dynamic_patch.memory_facts,
                },
            }
        )
    else:
        updated_dynamic_profile = dynamic_profile
        updated_memory = memory

    refreshed_cache = ThreadContextCache(
        static_profile=profile.model_dump(mode="json"),
        dynamic_profile=updated_dynamic_profile.model_dump(mode="json"),
        memory_snapshot=updated_memory.model_dump(mode="json"),
        latest_assessment=working_session.cache.latest_assessment,
        latest_report=working_session.cache.latest_report,
        latest_recommendation=working_session.cache.latest_recommendation,
        next_assessment_question=working_session.next_assessment_question,
        last_assessment_coordination=working_session.last_assessment_coordination,
        last_assessment_plan=working_session.last_assessment_plan,
        last_analysis_result=working_session.last_analysis_result,
        last_async_trace=trace_events,
        dirty_flags={},
        last_loaded_at=working_session.cache.last_loaded_at if working_session.cache else utc_now_iso(),
        last_synced_at=utc_now_iso(),
    )
    working_session = sync_session_cache(
        session=working_session.model_copy(
            update={
                "last_async_trace": trace_events,
            }
        ),
        cache=refreshed_cache,
    )
    working_session = _persist_session_job_status(
        session_repository=session_repository,
        session=working_session,
        job_id=job_id,
        status="completed",
        summary="异步后处理完成。",
    )
    return working_session, trace_events


def _run_chat_turn(state: StudioGraphState) -> dict[str, Any]:
    """执行一轮 Studio Chat 对话并返回追加消息与状态。"""

    input_messages = _coerce_messages(list(state.get("messages", [])))
    user_input = _extract_latest_user_message(input_messages)
    if not user_input.strip():
        return {
            "messages": [],
            "artifacts": dict(state.get("artifacts", {})),
            "state": dict(state.get("state", {})),
            "tool_trace": [],
        }

    settings = get_settings()
    runtime_config = get_config()
    runtime_configurable = dict(runtime_config.get("configurable", {}))
    explicit_user_id, thread_id = _resolve_runtime_identifiers(state)
    injected_model = runtime_configurable.get("model")
    effective_model = injected_model or build_chat_model(settings)
    inline_async = should_run_inline(runtime_configurable)

    profile_repository = UserProfileRepository()
    session_repository = ChatSessionRepository()
    conversation_repository = ConversationRepository()
    dynamic_profile_repository = DynamicProfileRepository()
    memory_repository = MemoryRepository()
    loneliness_repository = LonelinessRepository()
    report_repository = ReportRepository()
    recommendation_repository = RecommendationRepository()
    xhs_service = XhsService()

    session, new_thread = resolve_or_create_session(
        thread_id=thread_id,
        explicit_user_id=explicit_user_id,
        session_repository=session_repository,
        profile_repository=profile_repository,
    )
    cache_missing = (
        session.cache is None
        or not session.cache.static_profile
        or not session.cache.dynamic_profile
        or not session.cache.memory_snapshot
    )
    session = hydrate_session_cache(
        session=session,
        profile_repository=profile_repository,
        dynamic_profile_repository=dynamic_profile_repository,
        memory_repository=memory_repository,
        loneliness_repository=loneliness_repository,
        report_repository=report_repository,
        recommendation_repository=recommendation_repository,
        force_reload=False,
    )
    previous_async_trace = list(session.last_async_trace)
    if previous_async_trace:
        cleared_cache = session.cache.model_copy(update={"last_async_trace": []}) if session.cache else None
        session = session.model_copy(
            update={"last_async_trace": [], "cache": cleared_cache}
        )

    profile, dynamic_profile, memory, _, _ = _cache_to_models(session.cache)

    logger.info(
        "turn started: thread_id={} user_id={} turn_count={} new_thread={} user_input={}",
        session.thread_id,
        session.user_id,
        session.turn_count + 1,
        new_thread,
        user_input[:120],
    )

    session = session.model_copy(
        update={"turn_count": session.turn_count + 1, "updated_at": utc_now_iso()}
    )
    retrieval_cooldown_remaining = _calculate_retrieval_cooldown_remaining(
        session=session,
        settings=settings,
    )

    wrapper_trace: list[dict[str, Any]] = list(previous_async_trace)
    if cache_missing or new_thread:
        wrapper_trace.extend(
            [
                {
                    "tool_name": "get_user_profile",
                    "args": {"user_id": session.user_id},
                    "output": profile.model_dump(mode="json"),
                },
                {
                    "tool_name": "get_dynamic_profile",
                    "args": {"user_id": session.user_id},
                    "output": dynamic_profile.model_dump(mode="json"),
                },
            ]
        )

    coordination = coordinate_assessment_turn(
        model=effective_model,
        user_input=user_input,
        messages=input_messages,
        profile=profile,
        dynamic_profile=session.cache.dynamic_profile,
        memory_snapshot=session.cache.memory_snapshot,
        session=session,
        retrieval_cooldown_remaining=retrieval_cooldown_remaining,
    )
    session, applied_post_update = apply_assessment_post_update(
        session=session,
        post_update=coordination.current_turn_evaluation,
    )
    coordination = coordination.model_copy(
        update={
            "current_turn_evaluation": applied_post_update,
            "next_question_id": (
                applied_post_update.next_assessment_question.question_id
                if applied_post_update.next_assessment_question.question_id
                else coordination.next_question_id
            ),
            "next_question_signal": (
                applied_post_update.next_assessment_question.target_signal
                if applied_post_update.next_assessment_question.question_id
                else coordination.next_question_signal
            ),
            "next_assessment_question": (
                applied_post_update.next_assessment_question
                if applied_post_update.next_assessment_question.question_id
                else coordination.next_assessment_question
            ),
        }
    )
    completion_result = None
    if session.turn_count >= settings.assessment_max_turns and not session.is_completed():
        session, final_sweep = resolve_remaining_questions_from_history(
            model=effective_model,
            messages=_filter_agent_history(input_messages),
            session=session,
        )
        if final_sweep and (
            final_sweep.get("resolved_count")
            or final_sweep.get("failure_reason")
        ):
            logger.info(
                "completion sweep: thread_id={} user_id={} resolved_count={} failure_reason={}",
                session.thread_id,
                session.user_id,
                final_sweep.get("resolved_count", 0),
                final_sweep.get("failure_reason", ""),
            )
    session, completion_result = complete_assessment_if_needed(
        session=session,
        profile=profile,
        loneliness_repository=loneliness_repository,
        report_repository=report_repository,
        max_turns=settings.assessment_max_turns,
    )
    if completion_result is not None:
        coordination = coordination.model_copy(
            update={
                "turn_phase": "natural_probe",
                "should_probe_this_turn": False,
                "should_run_coach_revision": False,
                "stagnation_window": session.stagnation_turns,
                "coach_trigger_reason": "",
                "current_turn_evaluation": coordination.current_turn_evaluation.model_copy(
                    update={
                        "forced_completion": bool(completion_result.get("forced_completion")),
                        "completion_result": completion_result,
                    }
                ),
                "next_question_id": None,
                "next_question_signal": "",
                "next_assessment_question": NextAssessmentQuestion(),
                "reply_contract": coordination.reply_contract.model_copy(
                    update={
                        "response_goal": "自然收尾，给出基于当前对话的简要观察和支持建议。",
                        "must_include_probe": False,
                        "must_weave_assessment_theme": False,
                        "probe_target_signal": "",
                        "probe_bridge": "",
                        "question_budget": 0,
                        "max_questions": 0,
                    }
                ),
            }
        )
    analysis = _build_compat_turn_analysis(coordination)
    assessment_plan = _build_compat_assessment_plan(coordination)
    session = session.model_copy(
        update={
            "last_assessment_coordination": coordination,
            "last_assessment_plan": assessment_plan,
            "last_analysis_result": analysis,
            "next_assessment_question": (
                coordination.next_assessment_question
                if coordination.next_assessment_question.question_id
                else session.next_assessment_question
            ),
        }
    )
    wrapper_trace.append(
        {
            "tool_name": "assessment_coordinator",
            "args": {"turn_count": session.turn_count},
            "output": _build_assessment_coordinator_trace_output(coordination),
        }
    )
    if completion_result is not None:
        wrapper_trace.append(
            {
                "tool_name": "save_loneliness_result",
                "args": {
                    "user_id": session.user_id,
                    "thread_id": session.thread_id,
                },
                "output": completion_result["assessment_result"],
            }
        )
        wrapper_trace.append(
            {
                "tool_name": "generate_loneliness_report",
                "args": {
                    "assessment_id": completion_result["assessment_result"]["assessment_id"],
                },
                "output": completion_result["report"],
            }
        )
    wrapper_trace.append(
        {
            "tool_name": "turn_analysis",
            "args": {"turn_count": session.turn_count},
            "output": {
                "intent": analysis.intent,
                "should_retrieve": analysis.should_retrieve,
                "rewritten_query": analysis.rewritten_query,
                "used_model_judgement": analysis.used_model_judgement,
                "confidence": analysis.confidence,
                "failure_reason": analysis.failure_reason,
            },
        }
    )
    wrapper_trace.append(
        {
            "tool_name": "intent_classification",
            "args": {"user_input": user_input},
            "output": {"intent": analysis.intent},
        }
    )
    wrapper_trace.append(
        {
            "tool_name": "query_rewrite",
            "args": {"intent": analysis.intent, "user_input": user_input},
            "output": {"query": analysis.rewritten_query},
        }
    )

    retrieval_summary, retrieval_notes, retrieval_trace = _perform_retrieval(
        analysis=analysis,
        session=session,
        settings=settings,
        xhs_service=xhs_service,
        force_opening_retrieval=not session.first_turn_retrieval_completed,
    )
    wrapper_trace.extend(retrieval_trace)

    updated_cache = session.cache.model_copy(
        update={
            "latest_assessment": (
                completion_result["assessment_result"]
                if completion_result is not None
                else session.cache.latest_assessment
            ),
            "latest_report": (
                completion_result["report"]
                if completion_result is not None
                else session.cache.latest_report
            ),
            "next_assessment_question": session.next_assessment_question,
            "last_assessment_coordination": coordination,
            "last_assessment_plan": assessment_plan,
            "last_analysis_result": analysis,
            "last_async_trace": [],
        }
    )
    session = sync_session_cache(
        session=session.model_copy(
            update={
                "current_intent": analysis.intent,
                "last_query": analysis.rewritten_query,
                "last_retrieval_turn": (
                    session.turn_count
                    if retrieval_summary.source in {"search", "homefeed"}
                    else session.last_retrieval_turn
                ),
                "latest_retrieval": retrieval_summary,
                "first_turn_retrieval_completed": True,
                "last_assessment_coordination": coordination,
                "last_assessment_plan": assessment_plan,
                "last_analysis_result": analysis,
            }
        ),
        cache=updated_cache,
    )
    session_repository.save_session(session)

    turn_context = {
        "user_id": session.user_id,
        "thread_id": session.thread_id,
        "latest_user_input": user_input,
        "assessment_coordination": coordination.model_dump(mode="json"),
        "analysis": analysis.model_dump(mode="json"),
        "reply_contract": analysis.reply_contract.model_dump(mode="json"),
        "retrieval": retrieval_summary.model_dump(mode="json"),
        "retrieval_notes": retrieval_notes[:5],
        "next_assessment_question": (
            session.next_assessment_question.model_dump(mode="json")
            if session.next_assessment_question
            else {}
        ),
        "completion_result": completion_result,
        "session": _build_turn_context_session_payload(session),
        "cached_context": _build_cached_context_payload(session.cache),
    }

    agent = create_chat_agent(
        {
            "user_id": session.user_id,
            "thread_id": session.thread_id,
            "turn_context": turn_context,
        },
        model=effective_model,
    )
    agent_input_messages = _filter_agent_history(input_messages)
    agent_result = agent.invoke(
        {"messages": agent_input_messages},
        config=_build_agent_run_config(
            user_id=session.user_id,
            thread_id=session.thread_id,
            turn_context=turn_context,
        ),
    )
    agent_messages = list(agent_result.get("messages", []))
    agent_new_messages = (
        agent_messages[len(agent_input_messages):]
        if len(agent_messages) >= len(agent_input_messages)
        else agent_messages
    )

    agent_messages, agent_new_messages = _postprocess_agent_reply(
        model=effective_model,
        user_input=user_input,
        input_messages=input_messages,
        agent_messages=agent_messages,
        agent_new_messages=agent_new_messages,
        coordination=coordination,
        retrieval_notes=retrieval_notes,
        turn_count=session.turn_count,
        completion_ratio=session.completion_ratio,
        wrapper_trace=wrapper_trace,
    )

    current_turn_messages = [input_messages[-1]] + agent_new_messages
    assistant_reply = _extract_latest_assistant_message(current_turn_messages)
    job_record = AsyncJobRecord(
        job_id=f"job-{uuid.uuid4().hex[:10]}",
        job_type="post_turn_async",
        status="queued",
        created_at=utc_now_iso(),
        updated_at=utc_now_iso(),
        summary="等待异步后处理。",
    )
    session = session.model_copy(
        update={"pending_async_jobs": session.pending_async_jobs + [job_record]}
    )
    session_repository.save_session(session)

    if inline_async:
        session, async_trace = _run_post_turn_async_update(
            session_repository=session_repository,
            conversation_repository=conversation_repository,
            dynamic_profile_repository=dynamic_profile_repository,
            memory_repository=memory_repository,
            profile_repository=profile_repository,
            session=session,
            dynamic_patch=coordination.dynamic_profile_patch,
            current_turn_messages=current_turn_messages,
            job_id=job_record.job_id,
        )
        wrapper_trace.extend(async_trace)
    else:
        def _job_runner() -> None:
            _run_post_turn_async_update(
                session_repository=session_repository,
                conversation_repository=conversation_repository,
                dynamic_profile_repository=dynamic_profile_repository,
                memory_repository=memory_repository,
                profile_repository=profile_repository,
                session=session,
                dynamic_patch=coordination.dynamic_profile_patch,
                current_turn_messages=current_turn_messages,
                job_id=job_record.job_id,
            )

        run_or_submit(
            task_name=f"post_turn:{session.thread_id}:{job_record.job_id}",
            fn=_job_runner,
            inline=False,
        )

    wrapper_trace.append(
        {
            "tool_name": "async_postprocess_scheduled",
            "args": {"job_id": job_record.job_id, "inline": inline_async},
            "output": {"status": "completed_inline" if inline_async else "queued"},
        }
    )

    synthetic_messages = _build_tool_call_messages(wrapper_trace)
    actual_tool_trace = _build_tool_trace(agent_messages)
    artifacts = dict(agent_result.get("artifacts", {}))
    artifacts.update(
        {
            "session": session.model_dump(mode="json"),
            "profile": profile.model_dump(mode="json"),
            "assessment_coordination": coordination.model_dump(mode="json"),
            "analysis": analysis.model_dump(mode="json"),
            "assessment_plan": assessment_plan.model_dump(mode="json"),
            "reply_contract": analysis.reply_contract.model_dump(mode="json"),
            "retrieval_notes": retrieval_notes,
            "next_assessment_question": (
                session.next_assessment_question.model_dump(mode="json")
                if session.next_assessment_question
                else {}
            ),
            "completion_result": completion_result,
        }
    )
    public_state = _build_public_state(
        session_payload=session.model_dump(mode="json"),
        retrieval_payload=retrieval_summary.model_dump(mode="json"),
        new_thread=new_thread,
        completion_result=completion_result,
    )
    merged_state = dict(agent_result.get("state", {}))
    merged_state.update(public_state)
    merged_tool_trace = wrapper_trace + actual_tool_trace

    logger.info(
        "turn finished: thread_id={} user_id={} intent={} completion_ratio={} pending_async_jobs={} tool_trace_count={}",
        session.thread_id,
        session.user_id,
        analysis.intent,
        session.completion_ratio,
        len(session.pending_async_jobs),
        len(merged_tool_trace),
    )

    return {
        "messages": synthetic_messages + agent_new_messages,
        "artifacts": artifacts,
        "state": merged_state,
        "tool_trace": merged_tool_trace,
    }


def _aggregate_synthetic_trace(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按新的主链路顺序整理 Studio 可见步骤。"""

    aggregated: list[dict[str, Any]] = []
    for tool_name in ("get_user_profile", "get_dynamic_profile"):
        event = _find_latest_event(events, {tool_name})
        if event is not None:
            aggregated.append(event)

    for tool_name in (
        "opening_retrieval",
        "assessment_coordinator",
        "intent_classification",
        "query_rewrite",
        "active_content_retrieval",
        "passive_content_retrieval",
        "get_xhs_note_info",
        "get_xhs_note_comments",
        "coach_reply_revision",
        "dynamic_profile_post_update",
        "conversation_persist",
        "save_loneliness_result",
        "generate_loneliness_report",
    ):
        event = _find_latest_event(events, {tool_name})
        if event is not None:
            aggregated.append(event)
    return aggregated


def _perform_retrieval(
    *,
    intent_result: IntentPipelineResult,
    session: ChatSessionState,
    settings,
    xhs_service: XhsService,
    force_opening_retrieval: bool = False,
) -> tuple[RetrievalSummary, list[dict[str, Any]], list[dict[str, Any]]]:
    """根据意图检测链结果执行检索。"""

    trace_events: list[dict[str, Any]] = []
    retrieval_kind = "opening" if force_opening_retrieval else intent_result.intent
    if not force_opening_retrieval and not intent_result.should_retrieve:
        return RetrievalSummary(intent=intent_result.intent, source="none"), [], trace_events

    cooldown_remaining = _calculate_retrieval_cooldown_remaining(
        session=session,
        settings=settings,
    )
    if (
        not force_opening_retrieval
        and intent_result.intent != ChatIntent.ACTIVE_SEARCH.value
        and cooldown_remaining > 0
    ):
        trace_events.append(
            {
                "tool_name": "retrieval_skipped",
                "args": {"intent": intent_result.intent},
                "output": {"reason": f"cooldown_remaining:{cooldown_remaining}"},
            }
        )
        return (
            RetrievalSummary(
                intent=intent_result.intent,
                rewritten_query=intent_result.rewritten_query,
                source="none",
                degraded_reason=f"retrieval_cooldown:{cooldown_remaining}",
            ),
            [],
            trace_events,
        )

    available, reason = xhs_service.is_available()
    if not available:
        trace_events.append(
            {
                "tool_name": "retrieval_skipped",
                "args": {"intent": intent_result.intent},
                "output": {"reason": reason},
            }
        )
        return (
            RetrievalSummary(
                intent=intent_result.intent,
                rewritten_query=intent_result.rewritten_query,
                source="fallback",
                degraded_reason=reason,
            ),
            [],
            trace_events,
        )

    notes: list[dict[str, Any]] = []
    summary = RetrievalSummary(
        intent=retrieval_kind,
        rewritten_query=intent_result.rewritten_query,
    )
    attempted_tool_name = ""
    attempted_args: dict[str, Any] = {}

    def _append_degraded_reason(reason: str) -> None:
        cleaned_reason = str(reason or "").strip()
        if not cleaned_reason:
            return
        if not summary.degraded_reason:
            summary.degraded_reason = cleaned_reason
            return
        existing_reasons = summary.degraded_reason.split(" | ")
        if cleaned_reason not in existing_reasons:
            summary.degraded_reason = f"{summary.degraded_reason} | {cleaned_reason}"

    try:
        if force_opening_retrieval:
            attempted_tool_name = "opening_retrieval"
            attempted_args = {"require_num": 10, "category": ""}
            feed_result = xhs_service.get_homefeed_recommend(require_num=10)
            notes = list(feed_result.get("notes", []))[:10]
            summary.source = "homefeed"
            summary.category = "opening"
        elif intent_result.intent == ChatIntent.ACTIVE_SEARCH.value and intent_result.rewritten_query.strip():
            attempted_tool_name = "active_content_retrieval"
            attempted_args = {"query": intent_result.rewritten_query, "require_num": 10}
            search_result = xhs_service.search_note(
                intent_result.rewritten_query,
                require_num=10,
            )
            notes = list(search_result.get("notes", []))[:10]
            summary.source = "search"
        elif intent_result.intent == ChatIntent.PASSIVE_SEARCH.value and intent_result.rewritten_query.strip():
            attempted_tool_name = "passive_content_retrieval"
            attempted_args = {"query": intent_result.rewritten_query, "require_num": 10}
            search_result = xhs_service.search_note(
                intent_result.rewritten_query,
                require_num=10,
            )
            notes = list(search_result.get("notes", []))[:10]
            summary.source = "search"
            summary.category = "passive"
        else:
            attempted_tool_name = "passive_content_retrieval"
            attempted_args = {"require_num": 10, "category": ""}
            feed_result = xhs_service.get_homefeed_recommend(require_num=10)
            notes = list(feed_result.get("notes", []))[:10]
            summary.source = "homefeed"
            summary.category = "passive"

        trace_events.append(
            {
                "tool_name": attempted_tool_name,
                "args": attempted_args,
                "output": {
                    "count": len(notes),
                    "titles": [item.get("title", "") for item in notes[:3]],
                },
            }
        )
    except Exception as exc:  # pragma: no cover
        summary.source = "fallback"
        summary.degraded_reason = str(exc)
        if attempted_tool_name:
            trace_events.append(
                {
                    "tool_name": attempted_tool_name,
                    "args": attempted_args,
                    "output": {"count": 0, "titles": [], "error": str(exc)},
                }
            )
        return summary, [], trace_events

    summary.note_count = len(notes)
    summary.note_titles = [item.get("title", "") for item in notes[:3]]
    drilldown_url = ""
    for item in notes:
        if not isinstance(item, dict):
            continue
        drilldown_url = str(item.get("note_url") or item.get("url") or "").strip()
        if drilldown_url:
            break

    if not force_opening_retrieval and intent_result.need_detail:
        detail_result = (
            xhs_service.get_note_info(drilldown_url)
            if drilldown_url
            else {"success": False, "message": "note_url_missing", "note": {}}
        )
        if detail_result.get("success"):
            summary.used_details = True
            if notes and isinstance(notes[0], dict):
                notes[0] = dict(notes[0])
                notes[0]["detail"] = detail_result.get("note", {})
            trace_events.append(
                {
                    "tool_name": "get_xhs_note_info",
                    "args": {"url": drilldown_url},
                    "output": {
                        "success": True,
                        "title": detail_result.get("note", {}).get("title", ""),
                    },
                }
            )
        else:
            error_message = str(detail_result.get("message", "detail_unavailable"))
            _append_degraded_reason(error_message)
            trace_events.append(
                {
                    "tool_name": "get_xhs_note_info",
                    "args": {"url": drilldown_url},
                    "output": {"success": False, "error": error_message},
                }
            )

    if not force_opening_retrieval and intent_result.need_comments:
        comments_result = (
            xhs_service.get_note_comments(drilldown_url, require_num=5)
            if drilldown_url
            else {"success": False, "message": "note_url_missing", "comments": []}
        )
        if comments_result.get("success"):
            summary.used_comments = True
            if notes and isinstance(notes[0], dict):
                notes[0] = dict(notes[0])
                notes[0]["comments"] = comments_result.get("comments", [])
            trace_events.append(
                {
                    "tool_name": "get_xhs_note_comments",
                    "args": {"url": drilldown_url, "require_num": 5},
                    "output": {
                        "success": True,
                        "count": len(comments_result.get("comments", [])),
                    },
                }
            )
        else:
            error_message = str(comments_result.get("message", "comments_unavailable"))
            _append_degraded_reason(error_message)
            trace_events.append(
                {
                    "tool_name": "get_xhs_note_comments",
                    "args": {"url": drilldown_url, "require_num": 5},
                    "output": {"success": False, "error": error_message},
                }
            )

    return summary, notes, trace_events


def _run_chat_turn(state: StudioGraphState) -> dict[str, Any]:
    """按重整后的顺序执行一轮 Studio Chat 对话。"""

    input_messages = _coerce_messages(list(state.get("messages", [])))
    user_input = _extract_latest_user_message(input_messages)
    if not user_input.strip():
        return {
            "messages": [],
            "artifacts": dict(state.get("artifacts", {})),
            "state": dict(state.get("state", {})),
            "tool_trace": [],
        }

    settings = get_settings()
    runtime_configurable = dict(get_config().get("configurable", {}))
    explicit_user_id, thread_id = _resolve_runtime_identifiers(state)
    injected_model = runtime_configurable.get("model")
    effective_model = injected_model or build_chat_model(settings)
    inline_async = should_run_inline(runtime_configurable)

    profile_repository = UserProfileRepository()
    session_repository = ChatSessionRepository()
    conversation_repository = ConversationRepository()
    dynamic_profile_repository = DynamicProfileRepository()
    memory_repository = MemoryRepository()
    loneliness_repository = LonelinessRepository()
    report_repository = ReportRepository()
    recommendation_repository = RecommendationRepository()
    xhs_service = XhsService()

    session, new_thread = resolve_or_create_session(
        thread_id=thread_id,
        explicit_user_id=explicit_user_id,
        session_repository=session_repository,
        profile_repository=profile_repository,
    )
    cache_missing = (
        session.cache is None
        or not session.cache.static_profile
        or not session.cache.dynamic_profile
        or not session.cache.memory_snapshot
    )
    session = hydrate_session_cache(
        session=session,
        profile_repository=profile_repository,
        dynamic_profile_repository=dynamic_profile_repository,
        memory_repository=memory_repository,
        loneliness_repository=loneliness_repository,
        report_repository=report_repository,
        recommendation_repository=recommendation_repository,
        force_reload=False,
    )
    previous_async_trace = list(session.last_async_trace)
    if previous_async_trace:
        cleared_cache = session.cache.model_copy(update={"last_async_trace": []}) if session.cache else None
        session = session.model_copy(update={"last_async_trace": [], "cache": cleared_cache})

    profile, dynamic_profile, memory, _, _ = _cache_to_models(session.cache)
    session = session.model_copy(update={"turn_count": session.turn_count + 1, "updated_at": utc_now_iso()})
    retrieval_cooldown_remaining = _calculate_retrieval_cooldown_remaining(
        session=session,
        settings=settings,
    )

    wrapper_trace: list[dict[str, Any]] = list(previous_async_trace)
    if cache_missing or new_thread:
        wrapper_trace.extend(
            [
                {"tool_name": "get_user_profile", "args": {"user_id": session.user_id}, "output": profile.model_dump(mode="json")},
                {"tool_name": "get_dynamic_profile", "args": {"user_id": session.user_id}, "output": dynamic_profile.model_dump(mode="json")},
            ]
        )

    is_opening_turn = not session.first_turn_retrieval_completed
    coordination: AssessmentCoordinatorResult | None = None
    assessment_plan: AssessmentAgentResult | None = None
    intent_result: IntentPipelineResult | None = None
    completion_result: dict[str, Any] | None = None

    if is_opening_turn:
        retrieval_summary, retrieval_notes, retrieval_trace = _perform_retrieval(
            intent_result=IntentPipelineResult(
                intent=ChatIntent.PASSIVE_SEARCH.value,
                rewritten_query="",
                should_retrieve=True,
                retrieval_mode="opening",
                retrieval_source_preference="homefeed",
                retrieval_summary="开场检索",
            ),
            session=session,
            settings=settings,
            xhs_service=xhs_service,
            force_opening_retrieval=True,
        )
        wrapper_trace.extend(retrieval_trace)
    else:
        if injected_model is None:
            with ThreadPoolExecutor(max_workers=2) as executor:
                coordination_future = executor.submit(
                    coordinate_assessment_turn,
                    model=build_chat_model(settings),
                    user_input=user_input,
                    messages=input_messages,
                    profile=profile,
                    dynamic_profile=session.cache.dynamic_profile,
                    memory_snapshot=session.cache.memory_snapshot,
                    session=session,
                    retrieval_cooldown_remaining=retrieval_cooldown_remaining,
                )
                intent_future = executor.submit(
                    run_intent_pipeline,
                    model=build_chat_model(settings),
                    user_input=user_input,
                    messages=input_messages,
                    profile=profile,
                    dynamic_profile=session.cache.dynamic_profile,
                    memory_snapshot=session.cache.memory_snapshot,
                    session=session,
                    retrieval_cooldown_remaining=retrieval_cooldown_remaining,
                )
                coordination = coordination_future.result()
                intent_result = intent_future.result()
        else:
            coordination = coordinate_assessment_turn(
                model=effective_model,
                user_input=user_input,
                messages=input_messages,
                profile=profile,
                dynamic_profile=session.cache.dynamic_profile,
                memory_snapshot=session.cache.memory_snapshot,
                session=session,
                retrieval_cooldown_remaining=retrieval_cooldown_remaining,
            )
            intent_result = run_intent_pipeline(
                model=effective_model,
                user_input=user_input,
                messages=input_messages,
                profile=profile,
                dynamic_profile=session.cache.dynamic_profile,
                memory_snapshot=session.cache.memory_snapshot,
                session=session,
                retrieval_cooldown_remaining=retrieval_cooldown_remaining,
            )

        session, applied_post_update = apply_assessment_post_update(
            session=session,
            post_update=coordination.current_turn_evaluation,
        )
        effective_next_question = session.next_assessment_question or NextAssessmentQuestion()
        coordination = coordination.model_copy(
            update={
                "current_turn_evaluation": applied_post_update,
                "next_question_id": effective_next_question.question_id,
                "next_question_signal": effective_next_question.target_signal,
                "next_assessment_question": effective_next_question,
            }
        )
        if session.turn_count >= settings.assessment_max_turns and not session.is_completed():
            session, final_sweep = resolve_remaining_questions_from_history(
                model=effective_model,
                messages=_filter_agent_history(input_messages),
                session=session,
            )
            if final_sweep and (
                final_sweep.get("resolved_count")
                or final_sweep.get("failure_reason")
            ):
                logger.info(
                    "completion sweep: thread_id={} user_id={} resolved_count={} failure_reason={}",
                    session.thread_id,
                    session.user_id,
                    final_sweep.get("resolved_count", 0),
                    final_sweep.get("failure_reason", ""),
                )
        session, completion_result = complete_assessment_if_needed(
            session=session,
            profile=profile,
            loneliness_repository=loneliness_repository,
            report_repository=report_repository,
            max_turns=settings.assessment_max_turns,
        )
        assessment_plan = _build_compat_assessment_plan(coordination)
        session = session.model_copy(
            update={
                "last_assessment_coordination": coordination,
                "last_assessment_plan": assessment_plan,
                "next_assessment_question": (
                    coordination.next_assessment_question
                    if coordination.next_assessment_question.question_id
                    else session.next_assessment_question
                ),
            }
        )
        wrapper_trace.append(
            {
                "tool_name": "assessment_coordinator",
                "args": {"turn_count": session.turn_count},
                "output": _build_assessment_coordinator_trace_output(coordination),
            }
        )
        wrapper_trace.extend(_build_intent_pipeline_trace_events(intent_result))
        retrieval_summary, retrieval_notes, retrieval_trace = _perform_retrieval(
            intent_result=intent_result,
            session=session,
            settings=settings,
            xhs_service=xhs_service,
            force_opening_retrieval=False,
        )
        wrapper_trace.extend(retrieval_trace)

    if completion_result is not None:
        wrapper_trace.append(
            {
                "tool_name": "save_loneliness_result",
                "args": {"user_id": session.user_id, "thread_id": session.thread_id},
                "output": completion_result["assessment_result"],
            }
        )
        wrapper_trace.append(
            {
                "tool_name": "generate_loneliness_report",
                "args": {"assessment_id": completion_result["assessment_result"]["assessment_id"]},
                "output": completion_result["report"],
            }
        )

    updated_cache = session.cache.model_copy(
        update={
            "latest_assessment": (
                completion_result["assessment_result"]
                if completion_result is not None
                else session.cache.latest_assessment
            ),
            "latest_report": (
                completion_result["report"]
                if completion_result is not None
                else session.cache.latest_report
            ),
            "next_assessment_question": session.next_assessment_question,
            "last_assessment_coordination": coordination,
            "last_assessment_plan": assessment_plan,
            "last_async_trace": [],
        }
    )
    session = sync_session_cache(
        session=session.model_copy(
            update={
                "current_intent": intent_result.intent if intent_result is not None else ChatIntent.DIRECT.value,
                "direct_turn_streak": _advance_direct_turn_streak(
                    previous_streak=session.direct_turn_streak,
                    intent_result=intent_result,
                ),
                "last_query": intent_result.rewritten_query if intent_result is not None else "",
                "last_retrieval_turn": (
                    session.turn_count
                    if retrieval_summary.source in {"search", "homefeed"}
                    else session.last_retrieval_turn
                ),
                "latest_retrieval": retrieval_summary,
                "first_turn_retrieval_completed": True,
                "last_assessment_coordination": coordination,
                "last_assessment_plan": assessment_plan,
            }
        ),
        cache=updated_cache,
    )
    session_repository.save_session(session)

    reply_bundle = _build_reply_input_bundle(
        user_input=user_input,
        session=session,
        coordination=coordination,
        intent_result=intent_result,
        retrieval_summary=retrieval_summary,
        retrieval_notes=retrieval_notes,
    )
    turn_context = {
        "user_id": session.user_id,
        "thread_id": session.thread_id,
        "latest_user_input": user_input,
        "assessment_coordination": reply_bundle.assessment_coordination,
        "intent_pipeline": reply_bundle.intent_pipeline,
        "analysis": reply_bundle.intent_pipeline,
        "reply_contract": reply_bundle.reply_contract,
        "retrieval": reply_bundle.retrieval,
        "retrieval_notes": reply_bundle.retrieval_notes,
        "next_assessment_question": reply_bundle.next_assessment_question,
        "completion_result": completion_result,
        "session": _build_turn_context_session_payload(session),
        "cached_context": _build_cached_context_payload(session.cache),
        "reply_input_bundle": reply_bundle.model_dump(mode="json"),
    }

    agent = create_chat_agent(
        {"user_id": session.user_id, "thread_id": session.thread_id, "turn_context": turn_context},
        model=effective_model,
    )
    agent_input_messages = _filter_agent_history(input_messages)
    agent_result = agent.invoke(
        {"messages": agent_input_messages},
        config=_build_agent_run_config(
            user_id=session.user_id,
            thread_id=session.thread_id,
            turn_context=turn_context,
        ),
    )
    agent_messages = list(agent_result.get("messages", []))
    agent_new_messages = (
        agent_messages[len(agent_input_messages):]
        if len(agent_messages) >= len(agent_input_messages)
        else agent_messages
    )
    agent_messages, agent_new_messages = _postprocess_agent_reply(
        model=effective_model,
        user_input=user_input,
        input_messages=input_messages,
        agent_messages=agent_messages,
        agent_new_messages=agent_new_messages,
        coordination=coordination,
        retrieval_notes=retrieval_notes,
        turn_count=session.turn_count,
        completion_ratio=session.completion_ratio,
        wrapper_trace=wrapper_trace,
    )

    current_turn_messages = [input_messages[-1]] + agent_new_messages
    dynamic_patch = coordination.dynamic_profile_patch if coordination is not None else DynamicProfilePatch()
    job_record = AsyncJobRecord(
        job_id=f"job-{uuid.uuid4().hex[:10]}",
        job_type="post_turn_async",
        status="queued",
        created_at=utc_now_iso(),
        updated_at=utc_now_iso(),
        summary="等待异步后处理。",
    )
    session = session.model_copy(update={"pending_async_jobs": session.pending_async_jobs + [job_record]})
    session_repository.save_session(session)

    if inline_async:
        session, async_trace = _run_post_turn_async_update(
            session_repository=session_repository,
            conversation_repository=conversation_repository,
            dynamic_profile_repository=dynamic_profile_repository,
            memory_repository=memory_repository,
            profile_repository=profile_repository,
            session=session,
            dynamic_patch=dynamic_patch,
            current_turn_messages=current_turn_messages,
            job_id=job_record.job_id,
        )
        wrapper_trace.extend(async_trace)
    else:
        def _job_runner() -> None:
            _run_post_turn_async_update(
                session_repository=session_repository,
                conversation_repository=conversation_repository,
                dynamic_profile_repository=dynamic_profile_repository,
                memory_repository=memory_repository,
                profile_repository=profile_repository,
                session=session,
                dynamic_patch=dynamic_patch,
                current_turn_messages=current_turn_messages,
                job_id=job_record.job_id,
            )

        run_or_submit(
            task_name=f"post_turn:{session.thread_id}:{job_record.job_id}",
            fn=_job_runner,
            inline=False,
        )

    synthetic_messages = _build_tool_call_messages(wrapper_trace)
    actual_tool_trace = _build_tool_trace(agent_messages)
    artifacts = dict(agent_result.get("artifacts", {}))
    artifacts.update(
        {
            "session": session.model_dump(mode="json"),
            "profile": profile.model_dump(mode="json"),
            "assessment_coordination": coordination.model_dump(mode="json") if coordination is not None else {},
            "intent_pipeline": intent_result.model_dump(mode="json") if intent_result is not None else {},
            "reply_contract": reply_bundle.reply_contract,
            "retrieval_notes": retrieval_notes,
            "next_assessment_question": reply_bundle.next_assessment_question,
            "completion_result": completion_result,
            "final_assistant_reply": _extract_latest_assistant_message(agent_new_messages),
        }
    )
    public_state = _build_public_state(
        session_payload=session.model_dump(mode="json"),
        retrieval_payload=retrieval_summary.model_dump(mode="json"),
        new_thread=new_thread,
        completion_result=completion_result,
    )
    merged_state = dict(agent_result.get("state", {}))
    merged_state.update(public_state)
    merged_tool_trace = wrapper_trace + actual_tool_trace
    return {
        "messages": synthetic_messages + agent_new_messages,
        "artifacts": artifacts,
        "state": merged_state,
        "tool_trace": merged_tool_trace,
    }


def make_graph(config: Mapping[str, Any] | None = None):
    """构建供 LangGraph Studio 加载的 Chat-first 包装图。"""

    _ = config
    graph_builder = StateGraph(StudioGraphState)
    graph_builder.add_node("chat_turn", _run_chat_turn)
    graph_builder.add_edge(START, "chat_turn")
    graph_builder.add_edge("chat_turn", END)
    return graph_builder.compile(name="psybot_chat")


graph = make_graph()
