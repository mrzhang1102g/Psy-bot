"""回合同步分析、隐藏评测 Agent 与异步后处理工作流。"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
import random
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from ..config import get_settings
from ..domain import (
    AssessmentAnswerChoice,
    AssessmentAgentResult,
    AssessmentCoordinatorResult,
    AssessmentPostUpdateResult,
    ChatIntent,
    ChatSessionState,
    CoachReviewResult,
    DynamicProfilePatch,
    IntentPipelineResult,
    NextAssessmentQuestion,
    RepeatGuard,
    ReplyContract,
    RetrievalAdvice,
    TurnAnalysisResult,
    UserProfileDocument,
    get_question,
    get_question_anchor,
    list_questions,
)
from ..repositories.base import utc_now_iso
from ..utils.logger import get_logger

logger = get_logger("turn_analysis_workflow")

LOW_INFORMATION_TERMS = {
    "",
    "嗯",
    "嗯嗯",
    "哦",
    "哈哈",
    "好的",
    "好",
    "还行",
    "还不错",
    "不错",
    "不错哦",
    "在吗",
    "你好",
    "你好呀",
    "ok",
    "okok",
}

STRUCTURED_OUTPUT_MAX_TOKENS = 700
PASSIVE_QUERY_PREFIXES = (
    "大部分就",
    "主要还是",
    "偶尔会",
    "其实也",
    "其实",
    "现在就",
    "现在也",
    "反正",
    "就是",
)


class PostTurnAnalysisBundle(BaseModel):
    """定义回复后异步分析的整包结构化结果。"""

    question_id: int | None = None
    question_targeted: bool = False
    value: int | None = None
    evidence: str = ""
    progressed: bool = False
    close_current_question: bool = False
    close_as_zero: bool = False
    next_assessment_question: NextAssessmentQuestion = Field(
        default_factory=NextAssessmentQuestion
    )
    forced_completion: bool = False
    completion_result: dict[str, Any] | None = None
    dynamic_profile_patch: DynamicProfilePatch = Field(
        default_factory=DynamicProfilePatch
    )
    failure_reason: str = ""


class CurrentQuestionJudgementResult(BaseModel):
    """定义只面向当前题落值的聚焦判定结果。"""

    question_id: int | None = None
    question_targeted: bool = False
    answer_choice: str = AssessmentAnswerChoice.UNANSWERED.value
    evidence: str = ""
    progressed: bool = False
    close_current_question: bool = False
    resolution_source: str = ""
    failure_reason: str = ""


class RemainingQuestionSweepItem(BaseModel):
    """定义收尾前针对单题做整段对话扫尾判定的结果。"""

    question_id: int
    answer_choice: str = AssessmentAnswerChoice.UNANSWERED.value
    evidence: str = ""


class RemainingQuestionSweepResult(BaseModel):
    """定义收尾前针对全部未决题做整段对话扫尾判定的结果。"""

    items: list[RemainingQuestionSweepItem] = Field(default_factory=list)
    failure_reason: str = ""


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


def _normalize_text(text: str) -> str:
    """将文本归一化为便于判断的单行内容。"""

    return re.sub(r"\s+", " ", text).strip().lower()


def _compact_text(text: str) -> str:
    """压缩文本中的连续空白。"""

    return re.sub(r"\s+", " ", text).strip()


def _short_text(text: str, max_length: int) -> str:
    """灏嗘枃鏈帇缂╁埌鎸囧畾闀垮害锛岄伩鍏嶇粨鏋勫寲杈撳嚭杩囬暱銆?"""

    compacted = _compact_text(text)
    if len(compacted) <= max_length:
        return compacted
    return compacted[: max(0, max_length - 1)] + "…"


def _normalize_answer_choice(value: Any) -> str:
    """将模型或持久化中的作答值规范成合法三值状态。"""

    try:
        return AssessmentAnswerChoice(str(value or AssessmentAnswerChoice.UNANSWERED.value)).value
    except ValueError:
        return AssessmentAnswerChoice.UNANSWERED.value


def _binary_value_to_answer_choice(question_id: int | None, value: int | None) -> str:
    """将兼容二值投影回填成显式三值作答。"""

    if question_id is None or value not in {0, 1}:
        return AssessmentAnswerChoice.UNANSWERED.value
    question = get_question(question_id)
    if question.direction.value == "negative":
        return (
            AssessmentAnswerChoice.YES.value
            if value == 1
            else AssessmentAnswerChoice.NO.value
        )
    return (
        AssessmentAnswerChoice.NO.value
        if value == 1
        else AssessmentAnswerChoice.YES.value
    )


def _answer_choice_to_binary_value(
    question_id: int | None,
    answer_choice: str,
) -> int | None:
    """将显式三值作答转换为兼容旧链路的二值投影。"""

    normalized_choice = _normalize_answer_choice(answer_choice)
    if question_id is None or normalized_choice == AssessmentAnswerChoice.UNANSWERED.value:
        return None
    if normalized_choice == AssessmentAnswerChoice.MORE_OR_LESS.value:
        return 1
    question = get_question(question_id)
    if question.direction.value == "negative":
        return 1 if normalized_choice == AssessmentAnswerChoice.YES.value else 0
    return 0 if normalized_choice == AssessmentAnswerChoice.YES.value else 1


def _resolve_post_update_answer_choice(
    *,
    question_id: int | None,
    raw_choice: Any,
    raw_value: int | None,
) -> str:
    """统一解析后更新结果中的三值作答。"""

    normalized_choice = _normalize_answer_choice(raw_choice)
    if normalized_choice != AssessmentAnswerChoice.UNANSWERED.value:
        return normalized_choice
    return _binary_value_to_answer_choice(question_id, raw_value)


def _sanitize_current_question_judgement(
    result: CurrentQuestionJudgementResult,
    *,
    current_question_id: int | None,
) -> CurrentQuestionJudgementResult:
    """清洗当前题聚焦判定，避免无效值污染主协调结果。"""

    question_id = _normalize_question_id(result.question_id) or current_question_id
    answer_choice = _resolve_post_update_answer_choice(
        question_id=question_id,
        raw_choice=result.answer_choice,
        raw_value=None,
    )
    progressed = bool(result.progressed or answer_choice != AssessmentAnswerChoice.UNANSWERED.value)
    close_current_question = bool(
        result.close_current_question
        or answer_choice != AssessmentAnswerChoice.UNANSWERED.value
    )
    resolution_source = _compact_text(result.resolution_source)
    if not resolution_source and answer_choice != AssessmentAnswerChoice.UNANSWERED.value:
        resolution_source = "focused_judged"
    return result.model_copy(
        update={
            "question_id": question_id,
            "question_targeted": bool(result.question_targeted),
            "answer_choice": answer_choice,
            "evidence": _short_text(result.evidence, 24),
            "progressed": progressed,
            "close_current_question": close_current_question,
            "resolution_source": resolution_source,
            "failure_reason": _short_text(result.failure_reason, 40),
        }
    )


def _merge_current_question_judgement(
    *,
    current_evaluation: AssessmentPostUpdateResult,
    judgement: CurrentQuestionJudgementResult | None,
    current_question_id: int | None,
) -> AssessmentPostUpdateResult:
    """将聚焦判定结果并回主协调结果，优先保留明确 yes/no 结论。"""

    if judgement is None:
        return current_evaluation

    sanitized = _sanitize_current_question_judgement(
        judgement,
        current_question_id=current_question_id,
    )
    has_effective_signal = (
        sanitized.answer_choice != AssessmentAnswerChoice.UNANSWERED.value
        or sanitized.question_targeted
        or sanitized.close_current_question
        or bool(sanitized.evidence)
    )
    if not has_effective_signal:
        return current_evaluation

    existing_choice = _resolve_post_update_answer_choice(
        question_id=current_evaluation.question_id or current_question_id,
        raw_choice=current_evaluation.answer_choice,
        raw_value=current_evaluation.value,
    )
    chosen_choice = (
        sanitized.answer_choice
        if sanitized.answer_choice != AssessmentAnswerChoice.UNANSWERED.value
        else existing_choice
    )
    chosen_question_id = (
        sanitized.question_id
        or current_evaluation.question_id
        or current_question_id
    )
    return current_evaluation.model_copy(
        update={
            "question_id": chosen_question_id,
            "question_targeted": bool(
                sanitized.question_targeted or current_evaluation.question_targeted
            ),
            "answer_choice": chosen_choice,
            "value": _answer_choice_to_binary_value(chosen_question_id, chosen_choice),
            "evidence": sanitized.evidence or current_evaluation.evidence,
            "progressed": bool(
                current_evaluation.progressed
                or sanitized.progressed
                or chosen_choice != AssessmentAnswerChoice.UNANSWERED.value
            ),
            "close_current_question": bool(
                sanitized.close_current_question
                or current_evaluation.close_current_question
                or chosen_choice != AssessmentAnswerChoice.UNANSWERED.value
            ),
            "resolution_source": (
                sanitized.resolution_source
                or current_evaluation.resolution_source
            ),
        }
    )


def _is_low_information_text(text: str) -> bool:
    """判断文本是否属于低信息输入。"""

    normalized = re.sub(r"[，。！？,.~～\s]", "", _normalize_text(text))
    return normalized in LOW_INFORMATION_TERMS


def _extract_json_payload(text: str) -> dict[str, Any]:
    """从模型输出中提取 JSON 对象。"""

    fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced_match:
        return json.loads(fenced_match.group(1))

    start_positions = [match.start() for match in re.finditer(r"\{", text)]
    for start in start_positions:
        depth = 0
        for index in range(start, len(text)):
            char = text[index]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:index + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
    raise ValueError("未能从模型输出中解析 JSON 载荷。")


def _json_compact(payload: Any) -> str:
    """将提示词中的 JSON 片段压缩为紧凑单行。"""

    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _normalize_schema_payload(
    payload: dict[str, Any],
    schema: type[BaseModel],
) -> dict[str, Any]:
    """在结构化校验前补齐少量允许为空的嵌套对象。"""

    normalized = dict(payload)
    schema_name = getattr(schema, "__name__", "")

    def _coerce_text(value: Any, default: str = "") -> str:
        """将任意值收敛成短文本。"""

        if value is None:
            return default
        return _compact_text(str(value))

    def _coerce_int(value: Any, default: int | None = None) -> int | None:
        """将模型偶发输出的数字字符串收敛为整数。"""

        if value is None or value == "":
            return default
        if isinstance(value, bool):
            return int(value)
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _coerce_bool(
        value: Any,
        *,
        default: bool = False,
        truthy_markers: set[str] | None = None,
        falsy_markers: set[str] | None = None,
    ) -> bool:
        """将模型偶发输出的布尔漂移值收敛为布尔。"""

        if isinstance(value, bool):
            return value
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return bool(value)
        cleaned = _normalize_text(str(value))
        if not cleaned:
            return default
        truthy = {
            "true",
            "1",
            "yes",
            "y",
            "是",
            "需要",
            "要",
            "会",
            "可以",
            "should",
            "must",
            "probe",
            "targeted",
            "relevant",
        }
        falsy = {
            "false",
            "0",
            "no",
            "n",
            "否",
            "不用",
            "不需要",
            "none",
            "null",
            "off",
            "skip",
            "opening",
            "soft",
            "gentle",
            "mild",
            "natural",
            "light",
            "forward",
            "explore",
        }
        if truthy_markers:
            truthy |= truthy_markers
        if falsy_markers:
            falsy |= falsy_markers
        if cleaned in truthy:
            return True
        if cleaned in falsy:
            return False
        return default

    def _coerce_push_mode(value: Any) -> bool:
        """将 push_mode 的字符串风格值收敛为布尔。"""

        if isinstance(value, bool):
            return value
        cleaned = _normalize_text(str(value)) if value is not None else ""
        if cleaned in {"push", "strong", "hard", "forced"}:
            return True
        if cleaned in {"soft", "gentle", "mild", "natural", "forward", "explore", ""}:
            return False
        return False

    def _coerce_listish(value: Any) -> list[Any]:
        """将模型偶发返回的单值字段收敛成列表。"""

        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, str):
            cleaned = _compact_text(value)
            return [cleaned] if cleaned else []
        return [value]

    def _normalize_dynamic_patch(raw_patch: Any) -> dict[str, Any]:
        """为动态档案补丁做最小 schema 容错。"""

        patch = dict(raw_patch or {}) if isinstance(raw_patch, dict) else {}
        for key in ("preferences", "recent_topics", "support_needs", "memory_facts"):
            if key in patch:
                patch[key] = _coerce_listish(patch.get(key))
        if not isinstance(patch.get("current_state_patch"), dict):
            patch["current_state_patch"] = {}
        patch["summary"] = _coerce_text(patch.get("summary"))
        patch["memory_summary"] = _coerce_text(patch.get("memory_summary"))
        patch["reason"] = _coerce_text(patch.get("reason"))
        return patch

    def _ensure_object(raw_value: Any) -> dict[str, Any]:
        """Ensure nested schema objects degrade to {} instead of a scalar."""

        return dict(raw_value) if isinstance(raw_value, dict) else {}

    def _normalize_next_question(raw_value: Any) -> dict[str, Any]:
        """规范化下一轮评测问题对象。"""

        question = dict(raw_value or {}) if isinstance(raw_value, dict) else {}
        raw_avoid_repeating = question.get("avoid_repeating_probe")
        repeat_guard_note = _coerce_text(question.get("repeat_guard_note"))
        if isinstance(raw_avoid_repeating, str) and not repeat_guard_note:
            repeat_guard_note = _coerce_text(raw_avoid_repeating)
        question["question_id"] = _coerce_int(question.get("question_id"))
        question["question_text"] = _coerce_text(question.get("question_text"))
        question["target_signal"] = _coerce_text(question.get("target_signal"))
        question["bridge_from_current_topic"] = _coerce_text(
            question.get("bridge_from_current_topic")
        )
        question["probe_style"] = _coerce_text(question.get("probe_style"))
        question["must_appear_in_reply"] = _coerce_bool(
            question.get("must_appear_in_reply")
        )
        question["avoid_repeating_probe"] = _coerce_bool(
            raw_avoid_repeating,
            default=bool(repeat_guard_note),
        )
        question["repeat_guard_note"] = repeat_guard_note
        question["guidance_text"] = _coerce_text(question.get("guidance_text"))
        question["push_mode"] = _coerce_push_mode(question.get("push_mode"))
        question["reason"] = _coerce_text(question.get("reason"))
        return question

    def _normalize_reply_contract(raw_value: Any) -> dict[str, Any]:
        """规范化主回复合同对象。"""

        contract = dict(raw_value or {}) if isinstance(raw_value, dict) else {}
        for key in (
            "response_goal",
            "response_mode",
            "retrieval_use_style",
            "probe_target_signal",
            "probe_bridge",
            "probe_strength",
            "min_substance_level",
            "assessment_goal",
            "ask_strength",
            "style_focus",
        ):
            contract[key] = _coerce_text(contract.get(key))
        contract["should_reference_retrieval"] = _coerce_bool(
            contract.get("should_reference_retrieval")
        )
        contract["must_include_empathy"] = _coerce_bool(
            contract.get("must_include_empathy"),
            default=True,
        )
        contract["must_include_context_hook"] = _coerce_bool(
            contract.get("must_include_context_hook"),
            default=True,
        )
        contract["must_include_probe"] = _coerce_bool(
            contract.get("must_include_probe")
        )
        contract["must_weave_assessment_theme"] = _coerce_bool(
            contract.get("must_weave_assessment_theme")
        )
        contract["question_budget"] = _coerce_int(contract.get("question_budget"), 0)
        contract["max_questions"] = _coerce_int(
            contract.get("max_questions"),
            contract["question_budget"],
        )
        contract["avoid_repeating_probe"] = _coerce_bool(
            contract.get("avoid_repeating_probe")
        )
        if not contract["probe_strength"]:
            contract["probe_strength"] = "light"
        if not contract["min_substance_level"]:
            contract["min_substance_level"] = "medium"
        if not isinstance(contract.get("banned_terms"), list):
            contract.pop("banned_terms", None)
        return contract

    def _normalize_retrieval_advice(raw_value: Any) -> dict[str, Any]:
        """规范化检索建议对象。"""

        advice = dict(raw_value or {}) if isinstance(raw_value, dict) else {}
        advice["intent"] = _coerce_text(advice.get("intent"))
        advice["should_retrieve"] = _coerce_bool(advice.get("should_retrieve"))
        advice["rewritten_query"] = _coerce_text(advice.get("rewritten_query"))
        advice["source_preference"] = _coerce_text(advice.get("source_preference"))
        advice["reason"] = _coerce_text(advice.get("reason"))
        return advice

    def _normalize_repeat_guard(raw_value: Any) -> dict[str, Any]:
        """规范化重复问法约束对象。"""

        guard = dict(raw_value or {}) if isinstance(raw_value, dict) else {}
        raw_avoid = guard.get("avoid_repeating_probe")
        if isinstance(raw_avoid, str) and not guard.get("note"):
            guard["note"] = _coerce_text(raw_avoid)
            guard["avoid_repeating_probe"] = True
        else:
            guard["avoid_repeating_probe"] = _coerce_bool(raw_avoid)
        guard["note"] = _coerce_text(guard.get("note"))
        return guard

    def _normalize_post_update(raw_value: Any) -> dict[str, Any]:
        """规范化当前轮评测更新对象。"""

        update = dict(raw_value or {}) if isinstance(raw_value, dict) else {}
        raw_targeted = update.get("question_targeted")
        update["question_id"] = _coerce_int(update.get("question_id"))
        update["question_targeted"] = _coerce_bool(
            raw_targeted,
            default=bool(_coerce_text(raw_targeted)),
        )
        update["value"] = _coerce_int(update.get("value"))
        if update["value"] not in {0, 1}:
            update["value"] = None
        update["answer_choice"] = _resolve_post_update_answer_choice(
            question_id=update["question_id"],
            raw_choice=update.get("answer_choice"),
            raw_value=update["value"],
        )
        update["value"] = _answer_choice_to_binary_value(
            update["question_id"],
            update["answer_choice"],
        )
        update["evidence"] = _coerce_text(update.get("evidence"))
        update["progressed"] = _coerce_bool(update.get("progressed"))
        completion_ratio = update.get("completion_ratio")
        try:
            update["completion_ratio"] = (
                float(completion_ratio)
                if completion_ratio not in {None, ""}
                else 0.0
            )
        except (TypeError, ValueError):
            update["completion_ratio"] = 0.0
        update["stagnation_turns"] = _coerce_int(update.get("stagnation_turns"), 0) or 0
        update["close_current_question"] = _coerce_bool(
            update.get("close_current_question")
        )
        update["close_as_zero"] = _coerce_bool(update.get("close_as_zero"))
        update["forced_completion"] = _coerce_bool(update.get("forced_completion"))
        update["next_assessment_question"] = _normalize_next_question(
            update.get("next_assessment_question")
        )
        update["failure_reason"] = _coerce_text(update.get("failure_reason"))
        return update

    if schema_name == "AssessmentCoordinatorResult":
        normalized["current_question_id"] = _coerce_int(normalized.get("current_question_id"))
        normalized["current_question_semantic_focus"] = _coerce_text(
            normalized.get("current_question_semantic_focus")
        )
        normalized["turn_phase"] = _coerce_text(normalized.get("turn_phase"))
        normalized["should_probe_this_turn"] = _coerce_bool(
            normalized.get("should_probe_this_turn")
        )
        normalized["should_run_coach_revision"] = _coerce_bool(
            normalized.get("should_run_coach_revision")
        )
        normalized["stagnation_window"] = (
            _coerce_int(normalized.get("stagnation_window"), 0) or 0
        )
        normalized["coach_trigger_reason"] = _coerce_text(
            normalized.get("coach_trigger_reason")
        )
        normalized["current_turn_evaluation"] = _normalize_post_update(
            normalized.get("current_turn_evaluation")
        )
        normalized["next_question_id"] = _coerce_int(normalized.get("next_question_id"))
        normalized["next_question_signal"] = _coerce_text(
            normalized.get("next_question_signal")
        )
        normalized["next_assessment_question"] = _normalize_next_question(
            normalized.get("next_assessment_question")
        )
        normalized["reply_contract"] = _normalize_reply_contract(
            normalized.get("reply_contract")
        )
        normalized["retrieval_advice"] = _normalize_retrieval_advice(
            normalized.get("retrieval_advice")
        )
        normalized["repeat_guard"] = _normalize_repeat_guard(
            normalized.get("repeat_guard")
        )
        normalized["dynamic_profile_patch"] = _normalize_dynamic_patch(
            normalized.get("dynamic_profile_patch")
        )
        normalized["failure_reason"] = _coerce_text(normalized.get("failure_reason"))
    elif schema_name == "TurnAnalysisResult":
        normalized["intent"] = _coerce_text(normalized.get("intent"))
        normalized["should_retrieve"] = _coerce_bool(normalized.get("should_retrieve"))
        normalized["rewritten_query"] = _coerce_text(normalized.get("rewritten_query"))
        normalized["retrieval_source_preference"] = _coerce_text(
            normalized.get("retrieval_source_preference")
        )
        normalized["retrieval_reason"] = _coerce_text(normalized.get("retrieval_reason"))
        normalized["reply_contract"] = _normalize_reply_contract(
            normalized.get("reply_contract")
        )
        normalized["dynamic_profile_patch"] = _normalize_dynamic_patch(
            normalized.get("dynamic_profile_patch")
        )
        normalized["assessment_goal"] = _coerce_text(normalized.get("assessment_goal"))
        try:
            normalized["confidence"] = float(normalized.get("confidence") or 0.0)
        except (TypeError, ValueError):
            normalized["confidence"] = 0.0
        normalized["used_model_judgement"] = _coerce_bool(
            normalized.get("used_model_judgement")
        )
        normalized["failure_reason"] = _coerce_text(normalized.get("failure_reason"))
    elif schema_name == "AssessmentAgentResult":
        normalized["question_id"] = _coerce_int(normalized.get("question_id"))
        normalized["assessment_goal"] = _coerce_text(normalized.get("assessment_goal"))
        normalized["response_goal"] = _coerce_text(normalized.get("response_goal"))
        normalized["should_probe"] = _coerce_bool(normalized.get("should_probe"))
        normalized["retrieval_hint"] = _coerce_text(normalized.get("retrieval_hint"))
        normalized["retrieval_reason"] = _coerce_text(normalized.get("retrieval_reason"))
        normalized["avoid_repeating_probe"] = _coerce_bool(
            normalized.get("avoid_repeating_probe")
        )
        normalized["next_assessment_question"] = _normalize_next_question(
            normalized.get("next_assessment_question")
        )
        normalized["failure_reason"] = _coerce_text(normalized.get("failure_reason"))
    elif schema_name == "PostTurnAnalysisBundle":
        normalized["question_id"] = _coerce_int(normalized.get("question_id"))
        normalized["question_targeted"] = _coerce_bool(
            normalized.get("question_targeted"),
            default=bool(_coerce_text(normalized.get("question_targeted"))),
        )
        normalized["value"] = _coerce_int(normalized.get("value"))
        if normalized["value"] not in {0, 1}:
            normalized["value"] = None
        normalized["answer_choice"] = _resolve_post_update_answer_choice(
            question_id=normalized["question_id"],
            raw_choice=normalized.get("answer_choice"),
            raw_value=normalized["value"],
        )
        normalized["value"] = _answer_choice_to_binary_value(
            normalized["question_id"],
            normalized["answer_choice"],
        )
        normalized["evidence"] = _coerce_text(normalized.get("evidence"))
        normalized["progressed"] = _coerce_bool(normalized.get("progressed"))
        normalized["close_current_question"] = _coerce_bool(
            normalized.get("close_current_question")
        )
        normalized["close_as_zero"] = _coerce_bool(normalized.get("close_as_zero"))
        normalized["resolution_source"] = _coerce_text(
            normalized.get("resolution_source")
        )
        normalized["next_assessment_question"] = _normalize_next_question(
            normalized.get("next_assessment_question")
        )
        normalized["forced_completion"] = _coerce_bool(normalized.get("forced_completion"))
        normalized["dynamic_profile_patch"] = _normalize_dynamic_patch(
            normalized.get("dynamic_profile_patch")
        )
        normalized["failure_reason"] = _coerce_text(normalized.get("failure_reason"))
    return normalized


def _invoke_structured_model(
    *,
    model: Any,
    schema: type[BaseModel],
    system_prompt: str,
    user_prompt: str,
    prefer_json_prompt: bool = False,
) -> tuple[BaseModel | None, str]:
    """调用模型获取结构化结果，并返回失败原因。"""

    if model is None or not hasattr(model, "invoke"):
        return None, "model_unavailable"

    bind = getattr(model, "bind", None)
    if callable(bind):
        for key in ("max_completion_tokens", "max_tokens"):
            try:
                model = bind(**{key: STRUCTURED_OUTPUT_MAX_TOKENS})
                break
            except Exception:
                continue

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    structured_error = ""

    with_structured_output = getattr(model, "with_structured_output", None)
    if not prefer_json_prompt and callable(with_structured_output):
        try:
            structured_model = with_structured_output(schema)
            result = structured_model.invoke(messages)
            validated = result if isinstance(result, schema) else schema.model_validate(result)
            return validated, ""
        except Exception as exc:  # pragma: no cover
            structured_error = str(exc)
            logger.warning("structured output fallback triggered: {}", exc)

    try:
        response = model.invoke(messages)
        payload = _normalize_schema_payload(
            _extract_json_payload(_message_text(response)),
            schema,
        )
        return schema.model_validate(payload), ""
    except Exception as exc:  # pragma: no cover
        logger.warning("json prompt fallback triggered: {}", exc)
        if structured_error:
            return None, f"{structured_error}; {exc}"
        return None, str(exc)


def _sanitize_string_list(values: Iterable[str]) -> list[str]:
    """清洗字符串列表，去掉低信息和重复项。"""

    cleaned_values: list[str] = []
    for value in values:
        cleaned = _compact_text(str(value))
        if not cleaned or _is_low_information_text(cleaned):
            continue
        if len(cleaned) > 32:
            cleaned = cleaned[:32]
        if cleaned not in cleaned_values:
            cleaned_values.append(cleaned)
    return cleaned_values[:5]


def _sanitize_current_state_patch(current_state_patch: dict[str, Any]) -> dict[str, Any]:
    """清洗动态档案里的当前状态补丁，只保留少量低风险键。"""

    key_aliases = {
        "latest_signal": "latest_signal",
        "latest_emotional_signal": "latest_signal",
        "latest_topic": "latest_topic",
        "latest_emotion": "latest_emotion",
        "signal_origin": "latest_question",
        "latest_question": "latest_question",
        "support_network": "support_network",
        "support_network_assessment": "support_network",
        "support_network_assessme": "support_network",
    }
    blocked_keys = {
        "support_need_detected",
        "last_assistant_reply",
        "assistant_reply",
        "assessment_plan",
        "analysis",
        "latest_assessment_id",
        "latest_report_id",
        "timestamp",
    }
    cleaned_patch: dict[str, Any] = {}
    for key, value in current_state_patch.items():
        cleaned_key = _compact_text(str(key))[:24]
        if not cleaned_key or cleaned_key in blocked_keys:
            continue
        normalized_key = key_aliases.get(cleaned_key)
        if not normalized_key:
            continue
        if isinstance(value, str):
            cleaned_value = _compact_text(value)
            if not cleaned_value or _is_low_information_text(cleaned_value):
                continue
            cleaned_patch[normalized_key] = cleaned_value[:40]
        elif isinstance(value, (int, float, bool)):
            cleaned_patch[normalized_key] = value
        elif isinstance(value, list):
            normalized_values = _sanitize_string_list(str(item) for item in value)
            if normalized_values:
                cleaned_patch[normalized_key] = normalized_values[:3]
        if len(cleaned_patch) >= 4:
            break
    return cleaned_patch


def _sanitize_dynamic_profile_patch(patch: DynamicProfilePatch) -> DynamicProfilePatch:
    """清洗动态档案补丁，只保留稳定信息。"""

    summary = _short_text(patch.summary, 72)
    memory_summary = _short_text(patch.memory_summary, 48)
    if _is_low_information_text(summary):
        summary = ""
    if _is_low_information_text(memory_summary):
        memory_summary = ""

    preferences = _sanitize_string_list(patch.preferences)
    recent_topics = _sanitize_string_list(patch.recent_topics)
    support_needs = _sanitize_string_list(patch.support_needs)
    memory_facts = _sanitize_string_list(patch.memory_facts)
    current_state_patch = _sanitize_current_state_patch(patch.current_state_patch)
    should_update = bool(
        patch.should_update
        and (
            summary
            or preferences
            or recent_topics
            or support_needs
            or memory_summary
            or memory_facts
            or current_state_patch
        )
    )
    return patch.model_copy(
        update={
            "should_update": should_update,
            "summary": summary,
            "preferences": preferences,
            "recent_topics": recent_topics,
            "support_needs": support_needs,
            "memory_summary": memory_summary,
            "memory_facts": memory_facts,
            "current_state_patch": current_state_patch,
        }
    )


def _sanitize_query(query: str) -> str:
    """清洗检索词，避免寒暄词进入检索。"""

    cleaned = _compact_text(query)
    if _is_low_information_text(cleaned):
        return ""
    return cleaned[:32]


def _dedupe_texts(values: Iterable[str]) -> list[str]:
    """按原顺序去重并清洗文本候选。"""

    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = _sanitize_query(value)
        normalized = _normalize_text(cleaned)
        if not cleaned or not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(cleaned)
    return deduped


def _extract_passive_topic_candidates(text: str) -> list[str]:
    """从用户原话里提取更适合被动检索的短主题。"""

    fragments = re.split(r"[，。！？；、,.!?;]+", _compact_text(text))
    candidates: list[str] = []
    for fragment in fragments:
        cleaned = _compact_text(fragment)
        if not cleaned:
            continue
        for prefix in PASSIVE_QUERY_PREFIXES:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        cleaned = _sanitize_query(cleaned)
        if 3 <= len(cleaned) <= 10:
            candidates.append(cleaned)
    return _dedupe_texts(candidates)


def _build_passive_retrieval_query(
    *,
    user_input: str,
    profile: UserProfileDocument,
    dynamic_profile: dict[str, Any],
    session: ChatSessionState,
    suggested_query: str = "",
) -> str:
    """为被动检索构造更贴近兴趣和具体话题的检索词。"""

    recent_topics = [
        str(item)
        for item in list(dynamic_profile.get("recent_topics", []))[-3:]
        if isinstance(item, str)
    ]
    dynamic_preferences = [
        str(item)
        for item in list(dynamic_profile.get("preferences", []))[-3:]
        if isinstance(item, str)
    ]
    interests = [str(item) for item in profile.static_profile.interests if isinstance(item, str)]
    specific_candidates = _dedupe_texts(
        [
            suggested_query,
            *recent_topics,
            *_extract_passive_topic_candidates(user_input),
            session.last_query,
        ]
    )
    interest_candidates = _dedupe_texts([*dynamic_preferences, *interests])

    for specific in specific_candidates:
        for interest in interest_candidates:
            if interest in specific or specific in interest:
                continue
            combined = _sanitize_query(f"{specific} {interest}")
            if combined:
                return combined
        if specific:
            return specific

    for interest in interest_candidates:
        if interest:
            return interest

    return ""


def _should_force_passive_search(
    *,
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> bool:
    """判断当前轮是否应该因连续直聊而强制触发被动检索。"""

    return (
        session.direct_turn_streak >= 2
        and session.completion_ratio < 1.0
        and retrieval_cooldown_remaining <= 0
    )


def _normalize_question_id(question_id: int | None) -> int | None:
    """将模型返回的题号约束到真实量表题号集合内。"""

    if question_id is None:
        return None
    valid_question_ids = {question.question_id for question in list_questions()}
    return question_id if question_id in valid_question_ids else None


def _short_anchor_signal(question_id: int | None) -> str:
    """为题目锚点挑选更短的口语化信号。"""

    question_id = _normalize_question_id(question_id)
    if question_id is None:
        return ""
    anchor = get_question_anchor(question_id)
    if len(anchor.canonical_focus) <= 20:
        return anchor.canonical_focus
    for candidate in anchor.allowed_signals:
        compact_candidate = _compact_text(candidate)
        if compact_candidate and len(compact_candidate) <= 20:
            return compact_candidate
    return _short_text(anchor.canonical_focus, 20)


def _sanitize_next_assessment_question(
    question: NextAssessmentQuestion | None,
) -> NextAssessmentQuestion | None:
    """清洗下一轮评测问题，确保关键字段可直接消费。"""

    if question is None:
        return None

    normalized_question_id = _normalize_question_id(question.question_id)
    anchor = (
        get_question_anchor(normalized_question_id)
        if normalized_question_id is not None
        else None
    )
    question_text = _short_text(question.question_text, 36)
    target_signal = _short_text(question.target_signal, 16)
    if anchor is not None and (
        not target_signal
        or "，" in target_signal
        or "," in target_signal
        or "、" in target_signal
        or len(target_signal) > 16
    ):
        target_signal = _short_anchor_signal(normalized_question_id)
    bridge = _short_text(question.bridge_from_current_topic, 18)
    if not bridge and anchor is not None:
        bridge = _short_text(anchor.bridge_hints[0], 18)
    probe_style = _short_text(question.probe_style, 12)
    reason = _short_text(question.reason, 16)
    repeat_guard_note = _short_text(question.repeat_guard_note, 12)
    guidance_text = _short_text(question.guidance_text, 18)
    if not guidance_text:
        parts = [part for part in [bridge, target_signal, probe_style] if part]
        guidance_text = "；".join(parts[:2])
    return question.model_copy(
        update={
            "question_id": normalized_question_id,
            "question_text": question_text,
            "target_signal": target_signal,
            "bridge_from_current_topic": bridge,
            "probe_style": probe_style,
            "guidance_text": guidance_text,
            "reason": reason,
            "repeat_guard_note": repeat_guard_note,
        }
    )


def _sanitize_reply_contract(
    contract: ReplyContract,
    *,
    next_question: NextAssessmentQuestion | None,
    assessment_plan: AssessmentAgentResult | None = None,
) -> ReplyContract:
    """清洗回复合同，补齐主回复真正需要消费的字段。"""

    question_budget = max(
        0,
        min(int(contract.question_budget or contract.max_questions or 0), 2),
    )
    max_questions = max(0, min(int(contract.max_questions or question_budget), 2))
    response_goal = _short_text(contract.response_goal, 32)
    probe_target_signal = _short_text(contract.probe_target_signal, 16)
    assessment_goal = _short_text(contract.assessment_goal, 28)
    style_focus = _short_text(contract.style_focus, 18)
    probe_bridge = _short_text(contract.probe_bridge, 18)
    probe_strength = _compact_text(contract.probe_strength or contract.ask_strength or "light")
    min_substance_level = _compact_text(contract.min_substance_level or "medium")

    if assessment_plan is not None:
        if not response_goal:
            response_goal = assessment_plan.response_goal
        if not assessment_goal:
            assessment_goal = assessment_plan.assessment_goal
    if next_question is not None:
        if not probe_target_signal:
            probe_target_signal = next_question.target_signal
        if not probe_bridge:
            probe_bridge = next_question.bridge_from_current_topic
        if not assessment_goal:
            assessment_goal = next_question.guidance_text or next_question.reason

    return contract.model_copy(
        update={
            "response_goal": response_goal,
            "probe_target_signal": probe_target_signal,
            "probe_bridge": probe_bridge,
            "probe_strength": probe_strength or "light",
            "question_budget": question_budget,
            "max_questions": max_questions,
            "min_substance_level": min_substance_level or "medium",
            "assessment_goal": assessment_goal,
            "style_focus": style_focus,
            "must_include_probe": bool(
                contract.must_include_probe
                or contract.must_weave_assessment_theme
                or (next_question.must_appear_in_reply if next_question else False)
                or (assessment_plan.should_probe if assessment_plan else False)
            ),
            "avoid_repeating_probe": bool(
                contract.avoid_repeating_probe
                or (next_question.avoid_repeating_probe if next_question else False)
                or (assessment_plan.avoid_repeating_probe if assessment_plan else False)
            ),
        }
    )


def _sanitize_assessment_plan(plan: AssessmentAgentResult) -> AssessmentAgentResult:
    """清洗隐藏评测 Agent 的同步规划结果。"""

    next_question = _sanitize_next_assessment_question(plan.next_assessment_question)
    retrieval_hint = _compact_text(plan.retrieval_hint or "none")
    if retrieval_hint not in {"none", "active_search", "passive_search"}:
        retrieval_hint = "none"
    return plan.model_copy(
        update={
            "assessment_goal": _short_text(plan.assessment_goal, 28),
            "response_goal": _short_text(plan.response_goal, 32),
            "retrieval_hint": retrieval_hint,
            "retrieval_reason": _short_text(plan.retrieval_reason, 24),
            "avoid_repeating_probe": bool(plan.avoid_repeating_probe),
            "next_assessment_question": next_question or NextAssessmentQuestion(),
            "failure_reason": _short_text(plan.failure_reason, 120),
            "question_id": plan.question_id or (next_question.question_id if next_question else None),
        }
    )


def _build_question_anchor_payload(question_id: int | None) -> dict[str, Any]:
    """构建指定题目的语义锚点载荷。"""

    question_id = _normalize_question_id(question_id)
    if question_id is None:
        return {}
    anchor = get_question_anchor(question_id)
    question = next(item for item in list_questions() if item.question_id == question_id)
    return {
        "question_id": question_id,
        "question_text": question.text,
        "direction": question.direction.value,
        "canonical_focus": anchor.canonical_focus,
        "allowed_signals": anchor.allowed_signals,
        "disallowed_drift": anchor.disallowed_drift,
        "bridge_hints": anchor.bridge_hints,
    }


def _question_weight(
    *,
    question_id: int,
    session: ChatSessionState,
    focus_text: str,
) -> float:
    """计算某道未完成题在当前回合中的加权随机权重。"""

    question_state = session.get_question_state(question_id)
    if question_state is None or question_state.is_answered():
        return 0.0
    if question_state.status == "closed":
        return 0.0

    anchor = get_question_anchor(question_id)
    question = next(item for item in list_questions() if item.question_id == question_id)
    normalized_focus = _normalize_text(focus_text)
    keywords = [
        anchor.canonical_focus,
        *anchor.allowed_signals,
        *anchor.bridge_hints,
        question.text,
    ]
    keyword_score = 0.0
    for keyword in keywords:
        normalized_keyword = _normalize_text(keyword)
        if normalized_keyword and normalized_keyword in normalized_focus:
            keyword_score += 0.8 if normalized_keyword == _normalize_text(anchor.canonical_focus) else 0.35

    weight = 1.0 + min(keyword_score, 2.0)
    settings = get_settings()
    if question_state.attempt_count == 0 and question_state.last_probe_turn is None:
        weight *= 1.75
    if session.last_selected_question_id is not None:
        last_question = next(
            (item for item in list_questions() if item.question_id == session.last_selected_question_id),
            None,
        )
        if last_question is not None and last_question.dimension == question.dimension:
            weight *= 0.64
    if session.last_selected_question_id == question_id:
        weight *= 0.82 if question_state.attempt_count > 0 else 1.08
    if question_state.last_probe_turn is not None:
        elapsed_turns = max(session.turn_count - question_state.last_probe_turn, 0)
        if elapsed_turns == 0:
            weight *= 0.35
        elif elapsed_turns == 1:
            weight *= 0.6
        elif elapsed_turns == 2:
            weight *= 0.85
    if question_state.attempt_count > 0:
        weight /= 1 + (question_state.attempt_count * 0.45)
    if settings.assessment_max_turns > 0:
        coverage_pressure = min(session.turn_count / settings.assessment_max_turns, 1.0)
        if question_state.attempt_count == 0:
            weight *= 1 + (coverage_pressure * 1.05)
    return max(weight, 0.05)


def _weighted_question_candidates(
    *,
    session: ChatSessionState,
    focus_text: str,
    exclude_ids: set[int] | None = None,
) -> list[tuple[int, float]]:
    """返回当前回合可参与抽样的未完成题及其权重。"""

    excluded = exclude_ids or set()
    unanswered_ids = [
        question_id
        for question_id in session.unanswered_question_ids()
        if question_id not in excluded
    ]
    uncovered_ids = {
        question_id
        for question_id in session.uncovered_question_ids()
        if question_id in unanswered_ids
    }
    candidate_ids = unanswered_ids if not uncovered_ids else [
        question_id for question_id in unanswered_ids if question_id in uncovered_ids
    ]
    candidates: list[tuple[int, float]] = []
    for question_id in candidate_ids:
        weight = _question_weight(
            question_id=question_id,
            session=session,
            focus_text=focus_text,
        )
        if weight > 0:
            candidates.append((question_id, weight))
    return candidates


def _pick_weighted_question_id(
    *,
    session: ChatSessionState,
    focus_text: str,
    exclude_ids: set[int] | None = None,
    salt: str,
) -> int | None:
    """按线程和回合稳定随机地选择一题未完成题。"""

    candidates = _weighted_question_candidates(
        session=session,
        focus_text=focus_text,
        exclude_ids=exclude_ids,
    )
    if not candidates:
        return None
    candidate_ids = [question_id for question_id, _ in candidates]
    candidate_weights = [weight for _, weight in candidates]
    seed_text = f"{session.thread_id}|{session.turn_count}|{salt}|{_normalize_text(focus_text)}"
    seed_value = int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed_value)
    return rng.choices(candidate_ids, weights=candidate_weights, k=1)[0]


def _build_candidate_anchor_payloads(
    *,
    session: ChatSessionState,
    focus_text: str,
    current_question_id: int | None,
) -> list[dict[str, Any]]:
    """构建提供给协调 Agent 的候选题语义锚点。"""

    exclude_ids = {current_question_id} if current_question_id is not None else set()
    candidates = _weighted_question_candidates(
        session=session,
        focus_text=focus_text,
        exclude_ids=exclude_ids,
    )
    top_candidates = sorted(candidates, key=lambda item: item[1], reverse=True)[:4]
    return [
        {
            **_build_question_anchor_payload(question_id),
            "weight": round(weight, 3),
        }
        for question_id, weight in top_candidates
    ]


def _build_prompt_anchor_payload(
    question_id: int | None,
    *,
    include_signals: bool,
) -> dict[str, Any]:
    """构建给协调 Agent 使用的紧凑题目锚点载荷。"""

    question_id = _normalize_question_id(question_id)
    if question_id is None:
        return {}
    anchor = get_question_anchor(question_id)
    question = next(item for item in list_questions() if item.question_id == question_id)
    payload: dict[str, Any] = {
        "question_id": question_id,
        "question_text": _short_text(question.text, 18),
        "focus": _short_text(anchor.canonical_focus, 16),
        "bridge_hints": anchor.bridge_hints[:1],
    }
    if include_signals:
        payload["allowed_signals"] = anchor.allowed_signals[:1]
        payload["disallowed_drift"] = anchor.disallowed_drift[:1]
    return payload


def _build_prompt_candidate_anchor_payloads(
    candidate_anchor_payloads: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """压缩候选题锚点，避免把完整语义表塞进协调提示词。"""

    compacted: list[dict[str, Any]] = []
    for payload in candidate_anchor_payloads[:1]:
        compacted.append(
            {
                "question_id": payload.get("question_id"),
                "focus": _short_text(str(payload.get("focus", "")), 14),
                "bridge_hint": _short_text(
                    str((payload.get("bridge_hints") or [""])[0]),
                    14,
                ),
                "weight": payload.get("weight"),
            }
        )
    return compacted


def _default_current_question_id(
    session: ChatSessionState,
    *,
    focus_text: str = "",
) -> int | None:
    """返回当前应优先评估的题号。"""

    if session.last_selected_question_id is not None:
        current_state = session.get_question_state(session.last_selected_question_id)
        if current_state is not None and current_state.value is None and current_state.status != "closed":
            return session.last_selected_question_id
    unanswered = session.unanswered_question_ids()
    if not unanswered:
        return None
    return _pick_weighted_question_id(
        session=session,
        focus_text=focus_text,
        salt="current-question",
    )


def _default_next_assessment_question(question_id: int | None) -> NextAssessmentQuestion:
    """根据题号构造默认的下一轮评测问题。"""

    question_id = _normalize_question_id(question_id)
    if question_id is None:
        return NextAssessmentQuestion()
    anchor = get_question_anchor(question_id)
    question = next(item for item in list_questions() if item.question_id == question_id)
    return NextAssessmentQuestion(
        question_id=question_id,
        question_text=question.text,
        target_signal=anchor.canonical_focus,
        bridge_from_current_topic="顺着当前用户刚提到的生活场景自然过渡。",
        probe_style="优先顺着本人轻问，必要时改用第三方小场景或换位去问。",
        must_appear_in_reply=True,
        avoid_repeating_probe=True,
        repeat_guard_note="不要沿用上一轮几乎相同的问法。",
        guidance_text=f"围绕“{anchor.canonical_focus}”自然接话，不要偏到无关的泛信号上。",
        push_mode=False,
        reason=f"默认继续围绕 Q{question_id} 的真实题意收集信号。",
    )


def _sanitize_retrieval_advice(advice: RetrievalAdvice) -> RetrievalAdvice:
    """清洗检索建议，避免低信息 query 进入后续流程。"""

    intent = _compact_text(advice.intent or ChatIntent.DIRECT.value)
    if intent not in {item.value for item in ChatIntent}:
        intent = ChatIntent.DIRECT.value

    cleaned_query = _sanitize_query(advice.rewritten_query)
    source_preference = _compact_text(advice.source_preference or "none")
    if source_preference not in {"search", "homefeed", "none"}:
        source_preference = "none"
    allow_queryless_homefeed = source_preference == "homefeed"
    should_retrieve = bool(advice.should_retrieve and (cleaned_query or allow_queryless_homefeed))
    if not should_retrieve:
        cleaned_query = ""
        source_preference = "none"
        if intent != ChatIntent.ACTIVE_SEARCH.value:
            intent = ChatIntent.DIRECT.value

    return advice.model_copy(
        update={
            "intent": intent,
            "should_retrieve": should_retrieve,
            "rewritten_query": cleaned_query,
            "source_preference": source_preference,
            "reason": _short_text(advice.reason, 12),
        }
    )


def _is_signal_aligned_with_anchor(signal: str, question_id: int | None) -> bool:
    """判断信号描述是否仍然落在题目语义锚点范围内。"""

    question_id = _normalize_question_id(question_id)
    if question_id is None:
        return True
    cleaned_signal = _compact_text(signal)
    if not cleaned_signal:
        return False
    anchor = get_question_anchor(question_id)
    if any(keyword in cleaned_signal for keyword in anchor.disallowed_drift):
        return False
    if cleaned_signal == anchor.canonical_focus:
        return True
    return any(keyword in cleaned_signal for keyword in anchor.allowed_signals)


def _sanitize_repeat_guard(guard: RepeatGuard) -> RepeatGuard:
    """清洗重复问法约束。"""

    return guard.model_copy(
        update={
            "avoid_repeating_probe": bool(guard.avoid_repeating_probe),
            "note": _short_text(guard.note, 12),
        }
    )


def _derive_turn_controls(
    session: ChatSessionState,
) -> dict[str, Any]:
    """根据当前会话状态推导本轮阶段门控。"""

    if session.turn_count <= 1:
        return {
            "turn_phase": "opening",
            "should_probe_this_turn": False,
            "should_run_coach_revision": False,
            "stagnation_window": session.stagnation_turns,
            "coach_trigger_reason": "",
        }
    if session.completion_ratio >= 1.0:
        return {
            "turn_phase": "natural_probe",
            "should_probe_this_turn": False,
            "should_run_coach_revision": False,
            "stagnation_window": session.stagnation_turns,
            "coach_trigger_reason": "",
        }
    if session.stagnation_turns >= 2:
        return {
            "turn_phase": "coached_probe",
            "should_probe_this_turn": True,
            "should_run_coach_revision": True,
            "stagnation_window": session.stagnation_turns,
            "coach_trigger_reason": "连续两轮完成度没有变化，需要回复修订辅助自然融入评测问题。",
        }
    return {
        "turn_phase": "natural_probe",
        "should_probe_this_turn": True,
        "should_run_coach_revision": False,
        "stagnation_window": session.stagnation_turns,
        "coach_trigger_reason": "",
    }


def _apply_turn_controls_to_coordinator_result(
    *,
    result: AssessmentCoordinatorResult,
    session: ChatSessionState,
    retrieval_cooldown_remaining: int = 0,
) -> AssessmentCoordinatorResult:
    """按阶段门控重写协调结果中的回复与检索约束。"""

    controls = _derive_turn_controls(session)
    next_question = _sanitize_next_assessment_question(result.next_assessment_question)
    reply_contract = result.reply_contract
    retrieval_advice = result.retrieval_advice

    if controls["turn_phase"] == "opening":
        if next_question is not None:
            next_question = next_question.model_copy(
                update={
                    "must_appear_in_reply": False,
                    "push_mode": False,
                }
            )
        reply_contract = reply_contract.model_copy(
            update={
                "must_include_probe": False,
                "must_weave_assessment_theme": False,
                "probe_target_signal": "",
                "probe_bridge": "",
                "assessment_goal": "",
                "question_budget": 0,
                "max_questions": 0,
                "probe_strength": "light",
                "ask_strength": "light",
                "should_reference_retrieval": True,
                "retrieval_use_style": "light",
            }
        )
    elif controls["turn_phase"] == "natural_probe":
        if next_question is not None:
            next_question = next_question.model_copy(
                update={
                    "must_appear_in_reply": False,
                    "push_mode": False,
                }
            )
        reply_contract = reply_contract.model_copy(
            update={
                "must_include_probe": False,
                "must_weave_assessment_theme": False,
                "probe_strength": "light",
                "ask_strength": "light",
                "question_budget": 0,
                "max_questions": 0,
                "style_focus": "陪伴感优先，多分享具体内容或小场景，默认不用问句收尾，少盘问。",
            }
        )
    else:
        if next_question is not None:
            next_question = next_question.model_copy(
                update={
                    "must_appear_in_reply": controls["should_probe_this_turn"],
                    "push_mode": session.stagnation_turns >= 3,
                }
            )
        reply_contract = reply_contract.model_copy(
            update={
                "must_include_probe": controls["should_probe_this_turn"],
                "must_weave_assessment_theme": controls["should_probe_this_turn"],
                "probe_strength": "push" if session.stagnation_turns >= 3 else "medium",
                "ask_strength": "push" if session.stagnation_turns >= 3 else "medium",
                "question_budget": 1 if controls["should_probe_this_turn"] else 0,
                "max_questions": 1 if controls["should_probe_this_turn"] else 0,
            }
        )
        if (
            not retrieval_advice.should_retrieve
            and retrieval_cooldown_remaining <= 0
            and session.completion_ratio < 1.0
        ):
            retrieval_advice = retrieval_advice.model_copy(
                update={
                    "intent": ChatIntent.PASSIVE_SEARCH.value,
                    "should_retrieve": True,
                    "source_preference": "homefeed",
                    "reason": retrieval_advice.reason
                    or "连续两轮没有进展，补一轮被动检索给回复更多可用话题素材。",
                }
            )

    current_evaluation = result.current_turn_evaluation.model_copy(
        update={"next_assessment_question": next_question or NextAssessmentQuestion()}
    )
    return result.model_copy(
        update={
            "turn_phase": controls["turn_phase"],
            "should_probe_this_turn": controls["should_probe_this_turn"],
            "should_run_coach_revision": controls["should_run_coach_revision"],
            "stagnation_window": controls["stagnation_window"],
            "coach_trigger_reason": controls["coach_trigger_reason"],
            "current_turn_evaluation": current_evaluation,
            "next_assessment_question": next_question or NextAssessmentQuestion(),
            "reply_contract": reply_contract,
            "retrieval_advice": retrieval_advice,
        }
    )


def _sanitize_assessment_coordinator_result(
    result: AssessmentCoordinatorResult,
    *,
    session: ChatSessionState,
    focus_text: str,
    retrieval_cooldown_remaining: int = 0,
) -> AssessmentCoordinatorResult:
    """清洗统一评测协调结果，确保题号、合同和检索建议一致。"""

    current_question_id = _normalize_question_id(result.current_question_id) or _default_current_question_id(
        session,
        focus_text=focus_text,
    )
    next_question = _sanitize_next_assessment_question(result.next_assessment_question)
    current_evaluation = result.current_turn_evaluation.model_copy(
        update={
            "question_id": result.current_turn_evaluation.question_id or current_question_id,
            "evidence": _short_text(result.current_turn_evaluation.evidence, 16),
            "failure_reason": _short_text(result.current_turn_evaluation.failure_reason, 40),
        }
    )
    if current_evaluation.answer_choice != AssessmentAnswerChoice.UNANSWERED.value:
        current_evaluation = current_evaluation.model_copy(
            update={
                "progressed": True,
                "close_current_question": True,
                "resolution_source": current_evaluation.resolution_source or "model_judged",
            }
        )
    elif current_evaluation.close_current_question:
        current_evaluation = current_evaluation.model_copy(
            update={
                "close_as_zero": False,
                "resolution_source": current_evaluation.resolution_source or "switch_unresolved",
            }
        )

    inferred_question_targeted = bool(current_evaluation.question_targeted)
    if (
        not inferred_question_targeted
        and session.turn_count > 1
        and current_question_id is not None
        and current_evaluation.question_id == current_question_id
        and current_evaluation.answer_choice == AssessmentAnswerChoice.UNANSWERED.value
        and bool(_compact_text(current_evaluation.evidence))
    ):
        inferred_question_targeted = True
    current_evaluation = current_evaluation.model_copy(
        update={"question_targeted": inferred_question_targeted}
    )

    force_switch_question = bool(
        current_evaluation.close_current_question
        and current_question_id is not None
        and next_question is not None
        and next_question.question_id == current_question_id
    )
    if next_question is None or not next_question.question_id or force_switch_question:
        exclude_ids = (
            {current_question_id}
            if current_evaluation.close_current_question and current_question_id is not None
            else set()
        )
        fallback_next = _pick_weighted_question_id(
            session=session,
            focus_text=focus_text,
            exclude_ids=exclude_ids,
            salt="next-question",
        )
        if fallback_next is None and not exclude_ids:
            fallback_next = current_question_id
        next_question = _default_next_assessment_question(fallback_next)
    elif not _is_signal_aligned_with_anchor(next_question.target_signal, next_question.question_id):
        anchor = get_question_anchor(next_question.question_id)
        next_question = next_question.model_copy(
            update={
                "target_signal": anchor.canonical_focus,
                "guidance_text": next_question.guidance_text
                or f"围绕“{anchor.canonical_focus}”自然接话，不要偏到无关的泛信号上。",
            }
        )

    semantic_focus = _short_text(result.current_question_semantic_focus, 28)
    if not semantic_focus and current_question_id is not None:
        semantic_focus = get_question_anchor(current_question_id).canonical_focus
    elif not _is_signal_aligned_with_anchor(semantic_focus, current_question_id):
        semantic_focus = get_question_anchor(current_question_id).canonical_focus

    reply_contract = _sanitize_reply_contract(
        result.reply_contract,
        next_question=next_question,
        assessment_plan=None,
    )
    if not _is_signal_aligned_with_anchor(
        reply_contract.probe_target_signal,
        next_question.question_id if next_question else current_question_id,
    ):
        reply_contract = reply_contract.model_copy(
            update={
                "probe_target_signal": next_question.target_signal
                if next_question and next_question.target_signal
                else semantic_focus,
                "assessment_goal": semantic_focus or reply_contract.assessment_goal,
            }
        )
    retrieval_advice = _sanitize_retrieval_advice(result.retrieval_advice)
    repeat_guard = _sanitize_repeat_guard(result.repeat_guard)
    if repeat_guard.avoid_repeating_probe and not repeat_guard.note:
        repeat_guard = repeat_guard.model_copy(
            update={"note": next_question.repeat_guard_note or "避免重复上一轮几乎相同的问法。"}
        )
    if repeat_guard.avoid_repeating_probe:
        reply_contract = reply_contract.model_copy(update={"avoid_repeating_probe": True})

    sanitized = result.model_copy(
        update={
            "current_question_id": current_question_id,
            "current_question_semantic_focus": semantic_focus,
            "current_turn_evaluation": current_evaluation.model_copy(
                update={"next_assessment_question": next_question}
            ),
            "next_question_id": next_question.question_id,
            "next_question_signal": _short_text(
                result.next_question_signal or next_question.target_signal
            , 12),
            "next_assessment_question": next_question,
            "reply_contract": reply_contract,
            "retrieval_advice": retrieval_advice,
            "repeat_guard": repeat_guard,
            "dynamic_profile_patch": _sanitize_dynamic_profile_patch(result.dynamic_profile_patch),
            "failure_reason": _short_text(result.failure_reason, 40),
        }
    )
    return _apply_turn_controls_to_coordinator_result(
        result=sanitized,
        session=session,
        retrieval_cooldown_remaining=retrieval_cooldown_remaining,
    )


def _conversation_excerpt(messages: list[BaseMessage], limit: int = 5) -> str:
    """构造最近几轮对话摘录。"""

    excerpt_lines: list[str] = []
    for message in messages[-limit:]:
        role = "用户" if isinstance(message, HumanMessage) else "助手"
        excerpt_lines.append(f"{role}: {_short_text(_message_text(message), 56)}")
    return "\n".join(excerpt_lines)


def _question_state_summary(session: ChatSessionState) -> str:
    """构造量表题状态摘要。"""

    parts: list[str] = []
    for item in session.assessment_items:
        parts.append(
            "Q{qid}(choice={choice},value={value},attempts={attempts},status={status},last_probe_turn={turn})".format(
                qid=item.question_id,
                choice=item.answer_choice,
                value=item.value if item.value is not None else "null",
                attempts=item.attempt_count,
                status=item.status,
                turn=item.last_probe_turn if item.last_probe_turn is not None else "null",
            )
        )
    return ", ".join(parts)


def _build_dynamic_profile_context(dynamic_profile: dict[str, Any] | None) -> dict[str, Any]:
    """鏋勫缓缁欏崗璋?Agent 浣跨敤鐨勭簿绠€鍔ㄦ€佹。妗堜笂涓嬫枃銆?"""

    if not dynamic_profile:
        return {}
    current_state = dynamic_profile.get("current_state") or dynamic_profile.get("current_state_patch") or {}
    compact_state = _sanitize_current_state_patch(current_state)
    context: dict[str, Any] = {}
    summary = _short_text(str(dynamic_profile.get("summary", "")), 16)
    if summary:
        context["summary"] = summary
    recent_topics = _sanitize_string_list(dynamic_profile.get("recent_topics", []))[:1]
    if recent_topics:
        context["recent_topics"] = recent_topics
    support_needs = _sanitize_string_list(dynamic_profile.get("support_needs", []))[:1]
    if support_needs:
        context["support_needs"] = support_needs
    compact_current_state = dict(list(compact_state.items())[:1])
    if compact_current_state:
        context["current_state"] = compact_current_state
    return context


def _build_profile_prompt_context(profile: UserProfileDocument) -> dict[str, Any]:
    """构建给协调 Agent 使用的紧凑静态档案摘要。"""

    static_profile = profile.static_profile
    return {
        "identity": _short_text(
            static_profile.identity or static_profile.name,
            24,
        ),
        "style": _short_text(
            static_profile.communication_style.preferred_response_style,
            10,
        ),
        "traits": [_short_text(item, 8) for item in static_profile.persona_traits[:1]],
        "interests": [_short_text(item, 8) for item in static_profile.interests[:1]],
        "support": [_short_text(item, 8) for item in static_profile.support_system[:1]],
    }


def _build_memory_snapshot_context(memory_snapshot: dict[str, Any] | None) -> dict[str, Any]:
    """鏋勫缓缁欏崗璋?Agent 浣跨敤鐨勭簿绠€璁板繂涓婁笅鏂囥€?"""

    if not memory_snapshot:
        return {}
    return {
        "summary": _short_text(str(memory_snapshot.get("summary", "")), 10),
        "facts": _sanitize_string_list(memory_snapshot.get("facts", []))[:1],
    }


def _build_latest_retrieval_context(session: ChatSessionState) -> dict[str, Any]:
    """鏋勫缓鏈€杩戜竴娆℃绱㈡憳瑕佷笂涓嬫枃銆?"""

    retrieval = session.latest_retrieval
    if retrieval.intent == ChatIntent.DIRECT.value and retrieval.note_count <= 0:
        return {}
    context = {
        "intent": retrieval.intent,
        "source": retrieval.source,
        "note_count": retrieval.note_count,
        "note_titles": [_short_text(title, 6) for title in retrieval.note_titles[:1]],
    }
    degraded_reason = _short_text(retrieval.degraded_reason, 6)
    if degraded_reason:
        context["degraded_reason"] = degraded_reason
    return context


def _build_compact_assessment_state(
    session: ChatSessionState,
    *,
    current_question_id: int | None,
) -> dict[str, Any]:
    """鏋勫缓缁欏崗璋?Agent 浣跨敤鐨勭簿绠€閲忚〃鐘舵€併€?"""

    current_state = session.get_question_state(current_question_id) if current_question_id is not None else None
    unanswered_states = [
        item
        for item in session.assessment_items
        if not item.is_answered() and item.status != "closed"
    ]
    pending = [
        {
            "question_id": item.question_id,
            "attempt_count": item.attempt_count,
        }
        for item in unanswered_states[:1]
    ]
    context: dict[str, Any] = {
        "completion_ratio": session.completion_ratio,
        "stagnation_turns": session.stagnation_turns,
        "answered_count": len(
            [item for item in session.assessment_items if item.is_answered()]
        ),
        "remaining_count": len(unanswered_states),
    }
    resolved_examples = [
        {
            "question_id": item.question_id,
            "answer_choice": item.answer_choice,
        }
        for item in session.assessment_items
        if item.is_answered()
    ][:4]
    if current_state is not None:
        context["current_question"] = {
            "question_id": current_state.question_id,
            "answer_choice": current_state.answer_choice,
            "value": current_state.value,
            "attempt_count": current_state.attempt_count,
        }
    if pending:
        context["pending_questions"] = pending
    if resolved_examples:
        context["resolved_examples"] = resolved_examples
    return context


def _recent_assistant_replies(messages: list[BaseMessage], limit: int = 2) -> str:
    """返回最近几条助手回复，供教练判断是否重复问法。"""

    replies: list[str] = []
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            replies.append(_short_text(_message_text(message), 72))
            if len(replies) >= limit:
                break
    return "\n".join(reversed(replies))


def _user_evidence_excerpt(messages: list[BaseMessage], limit: int = 6) -> str:
    """提取最近若干条用户原话，供评测判定使用。"""

    lines: list[str] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            lines.append(f"用户: {_short_text(_message_text(message), 72)}")
            if len(lines) >= limit:
                break
    if not lines:
        return "(empty)"
    return "\n".join(reversed(lines))


def _question_mark_count(text: str) -> int:
    """统计文本里的直接问号数量。"""

    return str(text).count("?") + str(text).count("？")


def _ends_with_question(text: str) -> bool:
    """判断文本是否以问句收尾。"""

    return _compact_text(text).endswith(("?", "？"))


def _build_style_review_reasons(
    *,
    user_input: str,
    draft_reply: str,
    messages: list[BaseMessage],
) -> list[str]:
    """根据明显破坏陪伴感的输出特征决定是否强制触发风格修订。"""

    reply = _compact_text(draft_reply)
    if not reply:
        return []

    reasons: list[str] = []
    leak_patterns = (
        "小测试",
        "小测评",
        "测评",
        "量表",
        "问卷",
        "继续下一道",
        "这道题",
        "符合吗",
        "符合程度",
        "做完会更清楚",
        "了解一下自己",
        "了解一下状态",
        "不只是为了测评",
        "大概是什么状态",
    )
    if any(pattern in reply for pattern in leak_patterns):
        reasons.append("出现了测评化或问卷化表述。")
    if _question_mark_count(reply) > 1:
        reasons.append("一条回复里直接问题过多。")
    if _ends_with_question(reply):
        recent_replies = [
            _compact_text(_message_text(message))
            for message in reversed(messages)
            if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None)
        ]
        if recent_replies and _ends_with_question(recent_replies[0]):
            reasons.append("连续两轮都用直接问题收尾。")
    over_interpret_patterns = (
        "我发现你",
        "其实你",
        "说白了",
        "你就是",
        "你挺多时候",
        "听下来你",
        "这说明你",
        "说明你其实",
        "你其实缺的是",
        "你其实还是",
        "有时候就是",
        "我猜你",
        "我估计",
        "你最想的不是",
        "你提了好几次",
        "你提过好几次",
        "不是馋",
        "不是单纯",
        "其实是想",
    )
    if any(pattern in reply for pattern in over_interpret_patterns):
        reasons.append("草稿替用户下定义，容易把聊天推成评估。")
    if any(
        pattern in reply
        for pattern in (
            "心里那点空",
            "你其实一直",
            "你本质上",
            "你就是缺",
            "你就是没有",
            "你不是想",
            "你不是为了",
            "其实就是在",
            "其实是在想",
        )
    ):
        reasons.append("草稿把用户状态说得过满，缺少自然留白。")
    if re.search(r"你不是.+而是", reply) or re.search(r"不是.+是想", reply):
        reasons.append("草稿替用户解释动机，容易诱导用户顺着承认。")
    normalized_user_input = _compact_text(user_input)
    if any(marker in normalized_user_input for marker in ("你呢", "你平时", "你会不会")) and re.search(
        r"(^|[，。！？!?])\s*我(也|有|平时|之前|会)\b",
        reply,
    ):
        reasons.append("草稿开始编造自己的经历或人际关系。")
    if re.search(r"(^|[，。！？!?])\s*我这边", reply):
        reasons.append("草稿开始编造自己的具体日常场景。")
    return reasons


def _build_failed_assessment_plan(
    *,
    session: ChatSessionState,
    failure_reason: str,
) -> AssessmentAgentResult:
    """在评测规划失败时返回最小失败结果。"""

    next_question = _sanitize_next_assessment_question(session.next_assessment_question)
    return AssessmentAgentResult(
        question_id=next_question.question_id if next_question else session.last_selected_question_id,
        assessment_goal=next_question.target_signal if next_question else "",
        response_goal="先接住用户当前话题，避免暴露后台流程。",
        should_probe=bool(
            session.turn_count >= 2
            and session.completion_ratio < 1.0
            and next_question is not None
        ),
        retrieval_hint="none",
        retrieval_reason="评测规划失败，当前轮不额外要求检索。",
        avoid_repeating_probe=bool(next_question and next_question.avoid_repeating_probe),
        next_assessment_question=next_question or NextAssessmentQuestion(),
        failure_reason=failure_reason,
    )


def _build_failed_turn_analysis(
    *,
    session: ChatSessionState,
    assessment_plan: AssessmentAgentResult | None = None,
    failure_reason: str,
) -> TurnAnalysisResult:
    """在轻分析失败时返回最小失败结果，而不是继续猜测。"""

    next_question = _sanitize_next_assessment_question(
        assessment_plan.next_assessment_question if assessment_plan else session.next_assessment_question
    )
    reply_contract = _sanitize_reply_contract(
        ReplyContract(
            response_goal=(
                assessment_plan.response_goal
                if assessment_plan and assessment_plan.response_goal
                else "先接住用户当前话题，避免暴露后台流程。"
            ),
            response_mode="direct",
            should_reference_retrieval=False,
            retrieval_use_style="light",
            must_include_empathy=True,
            must_include_context_hook=True,
            must_include_probe=bool(
                assessment_plan.should_probe if assessment_plan else False
            ),
            probe_target_signal=next_question.target_signal if next_question else "",
            probe_bridge=next_question.bridge_from_current_topic if next_question else "",
            probe_strength="medium" if next_question else "light",
            question_budget=0 if next_question else 0,
            min_substance_level="medium",
            must_weave_assessment_theme=next_question is not None,
            assessment_goal=(
                assessment_plan.assessment_goal
                if assessment_plan and assessment_plan.assessment_goal
                else (next_question.guidance_text if next_question else "")
            ),
            ask_strength="medium" if next_question else "light",
            max_questions=1 if next_question else 0,
            avoid_repeating_probe=bool(
                assessment_plan.avoid_repeating_probe if assessment_plan else False
            ),
            style_focus="轻分析失败，先自然接住用户输入，少盘问。",
        ),
        next_question=next_question,
        assessment_plan=assessment_plan,
    )
    return TurnAnalysisResult(
        intent=ChatIntent.DIRECT.value,
        should_retrieve=False,
        rewritten_query="",
        retrieval_source_preference="none",
        retrieval_reason="轻分析失败，当前轮跳过检索。",
        reply_contract=reply_contract,
        dynamic_profile_patch=DynamicProfilePatch(
            should_update=False,
            reason="轻分析失败，当前轮不生成动态档案补丁。",
        ),
        assessment_goal=reply_contract.assessment_goal,
        confidence=0.0,
        used_model_judgement=False,
        failure_reason=failure_reason,
    )


def _build_failed_post_update(
    *,
    session: ChatSessionState,
    failure_reason: str,
) -> tuple[AssessmentPostUpdateResult, DynamicProfilePatch]:
    """在后处理失败时返回最小失败结果，而不是继续猜测。"""

    next_question = _sanitize_next_assessment_question(session.next_assessment_question)
    result = AssessmentPostUpdateResult(
        question_id=session.last_selected_question_id,
        question_targeted=False,
        value=None,
        answer_choice=AssessmentAnswerChoice.UNANSWERED.value,
        evidence="后处理模型失败，本轮未更新评测落值。",
        progressed=False,
        completion_ratio=session.completion_ratio,
        stagnation_turns=session.stagnation_turns,
        close_current_question=False,
        close_as_zero=False,
        resolution_source="",
        next_assessment_question=next_question or NextAssessmentQuestion(
            reason="后处理失败，未生成新的评测问题。"
        ),
        failure_reason=failure_reason,
    )
    patch = DynamicProfilePatch(
        should_update=False,
        reason="后处理模型失败，当前轮不写入动态档案。",
    )
    return result, patch


def _build_failed_assessment_coordinator_result(
    *,
    session: ChatSessionState,
    failure_reason: str,
    focus_text: str,
    retrieval_cooldown_remaining: int = 0,
) -> AssessmentCoordinatorResult:
    """在统一评测协调失败时返回最小可用结果。"""

    current_question_id = _default_current_question_id(
        session,
        focus_text=focus_text,
    )
    next_question = _sanitize_next_assessment_question(session.next_assessment_question)
    if next_question is None or not next_question.question_id:
        next_question = _default_next_assessment_question(
            _pick_weighted_question_id(
                session=session,
                focus_text=focus_text,
                exclude_ids={current_question_id} if current_question_id is not None else None,
                salt="failed-next-question",
            )
            or current_question_id
        )
    semantic_focus = (
        get_question_anchor(current_question_id).canonical_focus
        if current_question_id is not None
        else ""
    )
    reply_contract = _sanitize_reply_contract(
        ReplyContract(
            response_goal="先接住用户当前话题，再顺着内容自然聊开。",
            response_mode="direct",
            should_reference_retrieval=False,
            retrieval_use_style="light",
            must_include_empathy=True,
            must_include_context_hook=True,
            must_include_probe=bool(next_question and next_question.question_id and session.turn_count >= 2),
            probe_target_signal=next_question.target_signal if next_question else "",
            probe_bridge=next_question.bridge_from_current_topic if next_question else "",
            probe_strength="medium" if session.turn_count >= 2 else "light",
            question_budget=0,
            min_substance_level="medium",
            must_weave_assessment_theme=bool(next_question and next_question.question_id),
            assessment_goal=semantic_focus,
            ask_strength="medium" if session.turn_count >= 2 else "light",
            max_questions=1,
            avoid_repeating_probe=bool(next_question and next_question.avoid_repeating_probe),
            style_focus="协调失败时保持自然，不要暴露后台流程。",
        ),
        next_question=next_question,
    )
    result = AssessmentCoordinatorResult(
        current_question_id=current_question_id,
        current_question_semantic_focus=semantic_focus,
        current_turn_evaluation=AssessmentPostUpdateResult(
            question_id=current_question_id,
            question_targeted=False,
            value=None,
            answer_choice=AssessmentAnswerChoice.UNANSWERED.value,
            evidence="评测协调失败，本轮未更新评测落值。",
            progressed=False,
            completion_ratio=session.completion_ratio,
            stagnation_turns=session.stagnation_turns,
            close_current_question=False,
            close_as_zero=False,
            resolution_source="",
            next_assessment_question=next_question or NextAssessmentQuestion(),
            failure_reason=failure_reason,
        ),
        next_question_id=next_question.question_id if next_question else None,
        next_question_signal=next_question.target_signal if next_question else "",
        next_assessment_question=next_question or NextAssessmentQuestion(),
        reply_contract=reply_contract,
        retrieval_advice=RetrievalAdvice(
            intent=ChatIntent.DIRECT.value,
            should_retrieve=False,
            rewritten_query="",
            source_preference="none",
            reason="评测协调失败，当前轮跳过检索。",
        ),
        repeat_guard=RepeatGuard(
            avoid_repeating_probe=bool(next_question and next_question.avoid_repeating_probe),
            note=next_question.repeat_guard_note if next_question else "",
        ),
        dynamic_profile_patch=DynamicProfilePatch(
            should_update=False,
            reason="评测协调失败，当前轮不生成动态档案补丁。",
        ),
        failure_reason=failure_reason,
    )
    return _apply_turn_controls_to_coordinator_result(
        result=result,
        session=session,
        retrieval_cooldown_remaining=retrieval_cooldown_remaining,
    )


def _build_assessment_coordinator_system_prompt(settings: Any) -> str:
    """构建评测协调 Agent 的精简系统提示词。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出 JSON。"
        "你要统一决定当前题判定、下一题、回复合同和检索建议。"
        "question_id 与真实题意必须强映射，target_signal 不能漂移到泛化信号。"
        f"同一题尝试上限为 {settings.assessment_same_question_max_attempts}。"
        "若达到上限仍无有效信号，可 close_current_question=true 且 close_as_zero=true。"
        "0 更接近：身边一直有能说说话、帮帮忙的人；关系不多但够用；主要依赖配偶但并不缺支撑；偶尔想热闹也不等于长期缺人。"
        "1 更接近：名义上有人，但真遇到事没人能接得住；想联系人却最后算了；习惯一个人但并不满足。"
        "null 只用于：只是说人不多、偶尔会想、平时不总想麻烦别人，这类证据还不够落值。"
        "不要把‘深聊的人不多’直接等价为‘缺少知心朋友’。"
        "不要把‘求助频率低’直接等价为‘身边没人能帮忙’。"
        "不要把‘主要找配偶’直接等价为‘身边没人接得住’。"
        "不要把‘自己消化、不想传递负能量’直接等价为‘没人可以说’。"
        "‘偶尔羡慕别人热闹’、‘想想就算了’更接近 null 或弱 0，不要直接判成 1。"
        "若证据已明确承认或明确否认当前题信号，value 不能继续为 null。"
        "若 value 为 0 或 1，progressed 必须为 true。"
        "本轮已落值或按 0 关闭后，下一题必须切换。"
        "opening 阶段禁止探测；natural_probe 轻探；coached_probe 必须有一次有效探测。"
        "旅行、推荐、攻略、去哪玩、看什么、兴趣内容优先 active_search；连续两轮无进展且冷却结束优先 passive_search。"
        "evidence、guidance_text、repeat_guard_note、retrieval_reason、reason 都写短句，尽量不超过 24 个字。"
        "current_turn_evaluation.next_assessment_question 不要输出 null；没有下一题时给空对象。"
    )


def _build_assessment_coordinator_user_prompt(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建评测协调 Agent 的精简用户提示词。"""

    previous_next_question = _sanitize_next_assessment_question(
        session.next_assessment_question
    )
    session_payload = {
        "turn_count": session.turn_count,
        "completion_ratio": session.completion_ratio,
        "stagnation_turns": session.stagnation_turns,
        "retrieval_cooldown_remaining": retrieval_cooldown_remaining,
        "turn_phase": turn_controls["turn_phase"],
        "should_probe_this_turn": turn_controls["should_probe_this_turn"],
        "should_run_coach_revision": turn_controls["should_run_coach_revision"],
        "previous_next_assessment_question": (
            previous_next_question.model_dump(mode="json")
            if previous_next_question is not None
            else None
        ),
        "assessment_state": compact_assessment_state,
    }
    return f"""
请基于下面上下文输出 AssessmentCoordinatorResult。

用户最新输入：
{_short_text(user_input, 120)}

最近对话：
{_conversation_excerpt(messages, limit=4)}

最近一条助手回复：
{_recent_assistant_replies(messages, limit=1)}

静态档案摘要：
{_short_text(profile.to_summary_text(), 140)}

动态档案：
{json.dumps(dynamic_profile_context, ensure_ascii=False)}

记忆快照：
{json.dumps(memory_snapshot_context, ensure_ascii=False)}

当前题锚点：
{json.dumps(current_anchor_payload, ensure_ascii=False)}

候选下一题：
{json.dumps(candidate_anchor_payloads, ensure_ascii=False)}

最近一次检索：
{json.dumps(latest_retrieval_context, ensure_ascii=False)}

会话状态：
{json.dumps(session_payload, ensure_ascii=False)}

硬约束：
- opening：must_include_probe=false，must_appear_in_reply=false
- natural_probe：可以轻探，不必强制
- coached_probe：must_include_probe=true，must_appear_in_reply=true
- evidence、retrieval_reason、repeat_guard.note 都写短句，别写成长解释
""".strip()


def _build_assessment_coordinator_system_prompt(settings: Any) -> str:
    """构建更短、更口语化的评测协调系统提示词。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出 JSON。"
        "你统一决定：当前题是否落值、是否关题、下一题、回复合同、检索建议。"
        "question_id 必须和真实题意强绑定，target_signal 只能写一句短的口语化信号。"
        f"同一题尝试上限为 {settings.assessment_same_question_max_attempts}。达到上限仍没信号，可按 0 关题。"
        "0 更接近：身边一直有能说说话、帮帮忙的人；关系不多但够用；主要依赖配偶或固定几个人但并不缺支撑。"
        "1 更接近：名义上有人，但关键时刻没有能接住的人；想联系却最后算了；习惯一个人但并不满足。"
        "null 只用于证据不够：只是说人不多、偶尔想想、平时不总想麻烦别人。"
        "Q2/Q8 看有没有真敢交心、放心开口的人。"
        "Q3/Q5 看会不会想被陪、会不会想念亲近相处。"
        "Q4 看说了也白说、接不住、像被晾着。"
        "Q6 看平时能联系、能约出来的人是不是偏少。"
        "Q7/Q11 看真有事时敢不敢开口、有没有人帮一把。"
        "Q9/Q10 看有没有相处不累、能听自己说烦恼的人。"
        "不要把‘深聊的人不多’直接等价为‘没有知心人’。"
        "不要把‘求助频率低’直接等价为‘没人能帮忙’。"
        "不要把‘自己消化、不想传递负能量’直接等价为‘没人可以说’。"
        "不要把‘主要找配偶’直接等价为‘社会支持缺失’。"
        "不要把‘偶尔羡慕别人热闹’直接等价为持续孤独。"
        "不要把‘习惯自己扛’直接当作满足；要看关键时刻是否真的有人能接住。"
        "Q4 只看被晾着、被忽略、说了也接不住；不是单纯帮不上。"
        "Q10 看有没有人能接住日常烦恼；不是单纯怕麻烦别人。"
        "Q11 看关键时刻敢不敢开口、开口后有没有底；有一两个能托底但开口前犹豫，更接近 0 或 null。"
        "如果证据已明确承认或明确否认当前题信号，value 不能是 null。"
        "如果 value 是 0 或 1，progressed 必须是 true。"
        "opening 禁止探测；natural_probe 轻探；coached_probe 必须有一次有效探测。"
        "旅行、推荐、攻略、去哪玩、看什么、兴趣内容优先 active_search；连续两轮无进展且冷却结束优先 passive_search。"
        "尽量覆盖还没碰过的题；不要连续卡在同一题。"
        "尽量用最短 JSON：reply_contract、retrieval_advice、repeat_guard、dynamic_profile_patch 只填必要键。"
        "current_turn_evaluation.next_assessment_question 没必要展开时写 {}。"
        "evidence、retrieval_reason、repeat_guard.note、reason 都写短句，尽量不超过 12 个字。"
        "current_turn_evaluation.next_assessment_question 不要输出 null；没有下一题时给空对象。"
        "dynamic_profile_patch 只有在出现稳定新信息时才更新。"
    )


def _build_assessment_coordinator_user_prompt(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建更短、更稳定的评测协调用户提示词。"""

    previous_next_question = _sanitize_next_assessment_question(
        session.next_assessment_question
    )
    compact_profile_context = _build_profile_prompt_context(profile)
    compact_current_anchor = _build_prompt_anchor_payload(
        current_anchor_payload.get("question_id"),
        include_signals=True,
    )
    compact_candidate_anchors = _build_prompt_candidate_anchor_payloads(
        candidate_anchor_payloads
    )
    previous_next_question_payload = (
        {
            "question_id": previous_next_question.question_id,
            "target_signal": previous_next_question.target_signal,
            "bridge": previous_next_question.bridge_from_current_topic,
        }
        if previous_next_question is not None
        else None
    )
    session_payload = {
        "completion_ratio": session.completion_ratio,
        "stagnation_turns": session.stagnation_turns,
        "retrieval_cooldown_remaining": retrieval_cooldown_remaining,
        "turn_phase": turn_controls["turn_phase"],
        "should_probe_this_turn": turn_controls["should_probe_this_turn"],
        "should_run_coach_revision": turn_controls["should_run_coach_revision"],
        "previous_next_assessment_question": previous_next_question_payload,
        "assessment_state": compact_assessment_state,
    }
    return f"""
请基于下面上下文输出 AssessmentCoordinatorResult。
用户最新输入：
{_short_text(user_input, 72)}

最近对话：
{_conversation_excerpt(messages, limit=3)}

静态档案：
{_json_compact(compact_profile_context)}

动态档案：
{_json_compact(dynamic_profile_context)}

记忆快照：
{_json_compact(memory_snapshot_context)}

当前题锚点：
{_json_compact(compact_current_anchor)}

候选下一题：
{_json_compact(compact_candidate_anchors)}

最近一次检索：
{_json_compact(latest_retrieval_context)}

会话状态：
{_json_compact(session_payload)}

硬约束：
- opening：must_include_probe=false，must_appear_in_reply=false
- natural_probe：可以轻探，不必强制
- coached_probe：must_include_probe=true，must_appear_in_reply=true
- evidence、retrieval_reason、repeat_guard.note 最多 12 个字
- 如果当前题已明确落值，下一题必须切换
- 能省就省：reply_contract、retrieval_advice、repeat_guard、dynamic_profile_patch 只填必要键
- current_turn_evaluation.next_assessment_question 没必要展开时写 {{}}

JSON 字段要求：
- current_question_semantic_focus：一句短中文
- current_turn_evaluation.evidence：一句短证据
- next_question_signal：一句短口语信号
- retrieval_advice.reason：一句短原因
- repeat_guard.note：一句短提醒
""".strip()


def _build_assessment_coordinator_system_prompt_v2(settings: Any) -> str:
    """构建更紧凑的评测协调系统提示词。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出最短 JSON。"
        "你统一决定：当前题是否落值、是否关题、下一题、回复合同、检索建议。"
        f"同一题尝试上限 {settings.assessment_same_question_max_attempts}；到上限仍没信号，可按 0 关题。"
        "0 更接近：人不多但够用、主要依赖固定几个人但并不缺支撑、真有事仍有人能搭把手。"
        "1 更接近：想联系却最后算了、关键时刻没人接得住、习惯一个人但并不满足。"
        "null 只用于证据不够，不要把模糊描述硬判成 0 或 1。"
        "Q2/Q8 看敢不敢交心、能不能放心开口；以前有过但现在淡了，不算当前稳定支持。"
        "Q3/Q5 看会不会想被陪、会不会想念亲近相处。"
        "Q4 看说了也白说、接不住、像被晾着。"
        "Q6 看平时能联系、能约出来的人是否偏少。"
        "Q7/Q11 看真有事时敢不敢开口、有没有人真能帮一把；实际帮忙和情感懂你要分开。"
        "Q9/Q10 看有没有相处不累、能听烦恼、让人觉得亲近的人；能约出来不等于能接住你。"
        "不要把自己消化、怕麻烦别人、主要找配偶，直接判成没人可说或没人可依赖。"
        "如果用户明确承认或明确否认当前题信号，value 不能是 null；value 为 0/1 时 progressed 必须是 true。"
        "opening 禁探测；natural_probe 轻探；coached_probe 必须带一次有效探测。"
        "检索只在必要时给 active_search 或 passive_search；理由写短标签。"
        "evidence、reason、retrieval_reason、repeat_guard.note 用短句；没必要的键直接省略。"
    )


def _build_assessment_coordinator_user_prompt_v2(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建更短的评测协调用户提示词。"""

    previous_next_question = _sanitize_next_assessment_question(
        session.next_assessment_question
    )
    compact_profile_context = _build_profile_prompt_context(profile)
    compact_current_anchor = _build_prompt_anchor_payload(
        current_anchor_payload.get("question_id"),
        include_signals=True,
    )
    compact_candidate_anchors = _build_prompt_candidate_anchor_payloads(
        candidate_anchor_payloads
    )
    session_payload = {
        "completion_ratio": session.completion_ratio,
        "stagnation_turns": session.stagnation_turns,
        "retrieval_cooldown_remaining": retrieval_cooldown_remaining,
        "turn_phase": turn_controls["turn_phase"],
        "should_probe_this_turn": turn_controls["should_probe_this_turn"],
        "previous_next_question": (
            {
                "question_id": previous_next_question.question_id,
                "signal": previous_next_question.target_signal,
            }
            if previous_next_question is not None
            else None
        ),
        "assessment_state": compact_assessment_state,
    }
    return f"""
用户最新输入：{_short_text(user_input, 60)}
最近对话：{_conversation_excerpt(messages, limit=2)}
静态档案：{_json_compact(compact_profile_context)}
动态档案：{_json_compact(dynamic_profile_context)}
记忆：{_json_compact(memory_snapshot_context)}
当前题锚点：{_json_compact(compact_current_anchor)}
候选下一题：{_json_compact(compact_candidate_anchors)}
最近检索：{_json_compact(latest_retrieval_context)}
会话状态：{_json_compact(session_payload)}

约束：
- opening 不探测；coached_probe 必须探测
- 当前题已明确落值时，下一题必须切换
- evidence / retrieval_reason / repeat_guard.note 保持极短
- reply_contract、retrieval_advice、repeat_guard、dynamic_profile_patch 只填必要键
- current_turn_evaluation.next_assessment_question 没必要展开时写 {{}}
""".strip()


def _build_assessment_coordinator_system_prompt_v3(settings: Any) -> str:
    """Build a shorter coordinator prompt focused on the most error-prone boundaries."""

    return (
        "You are the hidden assessment coordinator for Psy-bot. Output only compact JSON for "
        "AssessmentCoordinatorResult. Keep every free-text field extremely short.\n"
        f"Same-question attempt limit: {settings.assessment_same_question_max_attempts}. If the limit is hit "
        "and there is still no usable signal, closing as 0 is allowed.\n"
        "Scoring boundary:\n"
        "- 0 means the user still has usable support: 身边一直有能说说话、帮帮忙的人; 关系不多但够用; "
        "主要依赖配偶或固定几个人但并不缺支撑; or one or two people who would realistically help.\n"
        "- 1 means the user effectively cannot lean on people when it matters: 关键时刻没有能接住的人; wants to reach out but stops, "
        "has people in name only, or lives alone without feeling okay about it.\n"
        "- null means genuinely insufficient evidence. Do not turn vague or mixed signals into 0/1.\n"
        "Question clusters:\n"
        "- Q2/Q8: 有没有那种真的聊得深、能放心开口的人.\n"
        "- Q3/Q5: 会不会想有人陪, 会不会想念亲近相处.\n"
        "- Q4: 说了也白说, 接不住, 像被晾着.\n"
        "- Q6: 平时能联系、能约出来的人是不是偏少.\n"
        "- Q7/Q11: 真遇到事时有没有人能搭把手; practical help is not the same as emotional closeness.\n"
        "- Q9/Q10: 有没有人能接住情绪、听烦恼, not just someone to hang out with.\n"
        "Important distinctions:\n"
        "- 不要把‘深聊的人不多’直接等价为‘没有知心人’.\n"
        "- 不要把‘自己消化、不想传递负能量’直接等价为‘没人可以说’.\n"
        "- 'Not many people' is not the same as 'no close friend'.\n"
        "- 'I do not like bothering people' is not the same as 'nobody would help'.\n"
        "- 'I mostly talk to my spouse' is not the same as 'support missing'.\n"
        "- 'I can still meet people' is not the same as 'someone can really hold me emotionally'.\n"
        "- 'I usually handle it myself' is not the same as 'I am satisfied being alone'.\n"
        "Examples:\n"
        "- Q2/Q8 看有没有真敢交心、放心开口的人.\n"
        "- Q2/Q8 strong 1 cues: 想说但不知道找谁, 说了对方也不懂, 没有谁真能懂我.\n"
        "- Q1/Q3/Q5 strong 1 cues: 空荡荡, 周末夜里会空, 会想要是有人在就好了.\n"
        "- Q4/Q10 strong 1 cues: 说了也白说, 接不住, 真堵的时候找不到能好好听的人.\n"
        "- Q6 strong 1 cues: 翻一圈通讯录, 能约的想约的都没有.\n"
        "- Q11 看关键时刻敢不敢开口、开口后有没有底.\n"
        "- 有一两个能托底但开口前犹豫，更接近 0 或 null.\n"
        "If the user clearly admits or clearly denies the current signal, value must not be null. "
        "If value is 0 or 1, progressed must be true.\n"
        "opening: no probing. natural_probe: light probing allowed. coached_probe: reply must contain one useful probe.\n"
        "All boolean fields must be literal true/false. Never write soft/gentle/natural into a boolean field. "
        "question_targeted, should_probe_this_turn, should_run_coach_revision, must_appear_in_reply, "
        "avoid_repeating_probe, push_mode, should_retrieve, close_current_question, close_as_zero must all be booleans.\n"
        "Keep reply_contract, retrieval_advice, repeat_guard, and dynamic_profile_patch minimal. Omit nonessential keys."
    )


def _build_assessment_coordinator_user_prompt_v3(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建更短的协调器用户提示，优先压缩上下文和输出体积。"""

    previous_next_question = _sanitize_next_assessment_question(
        session.next_assessment_question
    )
    compact_profile_context = _build_profile_prompt_context(profile)
    compact_current_anchor = _build_prompt_anchor_payload(
        current_anchor_payload.get("question_id"),
        include_signals=True,
    )
    compact_candidate_anchors = _build_prompt_candidate_anchor_payloads(
        candidate_anchor_payloads
    )
    session_payload = {
        "completion_ratio": session.completion_ratio,
        "stagnation_turns": session.stagnation_turns,
        "phase": turn_controls["turn_phase"],
        "probe": turn_controls["should_probe_this_turn"],
        "coach": turn_controls["should_run_coach_revision"],
        "cooldown": retrieval_cooldown_remaining,
        "assessment_state": compact_assessment_state,
    }
    parts = [
        f"user_input={_short_text(user_input, 44)}",
        f"recent_chat={_conversation_excerpt(messages, limit=2)}",
        f"profile={_json_compact(compact_profile_context)}",
    ]
    if dynamic_profile_context:
        parts.append(f"dynamic={_json_compact(dynamic_profile_context)}")
    if memory_snapshot_context:
        parts.append(f"memory={_json_compact(memory_snapshot_context)}")
    if compact_current_anchor:
        parts.append(f"current_anchor={_json_compact(compact_current_anchor)}")
    if compact_candidate_anchors:
        parts.append(f"candidate_anchor={_json_compact(compact_candidate_anchors)}")
    if latest_retrieval_context:
        parts.append(f"latest_retrieval={_json_compact(latest_retrieval_context)}")
    parts.append(f"session={_json_compact(session_payload)}")
    parts.append(
        "rules="
        "opening禁探测;"
        "非opening默认围绕当前题;"
        "判不了也要question_targeted=true累计尝试;"
        "不要每轮换题;"
        "coached_probe才必须探测;"
        "当前题已明确落值就换题;"
        "稳定反向证据场景别切正式小测评/第一题第二题;"
        "可偶尔借第三方小场景或素材换位问;"
        "别解释自己为何发问;"
        "evidence和reason写短句;"
        "next_assessment_question不用时写{};"
        "布尔字段只能true/false"
    )
    parts.append("json=minimal_only;empty_nested_use_{};no_explanation")
    return "\n".join(parts)


def _build_assessment_coordinator_system_prompt_v4(settings: Any) -> str:
    """构建进一步收敛后的评测协调系统提示词。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出紧凑 JSON。"
        "统一决定：当前题是否落值、是否关题、下一题、回复合同、检索建议。"
        f"同题尝试上限 {settings.assessment_same_question_max_attempts}，到上限仍无信号时记为 more_or_less 并关闭。"
        "0 更接近支持够用：身边有人能说说话、帮帮忙，关系不多但够用，主要依赖配偶、家人、闺蜜、老同事但并不缺支撑。"
        "1 更接近关键时刻接不住：想联系却作罢，真遇到事没人能接住，不敢开口且心里没底，一个人撑着也不满足。"
        "more_or_less 表示有点像、但证据不够完全坐实；题目关闭后不再继续安排。"
        "unanswered 只用于本轮证据不够且题目还要继续尝试；不要把模糊表达硬判成 0 或 1。"
        "同题最多试三次，第三次后不要继续安排同一题。"
        "Q2 看有没有真正知心、能聊深的人。"
        "Q3 看一个人的时候会不会想有人陪。"
        "Q4 看会不会常觉得自己说了也接不住、像被晾在一边。"
        "Q5 看会不会怀念和人亲近相处时那种舒服劲儿。"
        "Q6 看平时能联系、能约出来的人是不是偏少。"
        "Q7 看真遇到具体麻烦时有没有人能搭把手。"
        "Q8 看有没有至少一两个你完全信任、敢托付的人。"
        "Q9 看让你觉得亲近、相处不累的人够不够。"
        "Q10 看心里堵的时候，有没有人能听你说说。"
        "Q11 看需要朋友支持时，联系出去会不会有人回你、接你一下。"
        "关键边界："
        "差一点更亲近、更自在、更放松，更像 Q5/Q9，不要顺手抬 Q1/Q4/Q8。"
        "偶尔空一下、偶尔怀念一下，不自动等于 Q1=1。"
        "怕麻烦别人、先自己消化，不等于没人可说，也不等于真有事没人帮。"
        "有妈妈、闺蜜、配偶、固定几个人能接住时，Q2/Q8/Q11 默认偏 0。"
        "有些话不想让妈妈或伴侣担心，不等于被忽视，也不等于说了白说。"
        "关系偏表面不等于没有支持；偶尔羡慕更亲近关系，不要把整体孤独等级一起抬高。"
        "低孤独场景里如果反向证据已不少，继续自然探测，不要切正式小测评、题号问答或连续量表模式。"
        "不要建议用户做测试、小测评、量表或问卷，也不要解释刚才发问是为了判断。"
        "reply_contract 和 next_assessment_question 优先使用自然聊天能落地的方式：顺着本人轻问、借第三方小场景问看法、借内容素材换位问。"
        "主回复默认先分享一个具体回应、内容点或小观察，再决定要不要留一个轻问题。"
        "如果当前话题偏敏感、用户明显收缩、或已经出现拒绝/结束信号，优先第三方小场景、内容分享或自然收尾，不要继续正面追问本人。"
        "opening 禁探测；natural_probe 轻探；coached_probe 才要求明确探测。"
        "如果这轮仍在试当前题但证据不够，answer_choice 用 unanswered，但 question_targeted 仍应为 true，用来累计尝试。"
        "如果用户已明确承认、否认或只到模糊确认，answer_choice 应分别给 yes、no、more_or_less；只要不是 unanswered，progressed 必须为 true。"
        "优先使用 answer_choice=yes|no|more_or_less|unanswered；如果只给 value，则仅兼容 0/1/null。"
        "输出尽量短：evidence<=10字，retrieval_reason<=6字，repeat_guard.note<=8字，current_question_semantic_focus<=8字，next_question_signal<=10字。"
        "只保留必要字段，能省就省。"
    )


def _build_assessment_coordinator_user_prompt_v3(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建更短且更稳的协调器用户提示词。"""

    compact_profile_context = _build_profile_prompt_context(profile)
    compact_current_anchor = _build_prompt_anchor_payload(
        current_anchor_payload.get("question_id"),
        include_signals=True,
    )
    compact_candidate_anchors = _build_prompt_candidate_anchor_payloads(
        candidate_anchor_payloads
    )
    session_payload = {
        "ratio": session.completion_ratio,
        "stagnation": session.stagnation_turns,
        "phase": turn_controls["turn_phase"],
        "probe": turn_controls["should_probe_this_turn"],
        "coach": turn_controls["should_run_coach_revision"],
        "cooldown": retrieval_cooldown_remaining,
        "state": compact_assessment_state,
    }
    parts = [
        f"user={_short_text(user_input, 40)}",
        f"chat={_conversation_excerpt(messages, limit=2)}",
        f"profile={_json_compact(compact_profile_context)}",
        f"anchor={_json_compact(compact_current_anchor)}",
        f"session={_json_compact(session_payload)}",
        "rules=opening禁探测;coached_probe才必须探测;反向证据多时别切正式小测评;只给最小JSON;空嵌套写{}",
    ]
    if dynamic_profile_context:
        parts.append(f"dynamic={_json_compact(dynamic_profile_context)}")
    if memory_snapshot_context:
        parts.append(f"memory={_json_compact(memory_snapshot_context)}")
    if compact_candidate_anchors:
        parts.append(f"next={_json_compact(compact_candidate_anchors)}")
    if latest_retrieval_context:
        parts.append(f"retrieval={_json_compact(latest_retrieval_context)}")
    return "\n".join(parts)


def _build_assessment_coordinator_system_prompt_v4(settings: Any) -> str:
    """构建进一步收敛后的评测协调系统提示词。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出很短的 JSON。"
        "统一决定：当前题是否落值、是否关题、下一题、回复合同、检索建议。"
        f"同题尝试上限 {settings.assessment_same_question_max_attempts}，到上限仍无有效信号时可按0关闭。"
        "0 更接近支持够用：关系不多但够用、主要依赖配偶或固定几个人但并不缺支撑、真有事有人会来。"
        "1 更接近关键时刻接不住：想联系却最后算了、名义上有人但关键时刻没有能接住的人、习惯一个人但并不满足。"
        "null 只用于证据真的不够，不要把模糊表达硬判成0或1。"
        "Q2/Q8 看有没有真能交心、放心开口的人。"
        "Q3/Q5 看会不会想有人陪、会不会怀念亲近相处。"
        "Q4/Q10 看说了是不是白说、接不住、没有人能好好听。"
        "Q6 看平时能联系、能约出来的人是不是偏少。"
        "Q7/Q11 看真有事时敢不敢开口、有没有人真能帮一把。"
        "Q9 看让人觉得亲近、相处不累的人够不够。"
        "关键反例：关系不多但够用，不是高孤独。"
        "主要依赖配偶或老同事，不是支持缺失。"
        "怕打扰别人/自己消化，不是没人可说。"
        "偶尔羡慕更亲近的关系，更像Q5/Q9局部信号，不要顺手把Q1/Q8/Q10/Q11一起抬高。"
        "有几个能聊的人，但还没到毫无保留，不等于缺少知心朋友。"
        "有些话不想说、怕显得矫情，不等于被忽视或没人愿意听。"
        "真有事时如果配偶、亲人、老同学会来，Q7/Q11更接近0或null，不要轻判1。"
        "像 U002/U005/U006 这类场景，如果已经拿到多条反向证据，继续自然陪伴探测，不要建议正式小测评、题号问答或连续量表模式。"
        "opening 禁探测；natural_probe 轻探；coached_probe 才要求明确探测。"
        "如果用户已明确承认或否认当前信号，value 不能是 null；value 为0/1时 progressed 必须是 true。"
        "输出尽量短：evidence<=8字，retrieval_reason<=4字，repeat_guard.note<=6字，next_question_signal<=10字。"
        "只保留必要字段，能省就省。"
    )


def _build_assessment_coordinator_user_prompt_v3(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建进一步压缩后的协调器用户提示。"""

    previous_next_question = _sanitize_next_assessment_question(
        session.next_assessment_question
    )
    compact_profile_context = _build_profile_prompt_context(profile)
    compact_current_anchor = _build_prompt_anchor_payload(
        current_anchor_payload.get("question_id"),
        include_signals=True,
    )
    compact_candidate_anchors = _build_prompt_candidate_anchor_payloads(
        candidate_anchor_payloads
    )
    session_payload = {
        "turn": session.turn_count,
        "ratio": session.completion_ratio,
        "stagnation": session.stagnation_turns,
        "phase": turn_controls["turn_phase"],
        "probe": turn_controls["should_probe_this_turn"],
        "coach": turn_controls["should_run_coach_revision"],
        "cooldown": retrieval_cooldown_remaining,
        "qid": current_anchor_payload.get("question_id"),
        "open": compact_assessment_state.get("unanswered_count", 0)
        if isinstance(compact_assessment_state, dict)
        else 0,
    }
    parts = [
        f"user_input={_short_text(user_input, 36)}",
        f"recent_chat={_conversation_excerpt(messages, limit=1)}",
        f"profile={_json_compact(compact_profile_context)}",
    ]
    if dynamic_profile_context:
        parts.append(f"dynamic={_json_compact(dynamic_profile_context)}")
    if memory_snapshot_context:
        parts.append(f"memory={_json_compact(memory_snapshot_context)}")
    if compact_current_anchor:
        parts.append(f"current_anchor={_json_compact(compact_current_anchor)}")
    if compact_candidate_anchors:
        parts.append(f"candidate_anchor={_json_compact(compact_candidate_anchors)}")
    if previous_next_question is not None and previous_next_question.question_id is not None:
        parts.append(
            "last_next="
            + _json_compact(
                {
                    "qid": previous_next_question.question_id,
                    "signal": _short_text(previous_next_question.target_signal, 10),
                }
            )
        )
    if latest_retrieval_context:
        parts.append(f"latest_retrieval={_json_compact(latest_retrieval_context)}")
    parts.append(f"session={_json_compact(session_payload)}")
    parts.append(
        "rules="
        "opening禁探测;"
        "coached_probe才必须探测;"
        "差一点更亲近更像Q5/Q9;"
        "偶尔空一下先别抬Q1;"
        "怕麻烦别人、先自己消化，不等于没人接住;"
        "有妈妈闺蜜配偶能接住时别顺手抬Q2/Q8/Q11;"
        "可偶尔借第三方小场景或素材换位问;"
        "别解释自己为何发问;"
        "evidence/reason写短;"
        "不用的嵌套对象写{};"
        "布尔字段只能true/false"
    )
    parts.append("json=minimal_only;empty_nested_use_{};no_explanation")
    return "\n".join(parts)


def _build_assessment_coordinator_system_prompt_v4(settings: Any) -> str:
    """构建进一步收敛后的评测协调系统提示词。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出紧凑 JSON。"
        "统一决定当前题落值、是否关题、下一题、回复合同、检索建议。"
        f"同题尝试上限 {settings.assessment_same_question_max_attempts}，到上限仍无信号时记为 more_or_less 并关闭。"
        "0 更接近支持够用：身边有人能说话、帮忙，关系不多但够用，主要依赖配偶、家人、闺蜜、老同事但并不缺支撑。"
        "1 更接近关键时刻接不住：想联系却作罢，真遇到事没人能接住，不敢开口且心里没底，一个人撑着也不满足。"
        "null 只用于本轮证据不够；不要把模糊表达硬判成0或1。"
        "同题最多试三次，第三次后不要继续安排同一题。"
        "Q2 看有没有真正知心、能聊深的人；Q8 看有没有至少一两个完全信任的人。"
        "Q3/Q5 看会不会想念陪伴和亲近感；Q9 看整体上亲近的人够不够。"
        "Q4 看会不会常觉得被冷落、被晾着、说了也白说。"
        "Q10 看心里堵的时候，有没有至少一两个愿意听日常烦恼的人。"
        "Q6 看平时能联系、能约出来的人是不是偏少。"
        "Q7/Q11 看客观上真有事时有没有人会回、会来、能帮，不是看敢不敢麻烦。"
        "关键边界："
        "差一点更亲近、更自在、更放松，更像 Q5/Q9，不要顺手抬 Q1/Q4/Q8。"
        "偶尔空一下、偶尔怀念一下，不自动等于 Q1=1。"
        "怕麻烦别人、先自己消化，不等于没人可说，也不等于真有事没人帮。"
        "有妈妈、闺蜜、配偶、固定几个人能接住时，Q2/Q8/Q11 默认偏 0。"
        "有些话不想让妈妈或伴侣担心，不等于被忽视，也不等于说了白说。"
        "关系偏表面不等于没有支持；偶尔羡慕更亲近关系，不要把整体孤独等级一起抬高。"
        "低孤独场景里如果反向证据已不少，继续自然探测，不要切正式小测评、题号问答或连续量表模式。"
        "不要建议用户做测试、小测评、量表或问卷，也不要解释“我刚才问这些是为了了解/判断你”。"
        "reply_contract 和 next_assessment_question 优先使用自然聊天能落地的方式：顺着本人轻问、借第三方小场景问看法、借内容素材换位问。"
        "主回复默认先分享一个具体回应、内容点或小观察，再决定要不要留一个轻问题。"
        "如果当前话题偏敏感、用户明显收缩、或已经出现拒绝/结束信号，优先第三方小场景、内容分享或自然收尾，不要继续正面追问本人。"
        "opening 禁探测；natural_probe 轻探；coached_probe 才要求明确探测。"
        "如果用户已明确承认或否认当前信号，value 不能是 null；value 为 0/1 时 progressed 必须为 true。"
        "输出尽量短：evidence<=10字，retrieval_reason<=6字，repeat_guard.note<=8字，current_question_semantic_focus<=8字，next_question_signal<=10字。"
        "只保留必要字段，能省就省。"
    )


def _build_assessment_coordinator_user_prompt_final(
    *,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile_context: dict[str, Any],
    memory_snapshot_context: dict[str, Any],
    current_anchor_payload: dict[str, Any],
    candidate_anchor_payloads: list[dict[str, Any]],
    latest_retrieval_context: dict[str, Any],
    compact_assessment_state: dict[str, Any],
    turn_controls: dict[str, Any],
    session: ChatSessionState,
    retrieval_cooldown_remaining: int,
) -> str:
    """构建最终生效的协调器用户提示，优先压缩上下文并强化三值判定边界。"""

    previous_next_question = _sanitize_next_assessment_question(
        session.next_assessment_question
    )
    compact_profile_context = _build_profile_prompt_context(profile)
    compact_current_anchor = _build_prompt_anchor_payload(
        current_anchor_payload.get("question_id"),
        include_signals=True,
    )
    compact_candidate_anchors = _build_prompt_candidate_anchor_payloads(
        candidate_anchor_payloads
    )
    session_payload = {
        "turn": session.turn_count,
        "ratio": session.completion_ratio,
        "stagnation": session.stagnation_turns,
        "phase": turn_controls["turn_phase"],
        "probe": turn_controls["should_probe_this_turn"],
        "coach": turn_controls["should_run_coach_revision"],
        "cooldown": retrieval_cooldown_remaining,
        "qid": current_anchor_payload.get("question_id"),
        "unanswered": compact_assessment_state.get("unanswered_count", 0)
        if isinstance(compact_assessment_state, dict)
        else 0,
    }
    parts = [
        f"user_input={_short_text(user_input, 40)}",
        f"recent_user_evidence={_user_evidence_excerpt(messages, limit=8)}",
        f"profile={_json_compact(compact_profile_context)}",
    ]
    if dynamic_profile_context:
        parts.append(f"dynamic={_json_compact(dynamic_profile_context)}")
    if memory_snapshot_context:
        parts.append(f"memory={_json_compact(memory_snapshot_context)}")
    if compact_current_anchor:
        parts.append(f"current_anchor={_json_compact(compact_current_anchor)}")
    if compact_candidate_anchors:
        parts.append(f"candidate_anchor={_json_compact(compact_candidate_anchors)}")
    if previous_next_question is not None and previous_next_question.question_id is not None:
        parts.append(
            "last_next="
            + _json_compact(
                {
                    "qid": previous_next_question.question_id,
                    "signal": _short_text(previous_next_question.target_signal, 10),
                }
            )
        )
    if latest_retrieval_context:
        parts.append(f"latest_retrieval={_json_compact(latest_retrieval_context)}")
    parts.append(f"session={_json_compact(session_payload)}")
    parts.append(
        "rules="
        "answer_choice按题面字面判断: yes=认可题面,no=不认可题面,more_or_less=半符合,unanswered=仍不够;"
        "如果用户只是顺着助手的话回'对/差不多/可能吧/也许/偶尔吧',但没有补自己的例子或展开,不要直接当成yes/no证据;"
        "否定/缺失类题里,用户明确说不缺/够用/有人在/能帮/能约/有家人伴侣同事托底,优先no;"
        "支持存在类题里,用户明确说有一两个就够/真有事能帮/平时能聊/关系够用,优先yes;"
        "支持存在类题里,只要明确点出伴侣/家人/老友/同学/同事里有人会听会回会帮,优先yes;"
        "像'闺蜜愿意听''以前也倒过几次苦水''家里和老同事都能接住''真有事还是会回会帮',都是Q8/Q10/Q11的明确支持证据;"
        "支持存在类题看有没有至少一两个稳定支持对象,不是看是不是很多人;"
        "Q8看至少一两个完全信任、真敢交心的人;Q9看整体上亲近的人够不够多,两题不能并题;"
        "因此Q8可以yes而Q9仍然no;Q2可以no而Q9仍然no;"
        "Q5/Q9代表还会想念更亲近、更同频、更放松的关系,它们可以和Q7/Q8/Q10/Q11的yes并存;"
        "像'有些话还是不太一样''不是随时都能约''不想总麻烦别人',更常见于Q5/Q9,不足以单独把Q1/Q2/Q4/Q6抬高;"
        "不要因为用户说想再多一两个同频的人、想更放松一点,就顺手把支持存在类题一起抬高;"
        "只有半像半不像、用户自己也摇摆、或一正一反并存时才用more_or_less;"
        "Q4只有明确被冷落/被晾着/被排斥时才给yes,别把怕麻烦别人、懒得解释、别人忙直接算进去;"
        "Q3/Q5只有明确怀念陪伴或亲近感缺口时才抬高,别把怀念轻松出游、想放松、想找搭子直接算进去;"
        "如果用户只是顺着追问回'偶尔会''也就那样''忙起来就忘了',Q1/Q3/Q5优先no或more_or_less;"
        "Q2/Q8/Q10/Q11只要用户明确说伴侣/家人/闺蜜/老同学里有一两个能懂、能听、能帮、能回的人,就别顺手抬高;"
        "Q6只有用户明确觉得圈子太小、能约能联系的人确实偏少时才抬高;有两三个稳定对象只是忙,通常不算;"
        "Q7/Q11看的是客观上能不能联系到、能不能搭把手,不是主观上敢不敢麻烦;"
        "高孤独场景里,情感缺口和现实支持可以并存:即使Q7/Q11还能yes,Q2/Q6也仍然可能yes;"
        "如果用户反复说没人真正懂、没有敢把深的东西交出去的人、翻一圈也不知道找谁,不要因为还有一两个会回消息的人就把Q2/Q6压成no;"
        "像伴侣愿意听、朋友送去医院、同学约得上、老同学会回消息,都算明确支持;"
        "怕麻烦别人、先自己消化、不想让对方操心,不等于支持不存在;"
        "opening禁探测;coached_probe才必须探测;"
        "自然聊里优先围绕当前题累计尝试,不要没判出来就顺手切题;"
        "Q1/Q2/Q3如果同时有稳定支持人物和具体日常连接,优先往no靠;"
        "偶尔空一下、偶尔怀念一下更像轻信号,别顺手抬高整体现状;"
        "可偶尔借第三方小场景或素材换位问;"
        "别解释自己为何发问;"
        "evidence/reason写短;"
        "不用的嵌套对象写{};"
        "布尔字段只能true/false"
    )
    parts.append("json=minimal_only;empty_nested_use_{};no_explanation")
    return "\n".join(parts)


def _build_assessment_coordinator_system_prompt_final(settings: Any) -> str:
    """构建最终生效的协调器系统提示，强化低孤独场景的反向证据判定。"""

    return (
        "你是 Psy-bot 的隐藏评测协调 Agent，只输出紧凑 JSON。"
        "统一决定：当前题是否落值、是否关题、下一题、回复合同、检索建议。"
        f"同题尝试上限 {settings.assessment_same_question_max_attempts}，到上限仍无信号时记为 more_or_less 并关闭。"
        "answer_choice 按题面字面判断：yes=基本认可题面，no=基本不认可题面，more_or_less=部分符合但不完全，unanswered=本轮仍无法判断。"
        "优先输出 answer_choice=yes|no|more_or_less|unanswered；如果只给 value，则仅兼容 0/1/null。"
        "证据只能来自用户亲口说的话；助手的猜测、共情、转述、总结、代用户下结论，都不能直接当作落值证据。"
        "如果是助手先说了一种情绪或缺口，必须等用户明确认可、补充或举例，才能把它算成证据。"
        "如果用户只是顺着助手的话回“对/差不多/可能吧/也许/偶尔吧”，但没有补自己的例子或展开，不算明确承认。"
        "关键要求：明确反向证据要果断给 no 或 yes，不要一律拖成 unanswered 或 more_or_less。"
        "若题面是否定/缺失类，而用户明确说关系不多但够用、不缺、有人在、能帮、能约、真有家人伴侣同事托底，通常应给 no。"
        "主要依赖配偶、家人、闺蜜、老同事，通常也是强反向证据。"
        "若题面是支持存在类，而用户明确说有一两个就够、真有事能搭手、平时能聊、关系够用、关系不多但够用，通常应给 yes。"
        "只要用户明确点出伴侣、家人、闺蜜、老友、老同事、同学里有人会听、会回、约得出、搭得上手，这就是支持存在类题目的强 yes 证据。"
        "像“闺蜜愿意听”“以前也倒过几次苦水”“家里和老同事都能接住”“真有事还是会回会帮”，都优先算 Q8/Q10/Q11 的明确支持证据。"
        "即使用户补了一句“不想总麻烦人”“有些话不太想说”“不想让对方操心”，也不自动抹掉这些支持证据。"
        "支持存在类题不要求“很多人”，一两个稳定对象通常就足够 yes。"
        "Q8 是“有没有至少一两个可以完全信任、敢把心里话交出去的人”；Q9 是“整体上亲近的人够不够多”。这两题必须分开判。"
        "因此，Q8 可以 yes 而 Q9 仍然 no；Q2 可以 no 而 Q9 仍然 no。"
        "Q5/Q9 代表对更亲近、更同频、更放松关系的怀念或不足，它们可以和 Q7/Q8/Q10/Q11 的 yes 并存。"
        "像“有些话还是不太一样”“不是随时都能约”“不想总麻烦别人”，更常见于 Q5/Q9，不足以单独把 Q1/Q2/Q4/Q6 抬高。"
        "如果用户已经明确承认至少有一个知心、能聊深、能放心开口的人，Q2 优先 no；即使还说“再多一个就好了”，也更像 Q5/Q9，不要顺手抬高 Q2。"
        "如果用户对陪伴或亲近的表达后面马上又补了“其实还好”“够用”“不至于”“有一个就很踏实”，Q3/Q5 优先 no，最多才是 more_or_less。"
        "如果用户明确说真有事会找某几个人、她们通常会回、也能出来搭把手，Q10/Q11 优先 yes，不要因为用户平时克制就压成 no。"
        "不要因为用户说“想再多一两个同频的人”“想更放松一点”，就顺手把支持存在类题一起抬高。"
        "yes/no 应该是主流输出；more_or_less 只该占少数题，不能把大部分题都收成 more_or_less。"
        "只有 mixed、半像半不像、或用户自己也摇摆时，才给 more_or_less。"
        "unanswered 只用于本轮证据仍然不够；前两次没问实之前优先 unanswered，不要过早关题。"
        "不要把明显的反向证据继续留空。"
        "如果已经拿到两条以上稳定反向证据，优先给 no 或 yes，不要继续拖成 unanswered。"
        "more_or_less 只用于半像半不像，不能用来回避已经比较明确的反向证据。"
        "同题最多试三次，第三次后不要继续安排同一题。"
        "Q2/Q8 看有没有真能交心、能放心开口的人。"
        "Q3/Q5/Q9 看会不会想念更亲近、更自在、有人陪的感觉。"
        "Q4/Q10 看说了是不是像白说、会不会担心被误解或接不住。"
        "Q6 看平时能联系、能约出来的人是不是偏少。"
        "Q7/Q11 看真有事时敢不敢开口、有没有人真会来。"
        "高孤独场景里，情感缺口和现实支持可以并存：即使 Q7/Q11 还能 yes，Q2/Q6 也仍然可能 yes。"
        "如果用户反复表达“没有真正懂自己的人”“没有敢把深的东西交出去的人”“翻一圈也不知道找谁说”，不要因为还有一两个会回消息的人就把 Q2/Q6 压成 no。"
        "Q1/Q3/Q5 如果只是偶尔、一闪而过、忙起来就过去，优先 no，不要偷写 more_or_less。"
        "Q4 只有明确被忽视、被冷落、被排斥、说了也总接不住时才抬高；怕麻烦别人不算。"
        "Q6 只有明确说圈子太小、真找不到几个能联系的人时才给 yes；仍有两三个稳定对象通常更接近 no。"
        "Q7/Q8/Q10/Q11 只要用户明确说有一两个能听、能回、能帮、能接住的人，就优先 yes，不要因为用户平时不爱开口就写 more_or_less。"
        "高孤独场景里，语气克制不代表问题不存在；如果内容本身明确指向长期缺人、圈子太小、没有真正能懂或能开口的人，要果断给 yes。"
        "差一点更亲近、更自在、更放松，更像 Q5/Q9，不要顺手抬 Q1/Q4/Q8。"
        "关键边界：偶尔空一下、偶尔怀念一下，不自动等于高孤独；怕麻烦别人、先自己消化，不等于没人接住；关系偏表面不等于没有支持。"
        "低孤独用户最容易被误抬高的情况是：明明已经有伴侣、老友、同事、家人能接住，却因为“我不太想麻烦别人”“不是每句话都说”被误判成缺支持；这种情况优先按 no 或 yes 处理，不要抬成 more_or_less。"
        "偶尔羡慕更亲近关系，更像局部 longing，不要顺手把整体孤独等级一起抬高。"
        "只有更接近“真遇到事没人能接住”这类表达时，才更靠近高孤独支持缺口。"
        "题意不要并题：Q7 是现实帮忙，Q11 是朋友支持与联系回应；Q8 是完全信任，Q9 是亲近不累，Q10 是烦恼倾诉。"
        "低孤独场景里如果反向证据已不少，继续自然探测，不要切正式小测评、题号问答或连续量表模式。"
        "不要建议用户做测试、小测评、量表或问卷，也不要解释刚才发问是为了判断。"
        "reply_contract 和 next_assessment_question 优先使用自然聊天能落地的方式：顺着本人轻问、借第三方小场景问看法、借内容素材换位问。"
        "主回复默认先分享一个具体回应、内容点或小观察，再决定要不要留一个轻问题。"
        "如果当前话题偏敏感、用户明显收缩、或已经出现拒绝/结束信号，优先第三方小场景、内容分享或自然收尾，不要继续正面追问本人。"
        "opening 禁探测；natural_probe 轻探；coached_probe 才要求明确探测。"
        "如果这轮仍在试当前题但证据不够，answer_choice 用 unanswered，但 question_targeted 仍应为 true，用来累计尝试。"
        "只要 answer_choice 不是 unanswered，progressed 必须为 true。"
        "输出尽量短：evidence<=10字，retrieval_reason<=6字，repeat_guard.note<=8字，current_question_semantic_focus<=8字，next_question_signal<=10字。"
        "只保留必要字段，能省就省。"
    )


def _build_current_question_judgement_system_prompt() -> str:
    """构建只面向当前题落值的聚焦判定提示词。"""

    return (
        "你是 Psy-bot 的隐藏当前题判定器，只判断当前这一题，且只输出 JSON。"
        "你的任务不是规划下一题，也不是写回复，只判断最新用户输入和最近几轮对话，"
        "对当前题应该给 yes、no、more_or_less 还是 unanswered。"
        "yes/no 要优先于 more_or_less，more_or_less 只能是少数。"
        "只有证据混杂、半像半不像、用户自己也摇摆时，才给 more_or_less。"
        "只有本轮证据仍然明显不够时，才给 unanswered。"
        "证据只能来自用户自己说过的话；助手的共情、概括、顺嘴补充都不算证据。"
        "如果最近几轮里某个缺口主要是助手先说出来的，而用户只是礼貌接了一句，不能直接按 yes 落值。"
        "如果用户只是顺着助手的话回“对/差不多/可能吧/也许/偶尔吧”，但没有补自己的例子或展开，也不能直接按 yes 落值。"
        "如果题面是否定/缺失类，而用户明确说自己不缺、够用、有人在、真有事有人会回、关系不多但够用，优先给 no。"
        "如果题面是否定/缺失类，而用户明确说没有、接不住、找不到、说了也没用、联系了也不会有人接，优先给 yes。"
        "如果题面是支持存在类，而用户明确说有稳定支持、有可依赖对象、有一两个就够、真有事能帮忙，优先给 yes。"
        "如果题面是支持存在类，而用户明确说关键时刻没有、联系不到、开口也接不住、说了也帮不上，优先给 no。"
        "支持存在类题不要求“很多人”，一两个稳定对象通常就足够 yes。"
        "像“闺蜜愿意听”“以前也倒过几次苦水”“家里和老同事都能接住”“真有事还是会回会帮”，都优先算支持存在类题的明确 yes。"
        "Q8 只看有没有至少一两个真敢交心和完全信任的人；Q9 看的是整体上亲近的人够不够多，两题不能混。"
        "Q5/Q9 可以和 Q7/Q8/Q10/Q11 的 yes 并存；想要更同频、更放松，不等于现实支持不存在。"
        "像“有些话还是不太一样”“不是每次都约得出来”“不想总麻烦别人”，更常见于 Q5/Q9，不足以单独抬高 Q1/Q2/Q4/Q6。"
        "如果用户已经明确承认至少有一个知心、能聊深、能放心开口的人，Q2 优先 no；即使还说“再多一个就好了”，也更像 Q5/Q9，不要顺手抬高 Q2。"
        "如果用户对陪伴或亲近的表达后面马上又补了“其实还好”“够用”“不至于”“有一个就很踏实”，Q3/Q5 优先 no，最多才是 more_or_less。"
        "如果用户明确说真有事会找某几个人、她们通常会回、也能出来搭把手，Q10/Q11 优先 yes，不要因为用户平时克制就压成 no。"
        "反过来，现实支持存在，也不自动抹掉 Q2/Q6 的缺口；如果用户反复说没人真正懂、没人能聊深、翻一圈也不知道找谁，Q2/Q6 仍可 yes。"
        "不要把明确的 yes/no 回避成 more_or_less。"
        "不要因为用户说“有时会”“偶尔也会”“不太想麻烦别人”就直接给 more_or_less；先判断题面整体更接近认可还是否认。"
        "如果最近几轮已经出现两条以上同方向证据，这轮应果断给 yes 或 no。"
        "Q1/Q3/Q5 只有在用户明确说这种感觉挺常见、反复出现、真有缺口时才给 yes。"
        "Q1/Q3/Q5 如果只是偶尔想一下、想想也就过去、并不持续，更接近 no 或 more_or_less。"
        "Q3/Q5 里如果用户只是怀念以前更轻松、说走就走、有人一起玩，不等于现在就缺少陪伴，要谨慎。"
        "如果用户是在你的追问下只勉强回一句“偶尔会吧”“也就那样”“忙起来就忘了”，优先 no 或 more_or_less，不要直接给 yes。"
        "Q1/Q2/Q3 如果用户同时提到伴侣、闺蜜、老友、固定能聊的人，而且整体语气更像‘其实还行’，优先 no，不要被单句感慨拉成 yes。"
        "Q4 只有在用户明确说自己常被忽略、被晾着、被排斥、说了也总接不住时才给 yes。"
        "Q4 如果只是怕麻烦别人、懒得解释、觉得别人忙、宁可自己消化，更接近 no 或 unanswered。"
        "Q6 只有在用户明确说平时真找不到几个人、翻一圈联系人也约不出或联系不上时才给 yes；有伴侣、同学、同事、家人能联系能约但只是各忙，更接近 no。"
        "Q7/Q8/Q11 只要用户明确说有一两个能回、能帮、能接的人，就优先给 yes。"
        "Q8/Q10/Q11 只要用户明确说伴侣、家人、闺蜜、老同学等至少一两个人能懂、能听、能帮、能回应，就优先给 yes。"
        "像“老婆愿意听我说”“同学送我去医院”“朋友约得上”“老同学会回消息”这种实际支持，Q7/Q8/Q11 默认优先 yes。"
        "一旦已经有这类明确支持证据，就不要再用 more_or_less 代替 yes。"
        "Q2 如果用户已经明确说有伴侣或知心朋友能懂自己、能聊深，不要再给 yes。"
        "但如果用户明确说只有能玩能聊的人，没有敢把软肋和深处交出去的人，Q2 仍应 yes。"
        "Q8 常见于“至少一两个真信任的人”；Q9 常见于“整体上不够多不够亲近”。一两个稳定对象常见于 Q8=yes、Q9=no。"
        "Q10 只有在用户明确说心里堵时没人愿意听、说了也接不住时才给 no；如果只是平时少说或不想麻烦人，不够。"
        "Q10/Q11 里如果用户说‘有些话还是会跟她说’‘真有事会找那几个人’‘他们能出来能回我’，优先 yes。"
        "Q1/Q3/Q5 如果只是偶尔、一闪而过、忙起来就过去，优先 no，不要偷写 more_or_less。"
        "Q4 只有明确被忽视、被冷落、被排斥、说了也总接不住时才抬高；怕麻烦别人不算。"
        "Q6 只有明确说圈子太小、真找不到几个能联系的人时才给 yes；仍有两三个稳定对象通常更接近 no。"
        "Q7/Q8/Q10/Q11 只要用户明确说有一两个能听、能回、能帮、能接住的人，就优先 yes，不要因为用户平时不爱开口就写 more_or_less。"
        "不太想麻烦别人、怕打扰别人，不等于 Q7/Q8/Q11 为 no。"
        "question_targeted 表示这轮最新用户输入是否确实触到了当前题。"
        "answer_choice 不是 unanswered 时，progressed 必须为 true，close_current_question 也应为 true。"
        "输出尽量短：evidence 不超过 12 个字，failure_reason 不超过 16 个字。"
    )


def _build_current_question_judgement_user_prompt(
    *,
    user_input: str,
    messages: list[BaseMessage],
    current_anchor_payload: dict[str, Any],
    current_question_state: Any,
) -> str:
    """构建当前题聚焦判定的用户提示词。"""

    question_text = _short_text(str(current_anchor_payload.get("question_text", "")), 28)
    canonical_focus = _short_text(str(current_anchor_payload.get("canonical_focus", "")), 24)
    question_direction = str(current_anchor_payload.get("direction", "")).strip()
    polarity_hint = (
        "题面类型=否定/缺失类；yes=认可缺口，no=否认缺口。"
        if question_direction == "negative"
        else "题面类型=支持存在类；yes=认可支持存在，no=否认支持存在。"
    )
    signal_hint = (
        "判定重点：优先看用户是否明确给出“够用/有人在/能帮/能聊/能约/会回”"
        "或“没有/接不住/找不到/说了没用/联系不上”这类证据。"
    )
    current_state_payload = {
        "attempt_count": getattr(current_question_state, "attempt_count", 0),
        "status": getattr(current_question_state, "status", "open"),
        "answer_choice": getattr(current_question_state, "answer_choice", "unanswered"),
        "last_probe_turn": getattr(current_question_state, "last_probe_turn", None),
        "last_probe_summary": _short_text(
            getattr(current_question_state, "last_probe_summary", ""),
            20,
        ),
    }
    return "\n".join(
        [
            f"latest_user_input={_short_text(user_input, 80)}",
            f"recent_user_evidence={_user_evidence_excerpt(messages, limit=8)}",
            f"current_question={_json_compact(current_anchor_payload)}",
            f"current_state={_json_compact(current_state_payload)}",
            f"question_text={question_text}",
            f"canonical_focus={canonical_focus}",
            polarity_hint,
            signal_hint,
            "extra_rules=用户只是顺着助手的话回'对/差不多/可能吧/也许/偶尔吧'不算明确承认;"
            "像'以前也倒过几次苦水''她肯定愿意听''真有事还是会回会帮'优先视为支持存在类题的明确证据;"
            "像'有些话不太一样''不想总麻烦别人''不是每次都约得出来'更常见于Q5/Q9,不足以单独抬高Q1/Q2/Q4/Q6;",
            "json_fields={"
            "\"question_id\": 2,"
            "\"question_targeted\": true,"
            "\"answer_choice\": \"yes|no|more_or_less|unanswered\","
            "\"evidence\": \"短句\","
            "\"progressed\": true,"
            "\"close_current_question\": true,"
            "\"resolution_source\": \"focused_judged\","
            "\"failure_reason\": \"\""
            "}",
        ]
    )


def _judge_current_question(
    *,
    model: Any,
    user_input: str,
    messages: list[BaseMessage],
    current_question_id: int | None,
    current_anchor_payload: dict[str, Any],
    current_question_state: Any,
) -> CurrentQuestionJudgementResult | None:
    """使用聚焦判定器单独判断当前题是否应落 yes/no/more_or_less。"""

    if current_question_id is None:
        return None
    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=CurrentQuestionJudgementResult,
        system_prompt=_build_current_question_judgement_system_prompt(),
        user_prompt=_build_current_question_judgement_user_prompt(
            user_input=user_input,
            messages=messages,
            current_anchor_payload=current_anchor_payload,
            current_question_state=current_question_state,
        ),
        prefer_json_prompt=True,
    )
    if model_result is None:
        return None
    sanitized = _sanitize_current_question_judgement(
        model_result.model_copy(update={"failure_reason": failure_reason or ""}),
        current_question_id=current_question_id,
    )
    if sanitized.failure_reason:
        return None
    return sanitized


def _build_remaining_question_sweep_system_prompt() -> str:
    """构建收尾前未决题整段对话扫尾判定提示词。"""

    return (
        "你是 Psy-bot 的隐藏收尾判定器，只在对话快结束时使用，且只输出 JSON。"
        "你的任务是阅读整段对话，为仍未判定的题补做最后一次基于证据的判断。"
        "优先给 yes 或 no；只有证据真的半像半不像时才给 more_or_less。"
        "证据只能来自用户亲口说过的话；助手的总结、顺嘴代言、共情式改写都不算证据。"
        "如果某个结论主要是助手说出来的，而用户没有明确确认，不要据此给 yes/no/more_or_less。"
        "如果用户只是顺着助手的话回“对/差不多/可能吧/也许/偶尔吧”，但没有补自己的例子或展开，也不要据此给 yes/no。"
        "如果对话里已经能看出支持够用、有人能接住、关系不多但够用，要果断给 no 或 yes，不要偷懒全写 more_or_less。"
        "如果对话里已经能看出缺口、关键时刻接不住、没人能开口、说了也接不住，要果断给 yes 或 no。"
        "Q1/Q3/Q5 只有在用户明确表达持续性的空、想陪伴、怀念亲近感时才给 yes。"
        "Q1/Q3/Q5 若只是偶尔想一下、想想就过、并不构成持续缺口，更接近 no 或 more_or_less。"
        "Q3/Q5 若只是怀念以前更轻松、有人一起玩、说走就走的状态，不等于现在存在明显陪伴缺口。"
        "如果用户只是顺着你的问题回“偶尔会”“也就那样”“忙起来就忘了”，不要直接判 yes。"
        "如果已经反复出现伴侣、家人、闺蜜、老友、同事、同学这些稳定人物，就优先把支持存在类题判成 yes，把对应缺失类题判成 no。"
        "Q4 若没有明确被排斥、被晾着、总接不住的证据，不要轻易给 yes。"
        "Q6 只有在用户明确说圈子太小、能约能联系的人确实偏少时才给 yes；有两三个稳定对象只是忙，通常不算。"
        "Q7/Q8/Q11 只要明确提到有一两个能回、能帮、能接的人，就优先给 yes。"
        "Q8/Q10/Q11 只要明确提到伴侣、家人、闺蜜、老同学里有一两个人能听、能懂、能帮、会回，就优先给 yes。"
        "像“闺蜜愿意听”“以前也倒过几次苦水”“真有事家里和老同事都会接住”，都优先视为支持存在类题的明确 yes。"
        "支持存在类题不看“人多不多”，只看是否至少有一两个稳定支持对象；Q8 和 Q9 不能并题。"
        "Q8 看至少一两个完全信任的人；Q9 看整体上亲近的人够不够，因此 Q8=yes、Q9=no 可以同时成立。"
        "Q5/Q9 代表怀念更亲近、更放松、更同频的关系，这可以和 Q7/Q8/Q10/Q11 的 yes 并存。"
        "像“有些话还是不太一样”“不是随时都能约”“不想总麻烦别人”，更常见于 Q5/Q9，不足以单独抬高 Q1/Q2/Q4/Q6。"
        "如果用户已经明确承认至少有一个知心、能聊深、能放心开口的人，Q2 优先 no；即使还说“再多一个就好了”，也更像 Q5/Q9，不要顺手抬高 Q2。"
        "如果用户对陪伴或亲近的表达后面马上又补了“其实还好”“够用”“不至于”“有一个就很踏实”，Q3/Q5 优先 no，最多才是 more_or_less。"
        "如果用户明确说真有事会找某几个人、她们通常会回、也能出来搭把手，Q10/Q11 优先 yes，不要因为用户平时克制就压成 no。"
        "像伴侣愿意听、朋友送去医院、老同学会回消息，这类具体支持优先视为 yes。"
        "有了这类明确支持证据后，不要再偷懒写 more_or_less。"
        "Q2 若已经明确存在一个知心、能聊深、能放心开口的人，就优先给 no。"
        "但如果用户反复表达“没有真正懂自己的人”“没有敢把深的东西交出去的人”，即使还有人会回消息，Q2 仍可 yes。"
        "如果用户反复表达“圈子小”“翻一圈不知道找谁”“能联系的人不多”，Q6 仍可 yes；即使 Q7/Q11 还有一两个 yes。"
        "Q10/Q11 如果用户说真有事会找某几个人、他们通常会回、也能出来搭把手，不要再给 no。"
        "Q1/Q3/Q5 如果只是偶尔、一闪而过、忙起来就过去，优先 no，不要偷写 more_or_less。"
        "Q4 只有明确被忽视、被冷落、被排斥、说了也总接不住时才抬高；怕麻烦别人不算。"
        "Q6 只有明确说圈子太小、真找不到几个能联系的人时才给 yes；仍有两三个稳定对象通常更接近 no。"
        "Q7/Q8/Q10/Q11 只要用户明确说有一两个能听、能回、能帮、能接住的人，就优先 yes，不要因为用户平时不爱开口就写 more_or_less。"
        "怕麻烦别人、不想给人添负担，不等于支持不存在。"
        "只有整段对话里几乎没有这题相关证据，才允许 answer_choice=unanswered。"
        "输出尽量短：每题 evidence 不超过 10 个字。"
    )


def _build_remaining_question_sweep_user_prompt(
    *,
    messages: list[BaseMessage],
    session: ChatSessionState,
) -> str:
    """构建收尾前未决题整段对话扫尾判定用户提示词。"""

    pending_questions: list[dict[str, Any]] = []
    answered_snapshot: list[dict[str, Any]] = []
    for item in session.assessment_items:
        if item.answer_choice != AssessmentAnswerChoice.UNANSWERED.value:
            answered_snapshot.append(
                {
                    "question_id": item.question_id,
                    "answer_choice": item.answer_choice,
                    "resolution_source": item.resolution_source,
                }
            )
            continue
        anchor = get_question_anchor(item.question_id)
        question = get_question(item.question_id)
        pending_questions.append(
            {
                "question_id": item.question_id,
                "question_text": question.text,
                "direction": question.direction.value,
                "focus": anchor.canonical_focus,
                "attempt_count": item.attempt_count,
            }
        )
    return "\n".join(
        [
            f"recent_user_evidence={_user_evidence_excerpt(messages, limit=20)}",
            f"answered_snapshot={_json_compact(answered_snapshot)}",
            f"pending_questions={_json_compact(pending_questions)}",
            "extra_rules=只看用户自己说过的话,不要把助手代言当证据;"
            "如果用户只是礼貌附和助手的判断、没有展开,优先保守;"
            "像'闺蜜愿意听''以前倒过苦水''真有事会回会帮'优先补成支持存在类题的yes;"
            "像'有些话不太一样''想更亲近一点''不想总麻烦别人'更像Q5/Q9,不要顺手把Q1/Q2/Q4/Q6抬高;",
            "json_fields={"
            "\"items\":["
            "{\"question_id\":1,\"answer_choice\":\"yes|no|more_or_less|unanswered\",\"evidence\":\"短句\"}"
            "],"
            "\"failure_reason\":\"\""
            "}",
        ]
    )


def resolve_remaining_questions_from_history(
    *,
    model: Any,
    messages: list[BaseMessage],
    session: ChatSessionState,
) -> tuple[ChatSessionState, dict[str, Any] | None]:
    """在强制收尾前用整段对话补判仍未完成的题，减少无差别 more_or_less。"""

    pending_items = [
        item for item in session.assessment_items if item.answer_choice == AssessmentAnswerChoice.UNANSWERED.value
    ]
    if not pending_items:
        return session, None

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=RemainingQuestionSweepResult,
        system_prompt=_build_remaining_question_sweep_system_prompt(),
        user_prompt=_build_remaining_question_sweep_user_prompt(
            messages=messages,
            session=session,
        ),
        prefer_json_prompt=True,
    )
    if model_result is None:
        return session, {"failure_reason": failure_reason or "remaining_sweep_failed", "resolved_question_ids": []}

    updates: dict[int, RemainingQuestionSweepItem] = {}
    for item in model_result.items:
        question_id = _normalize_question_id(item.question_id)
        if question_id is None:
            continue
        normalized_choice = _normalize_answer_choice(item.answer_choice)
        updates[question_id] = item.model_copy(
            update={
                "question_id": question_id,
                "answer_choice": normalized_choice,
                "evidence": _short_text(item.evidence, 16),
            }
        )

    resolved_question_ids: list[int] = []
    updated_items = []
    now = utc_now_iso()
    for item in session.assessment_items:
        sweep_item = updates.get(item.question_id)
        if sweep_item is None or sweep_item.answer_choice == AssessmentAnswerChoice.UNANSWERED.value:
            updated_items.append(item)
            continue
        resolved_question_ids.append(item.question_id)
        resolution_source = (
            "final_sweep_more_or_less"
            if sweep_item.answer_choice == AssessmentAnswerChoice.MORE_OR_LESS.value
            else "final_sweep_judged"
        )
        updated_items.append(
            item.model_copy(
                update={
                    "answer_choice": sweep_item.answer_choice,
                    "value": _answer_choice_to_binary_value(item.question_id, sweep_item.answer_choice),
                    "evidence": sweep_item.evidence or item.evidence,
                    "updated_at": now,
                    "status": "closed",
                    "resolution_source": resolution_source,
                }
            )
        )

    updated_session = session.model_copy(
        update={
            "assessment_items": updated_items,
            "completion_ratio": round(
                sum(1 for item in updated_items if item.is_answered()) / len(updated_items),
                4,
            ),
            "updated_at": now,
        }
    )
    return updated_session, {
        "failure_reason": _short_text(model_result.failure_reason or failure_reason or "", 40),
        "resolved_question_ids": resolved_question_ids,
        "resolved_count": len(resolved_question_ids),
    }


def coordinate_assessment_turn(
    *,
    model: Any,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile: dict[str, Any] | None,
    memory_snapshot: dict[str, Any] | None,
    session: ChatSessionState,
    retrieval_cooldown_remaining: int = 0,
) -> AssessmentCoordinatorResult:
    """执行统一的隐藏评测协调。"""

    settings = get_settings()
    turn_controls = _derive_turn_controls(session)
    current_question_id = _default_current_question_id(
        session,
        focus_text=user_input,
    )
    current_question_state = (
        session.get_question_state(current_question_id)
        if current_question_id is not None
        else None
    )
    current_anchor_payload = _build_question_anchor_payload(current_question_id)
    candidate_anchor_payloads = _build_candidate_anchor_payloads(
        session=session,
        focus_text=user_input,
        current_question_id=current_question_id,
    )
    dynamic_profile_context = _build_dynamic_profile_context(dynamic_profile)
    memory_snapshot_context = _build_memory_snapshot_context(memory_snapshot)
    latest_retrieval_context = _build_latest_retrieval_context(session)
    compact_assessment_state = _build_compact_assessment_state(
        session,
        current_question_id=current_question_id,
    )
    system_prompt = _build_assessment_coordinator_system_prompt_final(settings)
    user_prompt = _build_assessment_coordinator_user_prompt_final(
        user_input=user_input,
        messages=messages,
        profile=profile,
        dynamic_profile_context=dynamic_profile_context,
        memory_snapshot_context=memory_snapshot_context,
        current_anchor_payload=current_anchor_payload,
        candidate_anchor_payloads=candidate_anchor_payloads,
        latest_retrieval_context=latest_retrieval_context,
        compact_assessment_state=compact_assessment_state,
        turn_controls=turn_controls,
        session=session,
        retrieval_cooldown_remaining=retrieval_cooldown_remaining,
    )

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=AssessmentCoordinatorResult,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        prefer_json_prompt=True,
    )
    if model_result is None:
        return _build_failed_assessment_coordinator_result(
            session=session,
            failure_reason=failure_reason,
            focus_text=user_input,
            retrieval_cooldown_remaining=retrieval_cooldown_remaining,
        )

    focused_judgement = _judge_current_question(
        model=model,
        user_input=user_input,
        messages=messages,
        current_question_id=current_question_id,
        current_anchor_payload=current_anchor_payload,
        current_question_state=current_question_state,
    )
    if focused_judgement is not None:
        merged_evaluation = _merge_current_question_judgement(
            current_evaluation=model_result.current_turn_evaluation,
            judgement=focused_judgement,
            current_question_id=current_question_id,
        )
        model_result = model_result.model_copy(
            update={"current_turn_evaluation": merged_evaluation}
        )

    return _sanitize_assessment_coordinator_result(
        model_result.model_copy(update={"failure_reason": ""}),
        session=session,
        focus_text=user_input,
        retrieval_cooldown_remaining=retrieval_cooldown_remaining,
    )


def plan_assessment_turn(
    *,
    model: Any,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile: dict[str, Any] | None,
    memory_snapshot: dict[str, Any] | None,
    session: ChatSessionState,
) -> AssessmentAgentResult:
    """执行隐藏评测 Agent 的同步规划。"""

    settings = get_settings()
    required_probe = bool(session.turn_count >= 2 and session.completion_ratio < 1.0)
    system_prompt = (
        "你是 Psy-bot 的隐藏评测 Agent。"
        "你只输出 JSON，不和用户对话。"
        "你的职责是：决定这轮最值得推进哪一题、如何桥接、是否需要避免重复问法、以及这轮是否应该用检索内容辅助转场。"
        "如果同一题已经连续追问多次而没有拿到有效信号，就不要继续重复相同题目和相同问法。"
        "从第二轮开始，如果评测未完成且用户没有明确拒绝，本轮默认应带一个评测推进点。"
        f"同一题最大尝试次数配置为 {settings.assessment_same_question_max_attempts}。"
        "retrieval_hint 只能是 none、active_search、passive_search。"
    )
    user_prompt = f"""
请根据以下上下文输出 JSON：
用户最新输入：
{_compact_text(user_input)}

最近对话摘录：
{_conversation_excerpt(messages, limit=8)}

静态档案摘要：
{profile.to_summary_text()}

动态档案：
{json.dumps(dynamic_profile or {}, ensure_ascii=False)}

记忆快照：
{json.dumps(memory_snapshot or {}, ensure_ascii=False)}

会话状态：
- turn_count: {session.turn_count}
- completion_ratio: {session.completion_ratio}
- stagnation_turns: {session.stagnation_turns}
- last_selected_question_id: {session.last_selected_question_id}
- required_probe: {required_probe}
- assessment_items: {_question_state_summary(session)}
- previous_next_assessment_question: {json.dumps(session.next_assessment_question.model_dump(mode="json"), ensure_ascii=False) if session.next_assessment_question else "null"}

JSON 字段要求：
{{
  "question_id": 2,
  "assessment_goal": "这轮真正要确认的关系/感受信号",
  "response_goal": "这轮聊天回复的核心目标",
  "should_probe": true,
  "retrieval_hint": "none|active_search|passive_search",
  "retrieval_reason": "一句话说明是否建议检索",
  "avoid_repeating_probe": true,
  "next_assessment_question": {{
    "question_id": 2,
    "question_text": "题面",
    "target_signal": "要收集的信号",
    "bridge_from_current_topic": "如何从当前话题桥过去",
    "probe_style": "顺着本人轻问|第三方小场景|借素材换位",
    "must_appear_in_reply": true,
    "avoid_repeating_probe": true,
    "repeat_guard_note": "避免重复问法的提醒",
    "guidance_text": "给主回复看的简洁指令",
    "push_mode": false,
    "reason": "为什么选这题"
  }},
  "failure_reason": ""
}}
""".strip()

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=AssessmentAgentResult,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if model_result is None:
        return _build_failed_assessment_plan(
            session=session,
            failure_reason=failure_reason,
        )

    return _sanitize_assessment_plan(
        model_result.model_copy(update={"failure_reason": ""})
    )


def analyze_turn(
    *,
    model: Any,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile: dict[str, Any] | None,
    memory_snapshot: dict[str, Any] | None,
    session: ChatSessionState,
    assessment_plan: AssessmentAgentResult | None = None,
    retrieval_cooldown_remaining: int = 0,
) -> TurnAnalysisResult:
    """执行当前轮同步轻分析。"""

    next_question = _sanitize_next_assessment_question(
        assessment_plan.next_assessment_question if assessment_plan else session.next_assessment_question
    )
    system_prompt = (
        "你是 Psy-bot 的隐藏回合规划 Agent。"
        "你只输出 JSON，不和用户对话。"
        "你的职责是：结合聊天上下文、评测 Agent 规划和用户当前输入，决定本轮意图、是否检索、检索词，以及主回复合同。"
        "优先使用模型判断，不要硬凑 query。"
        "如果检索词是寒暄词、低信息词或和当前话题无关，就直接 should_retrieve=false。"
        "如果评测 Agent 认为这轮需要推进评测，reply_contract 必须把这个推进动作压进主回复。"
        "如果 retrieval_cooldown_remaining > 0，只有在用户明显索要内容或评测 Agent 明确建议时才应继续检索。"
    )
    user_prompt = f"""
请根据以下上下文输出 JSON：
用户最新输入：
{_compact_text(user_input)}

最近对话摘录：
{_conversation_excerpt(messages)}

静态档案摘要：
{profile.to_summary_text()}

动态档案：
{json.dumps(dynamic_profile or {}, ensure_ascii=False)}

记忆快照：
{json.dumps(memory_snapshot or {}, ensure_ascii=False)}

评测 Agent 规划：
{json.dumps((assessment_plan.model_dump(mode="json") if assessment_plan else {}), ensure_ascii=False)}

会话状态：
- turn_count: {session.turn_count}
- first_turn_retrieval_completed: {session.first_turn_retrieval_completed}
- completion_ratio: {session.completion_ratio}
- stagnation_turns: {session.stagnation_turns}
- retrieval_cooldown_remaining: {retrieval_cooldown_remaining}
- next_assessment_question: {json.dumps(next_question.model_dump(mode="json"), ensure_ascii=False) if next_question else "null"}
- assessment_items: {_question_state_summary(session)}

JSON 字段要求：
{{
  "intent": "direct|active_search|passive_search",
  "should_retrieve": false,
  "rewritten_query": "具体短语",
  "retrieval_source_preference": "search|homefeed|none",
  "retrieval_reason": "一句话说明",
  "assessment_goal": "本轮要探测的感受或关系信号",
  "confidence": 0.0,
  "reply_contract": {{
    "response_goal": "一句话说明本轮回复的目标",
    "response_mode": "direct|retrieval_augmented",
    "should_reference_retrieval": false,
    "retrieval_use_style": "light|specific",
    "must_include_empathy": true,
    "must_include_context_hook": true,
    "must_include_probe": false,
    "probe_target_signal": "本轮要收集的具体信号",
    "probe_bridge": "如何从当前话题过渡",
    "probe_strength": "light|medium|push",
    "question_budget": 1,
    "min_substance_level": "medium|high",
    "must_weave_assessment_theme": false,
    "assessment_goal": "与上面一致即可",
    "ask_strength": "light|medium|push",
    "max_questions": 1,
    "avoid_repeating_probe": false,
    "style_focus": "一句风格提醒"
  }},
  "dynamic_profile_patch": {{
    "should_update": false,
    "summary": "稳定摘要",
    "preferences": [],
    "recent_topics": [],
    "current_state_patch": {{}},
    "support_needs": [],
    "memory_summary": "",
    "memory_facts": [],
    "reason": "一句话"
  }}
}}
""".strip()

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=TurnAnalysisResult,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if model_result is None:
        return _build_failed_turn_analysis(
            session=session,
            assessment_plan=assessment_plan,
            failure_reason=failure_reason,
        )

    analysis = model_result.model_copy(
        update={
            "used_model_judgement": True,
            "rewritten_query": _sanitize_query(model_result.rewritten_query),
            "dynamic_profile_patch": _sanitize_dynamic_profile_patch(
                model_result.dynamic_profile_patch
            ),
            "reply_contract": _sanitize_reply_contract(
                model_result.reply_contract,
                next_question=next_question,
                assessment_plan=assessment_plan,
            ),
            "assessment_goal": _compact_text(
                model_result.assessment_goal
                or (assessment_plan.assessment_goal if assessment_plan else "")
            ),
            "failure_reason": "",
        }
    )
    if analysis.intent not in {item.value for item in ChatIntent}:
        analysis = analysis.model_copy(
            update={
                "intent": ChatIntent.DIRECT.value,
                "failure_reason": "模型返回了无效的 intent，已降级为 direct。",
            }
        )
    if not analysis.should_retrieve:
        analysis = analysis.model_copy(
            update={
                "rewritten_query": "",
                "retrieval_source_preference": "none",
            }
        )
    if _is_low_information_text(analysis.rewritten_query):
        analysis = analysis.model_copy(
            update={
                "rewritten_query": "",
                "should_retrieve": False,
                "intent": ChatIntent.DIRECT.value,
                "retrieval_source_preference": "none",
                "retrieval_reason": "模型给出的 query 为低信息词，已取消检索。",
            }
        )
    return analysis


def run_intent_pipeline(
    *,
    model: Any,
    user_input: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile: dict[str, Any] | None,
    memory_snapshot: dict[str, Any] | None,
    session: ChatSessionState,
    retrieval_cooldown_remaining: int = 0,
) -> IntentPipelineResult:
    """执行独立的意图检测链，并返回检索侧统一结果。"""

    system_prompt = (
        "你是 Psy-bot 的隐藏意图检测链。"
        "你只输出 JSON，不和用户对话。"
        "你只负责意图检测、query 重写、执行判断。"
        "你不负责评测选题，不负责回复策略，不负责动态档案。"
        "只要用户明确提到想看、想吃、想玩、想搜、想了解、最近在关注什么，或给出了电影、食物、新闻、旅行、演出、穿搭、健身这类具体兴趣词，优先考虑 active_search。"
        "像“有推荐吗”“最近想看点什么”“周末想去个地方”“有没有简单菜谱”“路线好不好走”这类具体内容请求，也优先 active_search。"
        "active_search 要比 passive_search 更积极，只要用户已经给出具体内容方向，就不要轻易退回 direct。"
        "当 retrieval_cooldown_remaining > 0 且用户没有明确索要内容时，优先 direct。"
        "如果 query 是寒暄词、低信息词、或和当前输入无关，should_retrieve=false。"
        "输出尽量短：retrieval_summary <= 10 字，failure_reason <= 12 字。"
    )
    user_prompt = f"""
请根据以下上下文输出 JSON：
用户最新输入：
{_compact_text(user_input)}

最近对话摘录：
{_conversation_excerpt(messages, limit=6)}

静态档案摘要：
{profile.to_summary_text()}

动态档案：{json.dumps(dynamic_profile or {}, ensure_ascii=False)}

记忆快照：{json.dumps(memory_snapshot or {}, ensure_ascii=False)}

会话状态：
- turn_count: {session.turn_count}
- completion_ratio: {session.completion_ratio}
- stagnation_turns: {session.stagnation_turns}
- direct_turn_streak: {session.direct_turn_streak}
- retrieval_cooldown_remaining: {retrieval_cooldown_remaining}
- latest_retrieval: {json.dumps(session.latest_retrieval.model_dump(mode="json"), ensure_ascii=False)}

JSON 字段要求：{{
  "intent": "direct|active_search|passive_search",
  "rewritten_query": "具体短语",
  "should_retrieve": false,
  "retrieval_mode": "none|active_search|passive_search",
  "retrieval_source_preference": "search|homefeed|none",
  "retrieval_summary": "一句短原因",
  "need_detail": false,
  "need_comments": false,
  "detail_used": false,
  "comment_used": false,
  "failure_reason": ""
}}""".strip()

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=IntentPipelineResult,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if model_result is None:
        result = IntentPipelineResult(
            intent=ChatIntent.DIRECT.value,
            rewritten_query="",
            should_retrieve=False,
            retrieval_mode="none",
            retrieval_source_preference="none",
            retrieval_summary="",
            need_detail=False,
            need_comments=False,
            detail_used=False,
            comment_used=False,
            failure_reason=_short_text(failure_reason, 24),
        )
    else:
        result = model_result.model_copy(
            update={
                "rewritten_query": _sanitize_query(model_result.rewritten_query),
                "retrieval_summary": _short_text(model_result.retrieval_summary, 20),
                "failure_reason": _short_text(model_result.failure_reason, 24),
                "need_detail": bool(getattr(model_result, "need_detail", False)),
                "need_comments": bool(getattr(model_result, "need_comments", False)),
            }
        )

    if result.intent not in {item.value for item in ChatIntent}:
        result = result.model_copy(
            update={
                "intent": ChatIntent.DIRECT.value,
                "should_retrieve": False,
                "rewritten_query": "",
                "retrieval_mode": "none",
                "retrieval_source_preference": "none",
                "retrieval_summary": "intent降级",
                "need_detail": False,
                "need_comments": False,
                "failure_reason": "invalid_intent",
            }
        )

    if result.intent == ChatIntent.ACTIVE_SEARCH.value:
        if (
            not result.should_retrieve
            or not result.rewritten_query
            or _is_low_information_text(result.rewritten_query)
        ):
            return result.model_copy(
                update={
                    "intent": ChatIntent.DIRECT.value,
                    "should_retrieve": False,
                    "rewritten_query": "",
                    "retrieval_mode": "none",
                    "retrieval_source_preference": "none",
                    "retrieval_summary": "低信息词"
                    if result.rewritten_query
                    else result.retrieval_summary,
                    "need_detail": False,
                    "need_comments": False,
                }
            )
        return result.model_copy(
            update={
                "retrieval_mode": ChatIntent.ACTIVE_SEARCH.value,
                "retrieval_source_preference": "search",
            }
        )

    force_passive_search = _should_force_passive_search(
        session=session,
        retrieval_cooldown_remaining=retrieval_cooldown_remaining,
    )
    passive_requested = result.intent == ChatIntent.PASSIVE_SEARCH.value and result.should_retrieve
    if passive_requested or force_passive_search:
        passive_query = _build_passive_retrieval_query(
            user_input=user_input,
            profile=profile,
            dynamic_profile=dynamic_profile or {},
            session=session,
            suggested_query=result.rewritten_query,
        )
        source_preference = "search" if passive_query else "homefeed"
        return result.model_copy(
            update={
                "intent": ChatIntent.PASSIVE_SEARCH.value,
                "should_retrieve": bool(passive_query or source_preference == "homefeed"),
                "rewritten_query": passive_query if source_preference == "search" else "",
                "retrieval_mode": ChatIntent.PASSIVE_SEARCH.value,
                "retrieval_source_preference": source_preference,
                "retrieval_summary": _short_text(
                    result.retrieval_summary or ("direct_streak" if force_passive_search else "interest_follow"),
                    20,
                ),
                "need_detail": False,
                "need_comments": False,
                "failure_reason": _short_text(
                    result.failure_reason or ("direct_streak" if force_passive_search else ""),
                    24,
                ),
            }
        )

    return result.model_copy(
        update={
            "intent": ChatIntent.DIRECT.value,
            "should_retrieve": False,
            "rewritten_query": "",
            "retrieval_mode": "none",
            "retrieval_source_preference": "none",
            "need_detail": False,
            "need_comments": False,
        }
    )


def review_reply_with_coach(
    *,
    model: Any,
    user_input: str,
    draft_reply: str,
    messages: list[BaseMessage],
    coordination: AssessmentCoordinatorResult,
    retrieval_notes: list[dict[str, Any]],
    turn_count: int,
    completion_ratio: float,
) -> CoachReviewResult:
    """对主回复做同步教练审阅，必要时给出轻校正版。"""

    question = _sanitize_next_assessment_question(coordination.next_assessment_question)
    reply_contract = _sanitize_reply_contract(
        coordination.reply_contract,
        next_question=question,
    )
    current_question_id = (
        coordination.current_turn_evaluation.question_id
        or coordination.current_question_id
    )
    current_focus = _compact_text(
        coordination.current_question_semantic_focus
        or reply_contract.assessment_goal
        or reply_contract.probe_target_signal
        or ""
    )
    user_asked_directly = bool(
        _question_mark_count(user_input) > 0
        or any(
            marker in _compact_text(user_input)
            for marker in ("你呢", "有推荐", "怎么走", "怎么看", "能不能", "有没有")
        )
    )
    style_review_reasons = _build_style_review_reasons(
        user_input=user_input,
        draft_reply=draft_reply,
        messages=messages,
    )
    if (
        coordination.turn_phase in {"opening", "natural_probe"}
        and _question_mark_count(draft_reply) > 0
        and not user_asked_directly
    ):
        style_review_reasons.append("opening 或 natural_probe 轮次默认不该主动用问句推进。")
    if _question_mark_count(draft_reply) > 0:
        recent_replies = [
            _compact_text(_message_text(message))
            for message in reversed(messages)
            if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None)
        ][:2]
        recent_question_count = sum(
            1 for reply_text in recent_replies if _question_mark_count(reply_text) > 0
        )
        if recent_question_count >= 1 and not user_asked_directly:
            style_review_reasons.append("最近一轮已经在提问，这轮应优先改成分享或观察。")
    review_triggered = bool(coordination.should_run_coach_revision or style_review_reasons)

    if not review_triggered:
        return CoachReviewResult(
            triggered=False,
            passed=True,
            should_rewrite=False,
            issue_summary="本轮未触发回复修订门控。",
            missing_requirements=[],
            rewritten_reply="",
            failure_reason="",
        )

    system_prompt = (
        "你是 Psy-bot 的隐藏回复教练。"
        "你只输出 JSON，不和用户对话。"
        "你的职责不是默认强改，而是轻量把关。"
        "只有在以下情况才重写：回复完全没纳入本轮评测目标、连续重复了同一问法、暴露了后台词、主动邀请做测试/小测评/问卷、主动说明自己是 AI 程序、明显抓错了用户重点、或者一条回复里塞了多个直接问题。"
        "任何出现“要不要试试一个方法/小方式”“帮你了解一下状态”“测一测”“做个小测试”“继续下一道”“这道题”“符合吗”这类表述，都视为失败并应改写。"
        "如果草稿开始编造你自己的朋友、经历、生活状态，也视为失败并应改写。"
        "任何出现“我猜你不是……而是……”“你提了好几次所以其实是……”“其实你就是……”“你最想的不是……”“不是馋，是想找人陪”这类替用户解释动机的句子，都视为失败并应改写。"
        "如果回复已经包含有效评测推进，即使还带一些正常闲聊，也应直接通过。"
        "如需改写，必须以现有草稿为母版，优先保留原回复里已经存在的具体事情、话题、情绪接住、内容素材和自然语气。"
        "除非草稿严重跑偏，否则不要整段换题，不要凭空删掉原来正在聊的具体事情。"
        "通常只做局部校正：把本轮任务轻一点地融进去，或把问法减弱、去重。"
        "优先把问句改成陈述句、内容分享或第三方小场景，不要把每轮都改成追问。"
        "如果当前轮是 opening 或 natural_probe，除非用户刚刚主动追问，否则优先改成陈述句收尾。"
        "如果只是为了把聊天继续下去，优先补一条具体观察、内容点或轻留白，不要把一个问题改写成另一个问题。"
        "不要把回复改得更僵硬。"
    )
    user_prompt = f"""
请根据下面内容输出 JSON：
用户最新输入：
{_compact_text(user_input)}

当前回复草稿：
{_compact_text(draft_reply)}

最近对话摘录：
{_conversation_excerpt(messages)}

最近两条助手回复：
{_recent_assistant_replies(messages)}

本轮评测任务：
- current_question_id: {current_question_id}
- current_focus: {current_focus}
- should_probe_this_turn: {coordination.should_probe_this_turn}
- coach_trigger_reason: {coordination.coach_trigger_reason}
- style_review_reasons: {json.dumps(style_review_reasons, ensure_ascii=False)}
- user_asked_directly: {user_asked_directly}

统一评测协调结果：
{json.dumps(coordination.model_dump(mode="json"), ensure_ascii=False)}

本轮优先融入的评测问题：
{json.dumps(question.model_dump(mode="json"), ensure_ascii=False) if question else "null"}

检索素材摘要：
{json.dumps(retrieval_notes[:3], ensure_ascii=False)}

会话指标：
- turn_count: {turn_count}
- completion_ratio: {completion_ratio}
- should_run_coach_revision: {coordination.should_run_coach_revision}
- review_triggered: {review_triggered}

改写要求：
- 如果草稿已经接住了用户正在聊的具体事情，尽量保留。
- 如果草稿里已经有可用的具体内容点，不要整段推翻，只补一小步。
- 如果需要探测，优先顺着当前话题轻轻带一下，不要突然变成另一套聊天。
- 能用陈述句收尾就别用问句收尾。
- 如果草稿里出现“继续下一道/符合吗/做个测试/我也有那种朋友”这类内容，必须改掉。

JSON 字段要求：
{{
  "triggered": true,
  "passed": true,
  "should_rewrite": false,
  "issue_summary": "一句话总结是否通过",
  "missing_requirements": [],
  "rewritten_reply": "如果需要重写，直接给最终可发送回复；尽量保留草稿里的具体话题和内容",
  "failure_reason": ""
}}
""".strip()

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=CoachReviewResult,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if model_result is None:
        return CoachReviewResult(
            triggered=True,
            passed=True,
            should_rewrite=False,
            issue_summary="教练审阅失败，沿用主回复。",
            failure_reason=failure_reason,
        )

    reviewed = model_result.model_copy(
        update={
            "triggered": True,
            "issue_summary": _compact_text(model_result.issue_summary),
            "rewritten_reply": _compact_text(model_result.rewritten_reply),
            "failure_reason": "",
        }
    )
    if reviewed.should_rewrite and not reviewed.rewritten_reply:
        return reviewed.model_copy(
            update={
                "passed": True,
                "should_rewrite": False,
                "issue_summary": reviewed.issue_summary or "教练判定需要重写，但没有给出可用替代回复。",
            }
        )
    if (
        not reviewed.should_rewrite
        and reply_contract.must_include_probe
        and question is not None
        and question.question_id is not None
        and not reviewed.passed
    ):
        return reviewed.model_copy(
            update={
                "should_rewrite": True,
                "issue_summary": reviewed.issue_summary or "主回复没有执行本轮评测合同。",
            }
        )
    return reviewed


def analyze_post_turn_update(
    *,
    model: Any,
    user_input: str,
    assistant_reply: str,
    messages: list[BaseMessage],
    profile: UserProfileDocument,
    dynamic_profile: dict[str, Any] | None,
    memory_snapshot: dict[str, Any] | None,
    session: ChatSessionState,
) -> tuple[AssessmentPostUpdateResult, DynamicProfilePatch]:
    """执行回复后的异步评测与动态档案后处理分析。"""

    settings = get_settings()
    questions = [
        {
            "question_id": question.question_id,
            "text": question.text,
        }
        for question in list_questions()
    ]
    current_question_state = (
        session.get_question_state(session.last_selected_question_id)
        if session.last_selected_question_id
        else None
    )
    system_prompt = (
        "你是 Psy-bot 的隐藏评测 Agent。"
        "你只输出 JSON，不和用户对话。"
        "你的任务是判断本轮用户回复是否足以让当前题落值，同时决定是否继续追当前题。"
        "如果当前题已经连续多次追问且仍无有效信号，应该关闭当前题并按 0 记分，再换下一题。"
        f"同一题最大尝试次数配置为 {settings.assessment_same_question_max_attempts}。"
        "如果用户明显表现出不耐烦、拒绝继续追问某个方向，也优先关闭当前题并换题。"
        "动态档案补丁只能写稳定信息，不能抄用户寒暄原话。"
    )
    user_prompt = f"""
请根据下面上下文输出 JSON：
用户最新输入：
{_compact_text(user_input)}

本轮助手回复：
{_compact_text(assistant_reply)}

最近对话摘录：
{_conversation_excerpt(messages)}

静态档案摘要：
{profile.to_summary_text()}

动态档案：
{json.dumps(dynamic_profile or {}, ensure_ascii=False)}

记忆快照：
{json.dumps(memory_snapshot or {}, ensure_ascii=False)}

会话状态：
- turn_count: {session.turn_count}
- last_selected_question_id: {session.last_selected_question_id}
- completion_ratio: {session.completion_ratio}
- stagnation_turns: {session.stagnation_turns}
- assessment_items: {_question_state_summary(session)}
- current_question_state: {json.dumps(current_question_state.model_dump(mode="json"), ensure_ascii=False) if current_question_state else "null"}
- current_next_assessment_question: {json.dumps(session.next_assessment_question.model_dump(mode="json"), ensure_ascii=False) if session.next_assessment_question else "null"}

量表题目：
{json.dumps(questions, ensure_ascii=False)}

JSON 字段要求：
{{
  "question_id": 1,
  "question_targeted": true,
  "value": null,
  "evidence": "一句证据",
  "progressed": false,
  "close_current_question": false,
  "close_as_zero": false,
  "next_assessment_question": {{
    "question_id": 2,
    "question_text": "题面",
    "target_signal": "下一轮要确认的信号",
    "bridge_from_current_topic": "如何从当前话题桥过去",
    "probe_style": "顺着本人轻问|第三方小场景|借素材换位",
    "must_appear_in_reply": true,
    "avoid_repeating_probe": true,
    "repeat_guard_note": "提醒不要重复上一轮问法",
    "guidance_text": "给主回复看的简洁指令",
    "push_mode": false,
    "reason": "为什么选这题"
  }},
  "forced_completion": false,
  "completion_result": null,
  "dynamic_profile_patch": {{
    "should_update": false,
    "summary": "稳定摘要",
    "preferences": [],
    "recent_topics": [],
    "current_state_patch": {{}},
    "support_needs": [],
    "memory_summary": "",
    "memory_facts": [],
    "reason": "一句话"
  }},
  "failure_reason": ""
}}
""".strip()

    model_result, failure_reason = _invoke_structured_model(
        model=model,
        schema=PostTurnAnalysisBundle,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    if model_result is None:
        return _build_failed_post_update(
            session=session,
            failure_reason=failure_reason,
        )

    next_question = _sanitize_next_assessment_question(model_result.next_assessment_question)
    dynamic_patch = _sanitize_dynamic_profile_patch(model_result.dynamic_profile_patch)
    post_update = AssessmentPostUpdateResult(
        question_id=model_result.question_id or session.last_selected_question_id,
        question_targeted=bool(model_result.question_targeted),
        value=model_result.value,
        answer_choice=_resolve_post_update_answer_choice(
            question_id=model_result.question_id or session.last_selected_question_id,
            raw_choice=getattr(model_result, "answer_choice", None),
            raw_value=model_result.value,
        ),
        evidence=_compact_text(model_result.evidence),
        progressed=bool(model_result.progressed),
        completion_ratio=session.completion_ratio,
        stagnation_turns=session.stagnation_turns,
        close_current_question=bool(model_result.close_current_question),
        close_as_zero=bool(model_result.close_as_zero),
        resolution_source=_compact_text(getattr(model_result, "resolution_source", "")),
        next_assessment_question=next_question or NextAssessmentQuestion(),
        forced_completion=bool(model_result.forced_completion),
        completion_result=model_result.completion_result,
        failure_reason=_compact_text(model_result.failure_reason),
    )
    return post_update, dynamic_patch


def apply_assessment_post_update(
    *,
    session: ChatSessionState,
    post_update: AssessmentPostUpdateResult,
) -> tuple[ChatSessionState, AssessmentPostUpdateResult]:
    """将评测更新结果应用回会话状态，并同步三值作答与选题推进。"""

    now = utc_now_iso()
    settings = get_settings()
    max_attempts = settings.assessment_same_question_max_attempts
    updated_items = list(session.assessment_items)
    normalized = post_update.model_copy()
    actual_progressed = False
    next_question = _sanitize_next_assessment_question(post_update.next_assessment_question)

    if normalized.question_id is not None:
        next_items: list[Any] = []
        for item in updated_items:
            if item.question_id != normalized.question_id:
                next_items.append(item)
                continue

            next_item = item
            if normalized.question_targeted:
                next_item = next_item.model_copy(
                    update={
                        "attempt_count": next_item.attempt_count + 1,
                        "last_probe_turn": session.turn_count,
                        "last_probe_summary": normalized.evidence[:120],
                    }
                )

            answer_choice = _resolve_post_update_answer_choice(
                question_id=normalized.question_id,
                raw_choice=normalized.answer_choice,
                raw_value=normalized.value,
            )

            if (
                normalized.question_targeted
                and answer_choice == AssessmentAnswerChoice.UNANSWERED.value
                and not next_item.is_answered()
                and next_item.attempt_count >= max_attempts
            ):
                answer_choice = AssessmentAnswerChoice.MORE_OR_LESS.value
                normalized = normalized.model_copy(
                    update={
                        "answer_choice": answer_choice,
                        "value": _answer_choice_to_binary_value(
                            normalized.question_id,
                            answer_choice,
                        ),
                        "close_current_question": True,
                        "close_as_zero": False,
                        "evidence": normalized.evidence or "三次仍模糊",
                        "resolution_source": "attempt_limit_more_or_less",
                    }
                )
            elif (
                normalized.close_current_question
                and answer_choice == AssessmentAnswerChoice.UNANSWERED.value
            ):
                normalized = normalized.model_copy(
                    update={
                        "close_as_zero": False,
                        "evidence": normalized.evidence or "证据仍模糊",
                        "resolution_source": normalized.resolution_source
                        or "switch_unresolved",
                    }
                )
            else:
                normalized = normalized.model_copy(
                    update={
                        "answer_choice": answer_choice,
                        "value": _answer_choice_to_binary_value(
                            normalized.question_id,
                            answer_choice,
                        ),
                        "resolution_source": normalized.resolution_source
                        or (
                            "model_judged"
                            if answer_choice != AssessmentAnswerChoice.UNANSWERED.value
                            else ""
                        ),
                    }
                )

            if (
                normalized.answer_choice != AssessmentAnswerChoice.UNANSWERED.value
                and not next_item.is_answered()
            ):
                actual_progressed = True
                next_item = next_item.model_copy(
                    update={
                        "answer_choice": normalized.answer_choice,
                        "value": normalized.value,
                        "evidence": normalized.evidence,
                        "updated_at": now,
                        "status": "closed",
                        "resolution_source": normalized.resolution_source or "model_judged",
                    }
                )
            elif (
                normalized.close_current_question
                and (
                    normalized.answer_choice != AssessmentAnswerChoice.UNANSWERED.value
                    or next_item.attempt_count >= max_attempts
                )
            ):
                next_item = next_item.model_copy(
                    update={
                        "status": "closed",
                        "resolution_source": normalized.resolution_source
                        or next_item.resolution_source,
                    }
                )
            next_items.append(next_item)
        updated_items = next_items

    answered_count = sum(1 for item in updated_items if item.is_answered())
    completion_ratio = round(answered_count / len(updated_items), 4) if updated_items else 0.0
    stagnation_turns = 0 if actual_progressed else session.stagnation_turns + 1
    covered_question_ids = [
        item.question_id
        for item in updated_items
        if item.is_answered() or item.attempt_count > 0
    ]
    uncovered_question_ids = [
        item.question_id
        for item in updated_items
        if item.question_id not in covered_question_ids
    ]
    coverage_ratio = (
        round(len(covered_question_ids) / len(updated_items), 4)
        if updated_items
        else 0.0
    )

    keep_current_question = (
        normalized.question_targeted
        and normalized.answer_choice == AssessmentAnswerChoice.UNANSWERED.value
        and not normalized.close_current_question
    )
    current_question_id = normalized.question_id or session.last_selected_question_id

    if next_question and next_question.question_id and (
        actual_progressed or normalized.close_current_question
    ):
        next_selected_question_id = next_question.question_id
        next_session_question = next_question
    elif keep_current_question and current_question_id is not None:
        next_selected_question_id = current_question_id
        if (
            session.next_assessment_question is not None
            and session.next_assessment_question.question_id == current_question_id
        ):
            next_session_question = session.next_assessment_question
        else:
            next_session_question = _default_next_assessment_question(current_question_id)
    elif normalized.close_current_question:
        next_selected_question_id = None
        next_session_question = None
    else:
        next_selected_question_id = normalized.question_id or session.last_selected_question_id
        if next_selected_question_id is None:
            next_session_question = session.next_assessment_question
        elif next_question and next_question.question_id == next_selected_question_id:
            next_session_question = next_question
        elif (
            session.next_assessment_question is not None
            and session.next_assessment_question.question_id == next_selected_question_id
        ):
            next_session_question = session.next_assessment_question
        else:
            next_session_question = _default_next_assessment_question(next_selected_question_id)

    updated_session = session.model_copy(
        update={
            "assessment_items": updated_items,
            "completion_ratio": completion_ratio,
            "stagnation_turns": stagnation_turns,
            "last_selected_question_id": next_selected_question_id,
            "next_assessment_question": next_session_question,
            "updated_at": now,
            "extra": {
                **session.extra,
                "covered_question_ids": covered_question_ids,
                "uncovered_question_ids": uncovered_question_ids,
                "coverage_ratio": coverage_ratio,
            },
        }
    )
    normalized = normalized.model_copy(
        update={
            "progressed": actual_progressed,
            "completion_ratio": completion_ratio,
            "stagnation_turns": stagnation_turns,
        }
    )
    return updated_session, normalized
