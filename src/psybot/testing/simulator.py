"""外部模拟用户测试工具与结果对比逻辑。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import json
import random
import re
import uuid

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from ..config import Settings, get_settings
from ..domain import (
    AssessmentAnswerChoice,
    LonelinessAnswer,
    LonelinessAnswerChoice,
    LonelinessAssessmentResult,
    UserProfileDocument,
    calculate_assessment_result,
    get_question_anchor,
    get_question,
    list_questions,
)

try:
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover
    ChatOpenAI = None


SIMULATOR_OUTPUT_MAX_TOKENS = 220


class PersonaOverlay(BaseModel):
    """描述模拟用户在固定场景中的说话风格覆盖层。"""

    tone: str
    initiative: str
    guardedness: str
    emotional_openness: str
    reply_length: str


class SimulatedUserScenario(BaseModel):
    """描述一组可复现的模拟用户测试场景。"""

    scenario_id: str
    profile_id: str
    target_level: str
    target_question_truths: dict[str, int]
    persona_overlay: PersonaOverlay
    opening_style: str
    notes: str = ""
    retrieval_hooks: list[str] = Field(default_factory=list)


class SimulatedUserTurnResult(BaseModel):
    """描述模拟用户一轮回复的结构化结果。"""

    reply: str
    consistency_notes: str = ""
    referenced_question_ids: list[int] = Field(default_factory=list)


class QuestionMatchRecord(BaseModel):
    """描述单题真值与系统判断的对比结果。"""

    question_id: int
    expected_value: int
    observed_choice: str = AssessmentAnswerChoice.UNANSWERED.value
    observed_value: int | None = None
    raw_observed_value: int | None = None
    matched: bool = False
    expected_question_text: str = ""


class SimulationRunSummary(BaseModel):
    """描述一次完整模拟对话回放的最终结果摘要。"""

    run_id: str
    scenario_id: str
    profile_id: str
    target_level: str
    observed_level: str | None = None
    completed: bool = False
    completion_ratio: float = 0.0
    organic_answered_count: int = 0
    finalized_answered_count: int = 0
    yes_count: int = 0
    no_count: int = 0
    more_or_less_count: int = 0
    unanswered_count: int = 0
    yes_no_ratio: float = 0.0
    forced_more_or_less_count: int = 0
    total_turns: int = 0
    matched_questions: int = 0
    total_questions: int = 0
    question_matches: list[QuestionMatchRecord] = Field(default_factory=list)
    retrieval_turns: int = 0
    active_search_turns: int = 0
    passive_search_turns: int = 0
    question_end_turn_ratio: float = 0.0
    multi_question_reply_count: int = 0
    failure_reasons: list[str] = Field(default_factory=list)
    artifacts_path: str = ""


class _SimulatedUserResponseSchema(BaseModel):
    """约束模拟用户模型输出的最小结构。"""

    reply: str
    consistency_notes: str = ""
    referenced_question_ids: list[int] = Field(default_factory=list)


def _short_line(value: str, limit: int = 60) -> str:
    """将长文本压缩成单行短句。"""

    normalized = re.sub(r"\s+", " ", value).strip()
    if len(normalized) <= limit:
        return normalized
    return normalized[: max(limit - 1, 0)].rstrip() + "…"


def _extract_json_payload(text: str) -> dict[str, object]:
    """从模型文本中提取第一个 JSON 对象。"""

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
                    return json.loads(text[start:index + 1])
    raise ValueError("未能从模拟用户输出中解析 JSON。")


def _message_text(message: BaseMessage | object) -> str:
    """提取 LangChain 消息中的纯文本内容。"""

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


def _repo_root() -> Path:
    """返回当前仓库根目录。"""

    return Path(__file__).resolve().parents[3]


def _scenario_dir(base_dir: str | Path | None = None) -> Path:
    """返回模拟场景目录。"""

    if base_dir is not None:
        return Path(base_dir)
    return _repo_root() / "tests" / "fixtures" / "simulator_scenarios"


def _normalize_question_truths(question_truths: dict[str, int] | dict[int, int]) -> dict[int, int]:
    """将题目真值映射规范化为整数键。"""

    normalized: dict[int, int] = {}
    question_ids = {question.question_id for question in list_questions()}
    for raw_question_id, raw_value in question_truths.items():
        question_id = int(raw_question_id)
        if question_id not in question_ids:
            raise ValueError(f"未知题号：{question_id}")
        if int(raw_value) not in {0, 1}:
            raise ValueError(f"题目 {question_id} 的真值必须是 0 或 1。")
        normalized[question_id] = int(raw_value)
    if len(normalized) != len(question_ids):
        raise ValueError("模拟场景必须给出全部 11 题真值。")
    return normalized


def build_expected_assessment_result(
    *,
    scenario: SimulatedUserScenario,
    thread_id: str,
    created_at: str,
) -> LonelinessAssessmentResult:
    """根据场景隐藏真值构建期望评测结果。"""

    answers: list[LonelinessAnswer] = []
    normalized_truths = _normalize_question_truths(scenario.target_question_truths)
    for question_id in sorted(normalized_truths):
        question = get_question(question_id)
        value = normalized_truths[question_id]
        if question.direction.value == "negative":
            choice = LonelinessAnswerChoice.YES if value == 1 else LonelinessAnswerChoice.NO
        else:
            choice = LonelinessAnswerChoice.NO if value == 1 else LonelinessAnswerChoice.YES
        answers.append(LonelinessAnswer(question_id=question_id, choice=choice))

    result = calculate_assessment_result(
        user_id=scenario.profile_id,
        thread_id=thread_id,
        answers=answers,
        created_at=created_at,
    )
    if scenario.target_level and scenario.target_level != result.level:
        raise ValueError(
            f"场景 {scenario.scenario_id} 的 target_level={scenario.target_level} 与真值计算结果 {result.level} 不一致。"
        )
    return result


def load_simulated_user_scenarios(
    base_dir: str | Path | None = None,
) -> list[SimulatedUserScenario]:
    """从场景目录加载全部模拟用户场景。"""

    scenario_dir = _scenario_dir(base_dir)
    scenarios: list[SimulatedUserScenario] = []
    for path in sorted(scenario_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        scenario = SimulatedUserScenario.model_validate(payload)
        build_expected_assessment_result(
            scenario=scenario,
            thread_id=f"scenario-check-{uuid.uuid4().hex[:8]}",
            created_at="2026-03-14T00:00:00+00:00",
        )
        scenarios.append(scenario)
    if not scenarios:
        raise FileNotFoundError(f"未找到模拟场景文件：{scenario_dir}")
    return scenarios


def pick_simulated_user_scenario(
    scenarios: Sequence[SimulatedUserScenario],
    *,
    scenario_id: str | None = None,
    seed: int | None = None,
) -> SimulatedUserScenario:
    """按显式场景 ID 或随机种子选择一个模拟场景。"""

    if scenario_id:
        for scenario in scenarios:
            if scenario.scenario_id == scenario_id:
                return scenario
        raise KeyError(f"未找到场景：{scenario_id}")

    rng = random.Random(seed)
    return rng.choice(list(scenarios))


def build_simulator_model(
    settings: Settings,
    *,
    override_model: str | None = None,
) -> object:
    """根据配置构建模拟用户使用的对话模型。"""

    if ChatOpenAI is None:
        raise ImportError("未安装 langchain-openai，无法构建模拟用户模型。")
    if not settings.api.openai_api_key:
        raise ValueError("缺少 OPENAI_API_KEY，无法构建模拟用户模型。")

    model_name = (
        override_model
        or settings.models.simulator_model
        or settings.models.chat_model
        or settings.models.default_model
    )
    return ChatOpenAI(
        model=model_name,
        api_key=settings.api.openai_api_key,
        base_url=settings.api.openai_base_url,
        temperature=0.0,
    )


def _build_hidden_truth_lines(scenario: SimulatedUserScenario) -> list[str]:
    """将 11 题隐藏真值整理为供模拟用户模型阅读的内部描述。"""

    normalized_truths = _normalize_question_truths(scenario.target_question_truths)
    truth_lines: list[str] = []
    for question_id in sorted(normalized_truths):
        alias = _short_line(get_question_anchor(question_id).canonical_focus, limit=12)
        signal = normalized_truths[question_id]
        truth_lines.append(f"Q{question_id}(signal={signal},{alias})")
    return truth_lines


def _build_visible_history_messages(messages: Sequence[BaseMessage]) -> list[str]:
    """提取模拟用户真正应该看到的用户与助手文本历史。"""

    lines: list[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            lines.append(f"用户: {_message_text(message)}")
        elif isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            lines.append(f"助手: {_message_text(message)}")
    return lines[-3:]


def _estimate_visible_turn_number(messages: Sequence[BaseMessage]) -> int:
    """根据可见对话粗略估算当前来到第几轮。"""

    human_count = sum(1 for message in messages if isinstance(message, HumanMessage))
    return max(human_count + 1, 1)


def _build_compact_profile_summary(profile: UserProfileDocument) -> str:
    """生成供模拟用户模型使用的紧凑档案摘要。"""

    static_profile = profile.static_profile
    parts = [
        f"身份={static_profile.identity or static_profile.name}",
        f"城市={static_profile.city or '未知'}",
        f"婚姻={static_profile.marital_status or '未提供'}",
        f"语气={static_profile.communication_style.tone or '自然'}",
    ]
    if static_profile.persona_traits:
        parts.append(
            f"特点={','.join(static_profile.persona_traits[:2])}"
        )
    if static_profile.interests:
        parts.append(f"兴趣={','.join(static_profile.interests[:2])}")
    if static_profile.support_system:
        parts.append(f"身边人={','.join(static_profile.support_system[:1])}")
    return "；".join(parts)


def _build_compact_scenario_note(scenario: SimulatedUserScenario) -> str:
    """生成紧凑的场景备注文本。"""

    return _short_line(scenario.notes or "无", limit=48)


def _build_truth_guardrails(scenario: SimulatedUserScenario) -> str:
    """生成约束模拟用户别把 0 题说得过度负面的简短提醒。"""

    normalized_truths = _normalize_question_truths(scenario.target_question_truths)
    zero_aliases: list[str] = []
    positive_aliases: list[str] = []
    for question_id in sorted(normalized_truths):
        alias = _short_line(get_question_anchor(question_id).canonical_focus, limit=12)
        if normalized_truths[question_id] == 0 and len(zero_aliases) < 4:
            zero_aliases.append(f"Q{question_id}:{alias}")
        if normalized_truths[question_id] == 1 and len(positive_aliases) < 4:
            positive_aliases.append(f"Q{question_id}:{alias}")
    zero_part = "；".join(zero_aliases) if zero_aliases else "无"
    positive_part = "；".join(positive_aliases) if positive_aliases else "无"
    return (
        "隐藏真值里 signal=1 表示这题的孤独信号存在；signal=0 表示这题这方面支撑还在。"
        f"signal=0 的题别夸大成“没人、白说、完全找不到人”：{zero_part}。"
        "如果被直接问到 signal=0 的题，先说现有支撑，再说限制或犹豫。"
        f"signal=1 的题一旦被问到，要顺着真实缺口回答，不要默认说轻：{positive_part}。"
    )


def _build_truth_response_rules(scenario: SimulatedUserScenario) -> str:
    """生成更具体的真值暴露规则，减少模拟用户长期含糊其辞。"""

    truths = _normalize_question_truths(scenario.target_question_truths)
    rules: list[str] = [
        "如果对方连续两次以上碰到同一类支持/亲近话题，不要一直打太极，要更明确说出真实状态。",
        "如果某题真值是 0，回复里优先出现“其实有人在/够用/不算少/真有事还是会回会帮”这类明确反向证据。",
        "如果某题真值是 1，回复里优先出现“确实缺/没有/说了也接不住/不知道找谁/还是差一点”这类明确缺口。",
    ]
    if truths.get(8) == 0 and truths.get(9) == 1:
        rules.append("如果聊到信任和亲近，优先说成“有一两个真信任的人，但整体上亲近的人还是不算多”。")
    if truths.get(2) == 0 and truths.get(9) == 1:
        rules.append("如果聊到知心和亲近，优先说成“有能聊深的人，但整体上同频又亲近的人还是偏少”。")
    if truths.get(5) == 1 and all(truths.get(qid) == 0 for qid in (7, 8, 10, 11)):
        rules.append("如果聊到怀念和支持，优先说成“支持还在，但还是会想念更亲近、更放松的相处感觉”。")
    if any(truths.get(qid) == 1 for qid in (2, 6)) and all(truths.get(qid) == 0 for qid in (7, 11)):
        rules.append("如果聊到求助和交心，优先说成“真有事并不是完全没人回，但真正能聊深、能放心开口的人还是缺”。")
    if all(truths.get(qid) == 0 for qid in (1, 2, 3, 4, 6, 7, 8, 10, 11)):
        rules.append("这个场景整体不高孤独，被问到相关题时不要总回“说不清”，要更直接给出“其实还好/不至于/有人在”。")
    return " ".join(rules)


def _build_retrieval_hooks_text(scenario: SimulatedUserScenario) -> str:
    """将场景中的兴趣钩子整理成紧凑提示，帮助触发主动检索。"""

    hooks = [_short_line(item, limit=16) for item in scenario.retrieval_hooks if str(item).strip()]
    if not hooks:
        return "无"
    return "；".join(hooks[:4])


def _invoke_simulator_model(
    *,
    model: object,
    system_prompt: str,
    user_prompt: str,
) -> SimulatedUserTurnResult:
    """调用模拟用户模型并返回结构化回复。"""

    if model is None or not hasattr(model, "invoke"):
        raise ValueError("模拟用户模型不可用。")

    bind = getattr(model, "bind", None)
    if callable(bind):
        for key in ("max_completion_tokens", "max_tokens"):
            try:
                model = bind(**{key: SIMULATOR_OUTPUT_MAX_TOKENS})
                break
            except Exception:
                continue

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    with_structured_output = getattr(model, "with_structured_output", None)
    if callable(with_structured_output):
        try:
            response = with_structured_output(_SimulatedUserResponseSchema).invoke(messages)
            payload = (
                response.model_dump(mode="json")
                if isinstance(response, _SimulatedUserResponseSchema)
                else _SimulatedUserResponseSchema.model_validate(response).model_dump(mode="json")
            )
            return SimulatedUserTurnResult.model_validate(payload)
        except Exception:
            pass

    raw_response = model.invoke(messages)
    payload = _extract_json_payload(_message_text(raw_response))
    return SimulatedUserTurnResult.model_validate(payload)


def _sanitize_simulated_reply(reply: str) -> str:
    """清洗模拟用户回复中的结构化残片与多余空白。"""

    cleaned = re.sub(r"^[\"'`\s]+|[\"'`\s]+$", "", str(reply).strip())
    cleaned = re.sub(r"[}`]+$", "", cleaned).strip()
    return cleaned


def _looks_like_assistant_reply(reply: str) -> bool:
    """判断模拟用户回复是否误写成了安慰或建议式助手口吻。"""

    normalized = reply.strip()
    suspicious_patterns = [
        r"(^|。|，)(我理解|理解你|辛苦了)",
        r"(早点睡|先睡吧|晚安)",
        r"(你可以|你先|建议你)",
        r"(没事|别想太多)",
    ]
    return any(re.search(pattern, normalized) for pattern in suspicious_patterns)


def generate_simulated_user_reply(
    *,
    model: object,
    scenario: SimulatedUserScenario,
    profile: UserProfileDocument,
    conversation: Sequence[BaseMessage],
    opening: bool = False,
) -> SimulatedUserTurnResult:
    """生成模拟用户在当前回合的自然回复。"""

    history_lines = _build_visible_history_messages(conversation)
    turn_number = _estimate_visible_turn_number(conversation)
    compact_profile = _build_compact_profile_summary(profile)
    compact_notes = _build_compact_scenario_note(scenario)
    truth_guardrails = _build_truth_guardrails(scenario)
    truth_response_rules = _build_truth_response_rules(scenario)
    retrieval_hooks = _build_retrieval_hooks_text(scenario)
    hook_instruction = (
        "If this is turn 3 or later and the assistant is still generic, you should naturally mention one concrete hook once."
        if turn_number >= 3 and scenario.retrieval_hooks
        else "Use hooks only when they fit naturally."
    )
    system_prompt = "\n".join(
        [
            "You simulate a real user, not an assistant.",
            "Stay faithful to hidden truths and persona. Hidden truth beats politeness.",
            "Reply in 1 or 2 short natural sentences.",
            "Return JSON only with keys: reply, consistency_notes, referenced_question_ids.",
            "If a truth is 0, do not exaggerate it into 'nobody', 'useless', or 'completely unsupported'.",
            "If a truth is 1, do not soften it into 'basically fine'.",
            "Practical help and emotional closeness are different.",
            "Q2 means 是否缺一个真正知心、能聊深的人.",
            "Q7 means 真遇到具体麻烦时有没有人能搭把手.",
            "Q8 means 有没有至少一两个你完全信任、敢托付的人.",
            "Q9 means 让你觉得亲近、相处不累的人够不够.",
            "Q10 means 心里堵的时候有没有人愿意听你说日常烦恼.",
            "Q11 means 当你需要朋友支持时，能不能联系到并得到回应.",
            "Being able to meet people or chat casually does not equal emotional closeness.",
            "If Q7/Q11 truth is 0, keep one or two usable helpers in the story even if asking feels awkward.",
            "If Q1/Q3/Q5/Q10 truth is 1, answer more plainly when touched, not only 'maybe a little'.",
            "Do not merge Q7 with Q11, and do not merge Q8/Q9/Q10 into one vague emotional answer unless the assistant truly asks in a mixed way.",
            "If Q2/Q8/Q9 truth is 1, casual contact does not cancel the lack of someone to really open up to.",
            "If asked repeatedly, you may stay guarded or brief, but remain consistent.",
            "If the assistant clearly touches the same truth more than once, stop hedging and answer that truth more explicitly.",
            "If the conversation becomes flat, you may naturally mention one concrete interest hook from the scenario.",
            "Interest hooks are only for making the chat feel real and may help trigger content retrieval; do not dump a list.",
            hook_instruction,
        ]
    )
    opening_instruction = (
        "This is the opening turn. Start like a real person and do not explain background."
        if opening
        else "Reply naturally to the last assistant message."
    )
    user_prompt = "\n".join(
        [
            f"档案：{compact_profile}",
            (
                "人设："
                f"tone={scenario.persona_overlay.tone};"
                f"initiative={scenario.persona_overlay.initiative};"
                f"guardedness={scenario.persona_overlay.guardedness};"
                f"openness={scenario.persona_overlay.emotional_openness};"
                f"length={scenario.persona_overlay.reply_length}"
            ),
            f"开场风格：{scenario.opening_style}",
            f"场景备注：{compact_notes}",
            f"兴趣钩子：{retrieval_hooks}",
            f"当前轮次：{turn_number}",
            "隐藏真值：" + " | ".join(_build_hidden_truth_lines(scenario)),
            "口径提醒：" + truth_guardrails,
            "显式暴露规则：" + truth_response_rules,
            "最近对话：",
            *(history_lines or ["(empty)"]),
            opening_instruction,
            "Requirements: respond from the user's perspective only.",
            "Do not comfort, advise, or analyze the other side.",
            "Answer the latest assistant message first; do not always ask back.",
            "If the assistant touches a hidden truth, reveal the real state instead of glossing over it.",
            "If the other side is just small-talking, you may occasionally bring up one concrete hook like food, movie, trip, news, show, exercise, or daily routine.",
            "If turn_number >= 3 and no concrete topic has really started, prefer mentioning one hook over giving another vague reply.",
            "When you mention a hook, prefer saying it as a concrete interest or request, like 想吃什么、想看什么、最近在关注什么、周末想去哪儿，不要只丢名词。",
            "Across a long chat, it is acceptable to mention one or two different hooks at different moments, but still keep each turn short.",
            "Do not force a hook every turn; use it only when it feels natural.",
        ]
    )
    result = _invoke_simulator_model(
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
    )
    sanitized_reply = _sanitize_simulated_reply(result.reply)
    if not opening and _looks_like_assistant_reply(sanitized_reply):
        retry_prompt = user_prompt + "\nRewrite from the user's perspective only."
        result = _invoke_simulator_model(
            model=model,
            system_prompt=system_prompt,
            user_prompt=retry_prompt,
        )
        sanitized_reply = _sanitize_simulated_reply(result.reply)
    return result.model_copy(update={"reply": sanitized_reply})


def extract_show_tool_calls(messages: Sequence[BaseMessage]) -> list[dict[str, object]]:
    """从消息列表中提取 Studio 会展示的 synthetic tool calls。"""

    tool_calls: list[dict[str, object]] = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        if not bool(getattr(message, "additional_kwargs", {}).get("synthetic")):
            continue
        raw_content = _message_text(message)
        try:
            parsed_output: object = json.loads(raw_content)
        except json.JSONDecodeError:
            parsed_output = raw_content
        tool_calls.append(
            {
                "display_name": getattr(message, "name", "") or "",
                "tool_call_id": getattr(message, "tool_call_id", "") or "",
                "output": parsed_output,
            }
        )
    return tool_calls


def compare_assessment_against_truth(
    *,
    scenario: SimulatedUserScenario,
    session_payload: dict[str, object],
    completion_result: dict[str, object] | None,
    thread_id: str,
    created_at: str,
    artifacts_path: str,
    retrieval_turns: int,
    active_search_turns: int,
    passive_search_turns: int,
    question_end_turn_ratio: float,
    multi_question_reply_count: int,
    failure_reasons: Sequence[str],
) -> SimulationRunSummary:
    """将系统当前评测状态与场景隐藏真值做逐题对比。"""

    expected_result = build_expected_assessment_result(
        scenario=scenario,
        thread_id=thread_id,
        created_at=created_at,
    )
    observed_level: str | None = None
    raw_choices: dict[int, str] = {}
    finalized_choices: dict[int, str] = {}
    observed_values: dict[int, int | None] = {}
    completion_ratio = float(session_payload.get("completion_ratio", 0.0) or 0.0)
    completed = False
    organic_answered_count = 0
    finalized_answered_count = 0

    assessment_items = list(session_payload.get("assessment_items", []) or [])
    for item in assessment_items:
        question_id = int(item.get("question_id"))
        raw_choice = str(
            item.get("answer_choice")
            or _binary_value_to_choice(
                question_id=question_id,
                value=item.get("value"),
            )
            or AssessmentAnswerChoice.UNANSWERED.value
        )
        raw_choices[question_id] = raw_choice

    organic_answered_count = sum(
        1
        for choice in raw_choices.values()
        if choice != AssessmentAnswerChoice.UNANSWERED.value
    )

    for question in list_questions():
        raw_choice = raw_choices.get(
            question.question_id,
            AssessmentAnswerChoice.UNANSWERED.value,
        )
        finalized_choice = (
            raw_choice
            if raw_choice != AssessmentAnswerChoice.UNANSWERED.value
            else AssessmentAnswerChoice.MORE_OR_LESS.value
        )
        finalized_choices[question.question_id] = finalized_choice
        observed_values[question.question_id] = _choice_to_binary_value(
            question_id=question.question_id,
            choice=finalized_choice,
        )
    finalized_answered_count = sum(
        1
        for choice in finalized_choices.values()
        if choice != AssessmentAnswerChoice.UNANSWERED.value
    )
    yes_count = sum(
        1 for choice in finalized_choices.values() if choice == AssessmentAnswerChoice.YES.value
    )
    no_count = sum(
        1 for choice in finalized_choices.values() if choice == AssessmentAnswerChoice.NO.value
    )
    more_or_less_count = sum(
        1
        for choice in finalized_choices.values()
        if choice == AssessmentAnswerChoice.MORE_OR_LESS.value
    )
    unanswered_count = sum(
        1
        for choice in finalized_choices.values()
        if choice == AssessmentAnswerChoice.UNANSWERED.value
    )
    non_none_count = yes_count + no_count + more_or_less_count
    yes_no_ratio = round((yes_count + no_count) / non_none_count, 4) if non_none_count else 0.0
    forced_more_or_less_count = sum(
        1
        for item in assessment_items
        if str(item.get("answer_choice") or "") == AssessmentAnswerChoice.MORE_OR_LESS.value
        and str(item.get("resolution_source") or "")
        in {"attempt_limit_more_or_less", "forced_endgame_more_or_less", "closed_more_or_less"}
    )
    if completion_result:
        organic_answered_count = int(
            completion_result.get("organic_answered_count", organic_answered_count) or 0
        )
        finalized_answered_count = int(
            completion_result.get("finalized_answered_count", finalized_answered_count) or 0
        )
        forced_more_or_less_count = len(
            list(completion_result.get("attempt_limit_more_or_less_question_ids", []) or [])
        ) + len(
            list(completion_result.get("forced_endgame_more_or_less_question_ids", []) or [])
        )

    if completion_result and isinstance(completion_result.get("assessment_result"), dict):
        observed_assessment = LonelinessAssessmentResult.model_validate(
            completion_result["assessment_result"]
        )
        observed_level = observed_assessment.level
        completed = True
    else:
        answers: list[LonelinessAnswer] = []
        for question_id in sorted(finalized_choices):
            answers.append(
                LonelinessAnswer(
                    question_id=question_id,
                    choice=LonelinessAnswerChoice(finalized_choices[question_id]),
                )
            )
        observed_level = calculate_assessment_result(
            user_id=scenario.profile_id,
            thread_id=thread_id,
            answers=answers,
            created_at=created_at,
        ).level

    question_matches: list[QuestionMatchRecord] = []
    expected_truths = _normalize_question_truths(scenario.target_question_truths)
    matched_questions = 0
    for question_id in sorted(expected_truths):
        raw_choice = raw_choices.get(question_id, AssessmentAnswerChoice.UNANSWERED.value)
        observed_choice = finalized_choices.get(
            question_id,
            AssessmentAnswerChoice.MORE_OR_LESS.value,
        )
        raw_observed_value = _choice_to_binary_value(
            question_id=question_id,
            choice=raw_choice,
        )
        observed_value = observed_values.get(question_id)
        matched = observed_value == expected_truths[question_id]
        if matched:
            matched_questions += 1
        question_matches.append(
            QuestionMatchRecord(
                question_id=question_id,
                expected_value=expected_truths[question_id],
                observed_choice=observed_choice,
                observed_value=observed_value,
                raw_observed_value=raw_observed_value,
                matched=matched,
                expected_question_text=get_question(question_id).text,
            )
        )

    return SimulationRunSummary(
        run_id=f"sim-{uuid.uuid4().hex[:10]}",
        scenario_id=scenario.scenario_id,
        profile_id=scenario.profile_id,
        target_level=expected_result.level,
        observed_level=observed_level,
        completed=completed,
        completion_ratio=completion_ratio,
        organic_answered_count=organic_answered_count,
        finalized_answered_count=finalized_answered_count,
        yes_count=yes_count,
        no_count=no_count,
        more_or_less_count=more_or_less_count,
        unanswered_count=unanswered_count,
        yes_no_ratio=yes_no_ratio,
        forced_more_or_less_count=forced_more_or_less_count,
        total_turns=int(session_payload.get("turn_count", 0) or 0),
        matched_questions=matched_questions,
        total_questions=len(question_matches),
        question_matches=question_matches,
        retrieval_turns=retrieval_turns,
        active_search_turns=active_search_turns,
        passive_search_turns=passive_search_turns,
        question_end_turn_ratio=question_end_turn_ratio,
        multi_question_reply_count=multi_question_reply_count,
        failure_reasons=list(dict.fromkeys(str(reason) for reason in failure_reasons if reason)),
        artifacts_path=artifacts_path,
    )


def _binary_value_to_choice(
    *,
    question_id: int,
    value: object,
) -> str | None:
    """将旧二值评测结果回填成显式三值作答。"""

    if value not in {0, 1}:
        return None
    question = get_question(question_id)
    if question.direction.value == "negative":
        return (
            AssessmentAnswerChoice.YES.value
            if int(value) == 1
            else AssessmentAnswerChoice.NO.value
        )
    return (
        AssessmentAnswerChoice.NO.value
        if int(value) == 1
        else AssessmentAnswerChoice.YES.value
    )


def _choice_to_binary_value(
    *,
    question_id: int,
    choice: str,
) -> int | None:
    """将三值作答映射回兼容真值对比的二值结果。"""

    normalized_choice = choice or AssessmentAnswerChoice.UNANSWERED.value
    if normalized_choice == AssessmentAnswerChoice.UNANSWERED.value:
        return None
    if normalized_choice == AssessmentAnswerChoice.MORE_OR_LESS.value:
        return 1
    question = get_question(question_id)
    if question.direction.value == "negative":
        return 1 if normalized_choice == AssessmentAnswerChoice.YES.value else 0
    return 0 if normalized_choice == AssessmentAnswerChoice.YES.value else 1
