"""Studio Chat 工作流关键行为测试。"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from psybot.domain import (
    AssessmentPostUpdateResult,
    ChatSessionState,
    IntentPipelineResult,
    NextAssessmentQuestion,
)
from psybot.repositories import (
    ChatSessionRepository,
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
    UserProfileRepository,
)
from psybot.repositories.base import utc_now_iso
from psybot.workflows.studio_chat_workflow import (
    complete_assessment_if_needed,
    hydrate_session_cache,
    resolve_or_create_session,
)
from psybot.workflows.turn_analysis_workflow import (
    apply_assessment_post_update,
    analyze_turn,
    coordinate_assessment_turn,
    run_intent_pipeline,
)
from psybot.interfaces.langgraph_app import (
    _advance_direct_turn_streak,
    _perform_retrieval,
    _sanitize_assistant_identity_reply,
)


class _FakeJsonModel:
    """用于返回 JSON 文本的假模型。"""

    def __init__(self, payload: dict):
        """初始化假模型。"""

        self._payload = payload

    def invoke(self, messages):
        """返回 JSON 文本形式的结构化结果。"""

        _ = messages
        return AIMessage(content=json.dumps(self._payload, ensure_ascii=False))


class _CaptureJsonModel(_FakeJsonModel):
    """用于捕获提示词消息的假模型。"""

    def __init__(self, payload: dict):
        """初始化捕获型假模型。"""

        super().__init__(payload)
        self.last_messages = None

    def invoke(self, messages):
        """记录消息后返回 JSON 文本形式的结构化结果。"""

        self.last_messages = messages
        return super().invoke(messages)


class _FakeXhsService:
    """用于验证检索链路的假小红书服务。"""

    def is_available(self):
        """返回服务可用。"""

        return True, "ok"

    def search_note(self, query: str, require_num: int = 10):
        """返回固定搜索结果。"""

        _ = require_num
        return [
            {
                "note_id": "note-1",
                "title": f"{query}-title",
                "desc": "desc",
                "url": "https://example.com/note-1",
            }
        ]

    def get_homefeed_recommend(self, require_num: int = 10):
        """返回固定首页推荐。"""

        _ = require_num
        return [
            {
                "note_id": "home-1",
                "title": "home-title",
                "desc": "home-desc",
                "url": "https://example.com/home-1",
            }
        ]

    def get_note_info(self, note_url: str):
        """返回固定详情。"""

        return {
            "title": "detail-title",
            "content": f"detail for {note_url}",
            "url": note_url,
        }

    def get_note_comments(self, note_url: str):
        """返回固定评论。"""

        _ = note_url
        return ["comment-a", "comment-b"]


def test_resolve_or_create_session_binds_same_user_for_same_thread(tmp_path: Path):
    """验证同一线程会固定绑定同一随机用户。"""

    session_repository = ChatSessionRepository(tmp_path / "threads")
    profile_repository = UserProfileRepository()

    first_session, created = resolve_or_create_session(
        thread_id="thread-random",
        explicit_user_id=None,
        session_repository=session_repository,
        profile_repository=profile_repository,
    )
    second_session, created_again = resolve_or_create_session(
        thread_id="thread-random",
        explicit_user_id=None,
        session_repository=session_repository,
        profile_repository=profile_repository,
    )

    assert created is True
    assert created_again is False
    assert first_session.user_id == second_session.user_id


def test_analyze_turn_sanitizes_low_information_query():
    """验证模型分析返回低信息 query 时会清空并降级。"""

    profile = UserProfileRepository().get_profile("U001")
    session = ChatSessionState.build_default(
        thread_id="thread-001",
        user_id="U001",
        created_at=utc_now_iso(),
    ).model_copy(update={"first_turn_retrieval_completed": True})
    fake_model = _FakeJsonModel(
        {
            "intent": "active_search",
            "should_retrieve": True,
            "rewritten_query": "嗯嗯",
            "retrieval_source_preference": "search",
            "retrieval_reason": "测试",
            "assessment_goal": "",
            "confidence": 0.9,
            "reply_contract": {
                "response_mode": "retrieval_augmented",
                "should_reference_retrieval": True,
                "retrieval_use_style": "light",
                "must_weave_assessment_theme": False,
                "assessment_goal": "",
                "ask_strength": "light",
                "max_questions": 1,
                "style_focus": "自然聊天",
            },
            "dynamic_profile_patch": {
                "should_update": False,
                "summary": "",
                "preferences": [],
                "recent_topics": [],
                "current_state_patch": {},
                "support_needs": [],
                "memory_summary": "",
                "memory_facts": [],
                "reason": "测试",
            },
        }
    )

    result = analyze_turn(
        model=fake_model,
        user_input="嗯嗯",
        messages=[HumanMessage(content="嗯嗯")],
        profile=profile,
        dynamic_profile={},
        memory_snapshot={},
        session=session,
    )

    assert result.rewritten_query == ""
    assert result.should_retrieve is False
    assert result.intent == "direct"


def test_hydrate_session_cache_only_initializes_once(tmp_path: Path):
    """验证同一线程已有 cache 时不会重复重载。"""

    session = ChatSessionState.build_default(
        thread_id="thread-cache",
        user_id="U001",
        created_at=utc_now_iso(),
    )
    hydrated = hydrate_session_cache(
        session=session,
        profile_repository=UserProfileRepository(),
        dynamic_profile_repository=DynamicProfileRepository(tmp_path / "dynamic"),
        memory_repository=MemoryRepository(tmp_path / "runtime"),
        loneliness_repository=LonelinessRepository(tmp_path / "runtime"),
        report_repository=ReportRepository(tmp_path / "runtime"),
        recommendation_repository=RecommendationRepository(tmp_path / "runtime"),
    )
    second = hydrate_session_cache(
        session=hydrated,
        profile_repository=UserProfileRepository(),
        dynamic_profile_repository=DynamicProfileRepository(tmp_path / "dynamic"),
        memory_repository=MemoryRepository(tmp_path / "runtime"),
        loneliness_repository=LonelinessRepository(tmp_path / "runtime"),
        report_repository=ReportRepository(tmp_path / "runtime"),
        recommendation_repository=RecommendationRepository(tmp_path / "runtime"),
    )

    assert hydrated.cache is not None
    assert second.cache is not None
    assert hydrated.cache.last_loaded_at == second.cache.last_loaded_at


def test_retrieval_cooldown_skips_non_active_search():
    """验证检索冷却会阻止非主动搜索型检索。"""

    settings = type("S", (), {"retrieval_cooldown_turns": 2})()
    session = ChatSessionState.build_default(
        thread_id="thread-retrieval",
        user_id="U001",
        created_at=utc_now_iso(),
    ).model_copy(update={"turn_count": 5, "last_retrieval_turn": 4})
    intent_result = run_intent_pipeline(
        model=_FakeJsonModel(
            {
                "intent": "passive_search",
                "should_retrieve": True,
                "rewritten_query": "杭州旅行",
                "retrieval_mode": "passive_search",
                "retrieval_source_preference": "search",
                "retrieval_summary": "需要内容素材",
                "detail_used": False,
                "comment_used": False,
                "failure_reason": "",
            }
        ),
        user_input="想去杭州玩玩",
        messages=[HumanMessage(content="想去杭州玩玩")],
        profile=UserProfileRepository().get_profile("U001"),
        dynamic_profile={},
        memory_snapshot={},
        session=session,
    )

    summary, notes, trace = _perform_retrieval(
        intent_result=intent_result,
        session=session,
        settings=settings,
        xhs_service=_FakeXhsService(),
    )

    assert summary.source == "none"
    assert summary.degraded_reason.startswith("retrieval_cooldown")
    assert notes == []
    assert trace[-1]["output"]["reason"].startswith("cooldown_remaining")


def test_sanitize_assistant_identity_reply_removes_identity_sentence():
    """验证助手回复中的身份暴露句会被移除。"""

    reply = "你好，我是Psy-bot。杭州这两天风挺舒服的，你更想随便走走还是找点安静的地方待着？"

    sanitized = _sanitize_assistant_identity_reply(reply)

    assert "Psy-bot" not in sanitized
    assert "我是" not in sanitized
    assert "杭州" in sanitized


def test_run_intent_pipeline_forces_passive_search_after_two_direct_turns():
    """验证连续两轮 direct 后，第三轮会强制触发一次被动检索。"""

    profile = UserProfileRepository().get_profile("U001")
    session = ChatSessionState.build_default(
        thread_id="thread-passive-search",
        user_id="U001",
        created_at=utc_now_iso(),
    ).model_copy(update={"turn_count": 4, "direct_turn_streak": 2})
    fake_model = _FakeJsonModel(
        {
            "intent": "direct",
            "rewritten_query": "",
            "should_retrieve": False,
            "retrieval_mode": "none",
            "retrieval_source_preference": "none",
            "retrieval_summary": "",
            "detail_used": False,
            "comment_used": False,
            "failure_reason": "",
        }
    )

    result = run_intent_pipeline(
        model=fake_model,
        user_input="最近就打打羽毛球，周末宅着。",
        messages=[HumanMessage(content="最近就打打羽毛球，周末宅着。")],
        profile=profile,
        dynamic_profile={"recent_topics": ["周末放松"], "preferences": ["羽毛球"]},
        memory_snapshot={},
        session=session,
        retrieval_cooldown_remaining=0,
    )

    assert result.intent == "passive_search"
    assert result.should_retrieve is True
    assert result.retrieval_mode == "passive_search"
    assert result.retrieval_source_preference == "search"
    assert result.rewritten_query != ""


def test_active_search_resets_direct_turn_streak():
    """验证主动检索会清空连续 direct 计数。"""

    streak = _advance_direct_turn_streak(
        previous_streak=2,
        intent_result=IntentPipelineResult(intent="active_search"),
    )

    assert streak == 0


def test_coordinate_assessment_turn_prompt_contains_calibration_examples():
    """验证当前题聚焦判定提示词包含 yes/no 与 more_or_less 的校准边界。"""

    profile = UserProfileRepository().get_profile("U003")
    session = ChatSessionState.build_default(
        thread_id="thread-calibration",
        user_id="U003",
        created_at=utc_now_iso(),
    ).model_copy(update={"turn_count": 6})
    capture_model = _CaptureJsonModel(
        {
            "current_question_id": 2,
            "current_question_semantic_focus": "亲近关系",
            "turn_phase": "natural_probe",
            "should_probe_this_turn": True,
            "should_run_coach_revision": False,
            "stagnation_window": 0,
            "coach_trigger_reason": "",
            "current_turn_evaluation": {
                "question_id": 2,
                "question_targeted": True,
                "value": None,
                "evidence": "证据不足",
                "progressed": False,
                "completion_ratio": 0.0,
                "stagnation_turns": 0,
                "close_current_question": False,
                "close_as_zero": False,
                "next_assessment_question": {"question_id": 2},
            },
            "next_question_id": 2,
            "next_question_signal": "有没有那种真的聊得深、能放心开口的人",
            "next_assessment_question": {
                "question_id": 2,
                "question_text": "我缺少一个真正亲近、知心的朋友。",
                "target_signal": "有没有那种真的聊得深、能放心开口的人",
                "bridge_from_current_topic": "顺着最近聊天过渡到关系支持",
                "probe_style": "轻探",
                "must_appear_in_reply": True,
                "avoid_repeating_probe": True,
                "repeat_guard_note": "避免重复同问法",
                "guidance_text": "顺着关系和陪伴感自然过渡。",
                "push_mode": False,
                "reason": "确认是否有稳定可依赖的人",
            },
        }
    )

    coordinate_assessment_turn(
        model=capture_model,
        user_input="身边人不多，不过现在这样也够用了，主要还是和爱人聊得多一些。",
        messages=[
            HumanMessage(
                content="身边人不多，不过现在这样也够用了，主要还是和爱人聊得多一些。"
            )
        ],
        profile=profile,
        dynamic_profile={"summary": "关系不多但整体够用。"},
        memory_snapshot={"summary": "主要依赖配偶支持。"},
        session=session,
    )

    assert capture_model.last_messages is not None
    combined_prompt = "\n".join(message.content for message in capture_model.last_messages)
    assert "yes/no 要优先于 more_or_less" in combined_prompt
    assert "如果题面是否定/缺失类" in combined_prompt
    assert "如果题面是支持存在类" in combined_prompt
    assert "不要把明确的 yes/no 回避成 more_or_less" in combined_prompt
    assert "current_question=" in combined_prompt


def test_coordinate_assessment_turn_compacts_long_fields_and_recovers_null_nested_question():
    """验证评测协调结果会压缩长字段，并恢复空的嵌套下一题对象。"""

    profile = UserProfileRepository().get_profile("U003")
    session = ChatSessionState.build_default(
        thread_id="thread-compact",
        user_id="U003",
        created_at=utc_now_iso(),
    ).model_copy(update={"turn_count": 8, "last_selected_question_id": 7})
    long_text = "this is a very long text " * 12
    result = coordinate_assessment_turn(
        model=_FakeJsonModel(
            {
                "current_question_id": 7,
                "current_question_semantic_focus": long_text,
                "turn_phase": "natural_probe",
                "should_probe_this_turn": True,
                "should_run_coach_revision": False,
                "stagnation_window": 1,
                "coach_trigger_reason": "",
                "current_turn_evaluation": {
                    "question_id": 7,
                    "question_targeted": True,
                    "value": None,
                    "evidence": long_text,
                    "progressed": False,
                    "completion_ratio": 0.2,
                    "stagnation_turns": 1,
                    "close_current_question": False,
                    "close_as_zero": False,
                    "next_assessment_question": None,
                },
                "next_question_id": 10,
                "next_question_signal": long_text,
                "next_assessment_question": {
                    "question_id": 10,
                    "question_text": long_text,
                    "target_signal": long_text,
                    "bridge_from_current_topic": long_text,
                    "probe_style": long_text,
                    "must_appear_in_reply": True,
                    "avoid_repeating_probe": True,
                    "repeat_guard_note": long_text,
                    "guidance_text": long_text,
                    "push_mode": False,
                    "reason": long_text,
                },
                "reply_contract": {
                    "response_goal": long_text,
                    "probe_target_signal": long_text,
                    "probe_bridge": long_text,
                    "assessment_goal": long_text,
                    "style_focus": long_text,
                },
                "retrieval_advice": {
                    "intent": "passive_search",
                    "should_retrieve": True,
                    "rewritten_query": "杭州散心",
                    "source_preference": "homefeed",
                    "reason": long_text,
                },
                "repeat_guard": {
                    "avoid_repeating_probe": True,
                    "note": long_text,
                },
                "dynamic_profile_patch": {
                    "should_update": True,
                    "summary": long_text,
                    "preferences": [],
                    "recent_topics": [],
                    "current_state_patch": {},
                    "support_needs": [],
                    "memory_summary": long_text,
                    "memory_facts": [],
                    "reason": long_text,
                },
            }
        ),
        user_input="最近有点想出去走走，但又说不上来到底想聊什么。",
        messages=[HumanMessage(content="最近有点想出去走走，但又说不上来到底想聊什么。")],
        profile=profile,
        dynamic_profile={"summary": long_text},
        memory_snapshot={"summary": long_text, "facts": [long_text]},
        session=session,
        retrieval_cooldown_remaining=0,
    )

    assert result.current_turn_evaluation.next_assessment_question is not None
    assert len(result.current_turn_evaluation.evidence) <= 48
    assert len(result.next_assessment_question.target_signal) <= 20
    assert len(result.next_assessment_question.repeat_guard_note) <= 18
    assert len(result.retrieval_advice.reason) <= 18
    assert len(result.repeat_guard.note) <= 18
    assert len(result.dynamic_profile_patch.summary) <= 72


def test_coordinate_assessment_turn_coerces_boolish_and_string_drift_fields():
    """验证评测协调结果能容错布尔位漂移，避免整轮协调直接失败。"""

    profile = UserProfileRepository().get_profile("U001")
    session = ChatSessionState.build_default(
        thread_id="thread-boolish",
        user_id="U001",
        created_at=utc_now_iso(),
    ).model_copy(update={"turn_count": 6, "stagnation_turns": 2})

    result = coordinate_assessment_turn(
        model=_FakeJsonModel(
            {
                "current_question_id": 7,
                "current_question_semantic_focus": "真遇到事的时候，有没有人能接得住",
                "turn_phase": "coached_probe",
                "should_probe_this_turn": "true",
                "should_run_coach_revision": "true",
                "stagnation_window": "2",
                "coach_trigger_reason": "连续两轮没推进",
                "current_turn_evaluation": {
                    "question_id": 7,
                    "question_targeted": "真遇到事的时候，有没有人能接得住",
                    "value": "1",
                    "evidence": "真有事也不想找人",
                    "progressed": "true",
                    "close_current_question": "false",
                    "close_as_zero": "false",
                    "next_assessment_question": {
                        "question_id": 11,
                        "target_signal": "真遇到事的时候，有没有人能接得住",
                        "push_mode": "soft",
                    },
                },
                "next_question_id": "11",
                "next_question_signal": "真遇到事的时候，有没有人能接得住",
                "next_assessment_question": {
                    "question_id": "11",
                    "question_text": "真需要帮忙时，我身边缺少可以伸手帮我的人。",
                    "target_signal": "真遇到事的时候，有没有人能接得住",
                    "bridge_from_current_topic": "顺着求助犹豫往下问",
                    "probe_style": "轻探",
                    "must_appear_in_reply": "true",
                    "avoid_repeating_probe": "提醒别重复同一句",
                    "repeat_guard_note": "",
                    "guidance_text": "顺着求助这件事继续聊。",
                    "push_mode": "soft",
                    "reason": "确认关键时刻是否真有人能帮",
                },
                "reply_contract": {
                    "response_goal": "接住用户再轻探",
                    "must_include_probe": "true",
                    "probe_target_signal": None,
                    "probe_bridge": None,
                    "probe_strength": 0,
                    "question_budget": "1",
                    "min_substance_level": "",
                    "avoid_repeating_probe": "true",
                    "style_focus": "自然",
                },
                "retrieval_advice": {
                    "intent": "passive_search",
                    "should_retrieve": "false",
                    "rewritten_query": None,
                    "source_preference": "homefeed",
                    "reason": None,
                },
                "repeat_guard": {
                    "avoid_repeating_probe": "别重复上一轮问法",
                    "note": "",
                },
                "dynamic_profile_patch": {
                    "should_update": "true",
                    "summary": "最近更容易把事憋在心里",
                    "preferences": [],
                    "recent_topics": ["求助犹豫"],
                    "current_state_patch": {},
                    "support_needs": [],
                    "memory_summary": "",
                    "memory_facts": [],
                    "reason": None,
                },
                "failure_reason": None,
            }
        ),
        user_input="真有事的时候，我经常宁可自己扛，也不想去开口麻烦别人。",
        messages=[HumanMessage(content="真有事的时候，我经常宁可自己扛，也不想去开口麻烦别人。")],
        profile=profile,
        dynamic_profile={},
        memory_snapshot={},
        session=session,
        retrieval_cooldown_remaining=0,
    )

    assert result.current_turn_evaluation.question_targeted is True
    assert result.current_turn_evaluation.value == 1
    assert result.next_assessment_question.push_mode is False
    assert result.next_assessment_question.avoid_repeating_probe is True
    assert result.reply_contract.must_include_probe is True
    assert result.reply_contract.probe_strength == "medium"
    assert result.repeat_guard.avoid_repeating_probe is True
    assert result.failure_reason == ""


def test_coordinate_assessment_turn_marks_current_question_targeted_after_opening():
    """验证非首轮时当前题即使模型漏写 targeted，也会按当前题累计尝试。"""

    profile = UserProfileRepository().get_profile("U002")
    session = ChatSessionState.build_default(
        thread_id="thread-targeted",
        user_id="U002",
        created_at=utc_now_iso(),
    ).model_copy(
        update={
            "turn_count": 4,
            "last_selected_question_id": 6,
        }
    )

    result = coordinate_assessment_turn(
        model=_FakeJsonModel(
            {
                "current_question_id": 6,
                "current_question_semantic_focus": "平时能约出来的人多不多",
                "turn_phase": "natural_probe",
                "should_probe_this_turn": True,
                "should_run_coach_revision": False,
                "stagnation_window": 1,
                "coach_trigger_reason": "",
                "current_turn_evaluation": {
                    "question_id": 6,
                    "question_targeted": False,
                    "value": None,
                    "evidence": "证据还不够",
                    "progressed": False,
                    "close_current_question": False,
                    "close_as_zero": False,
                    "next_assessment_question": {"question_id": 9},
                },
                "next_question_id": 9,
                "next_question_signal": "觉得亲近的人够不够",
                "next_assessment_question": {
                    "question_id": 9,
                    "question_text": "有足够多的人让我觉得彼此亲近。",
                    "target_signal": "身边亲近的人够不够",
                    "bridge_from_current_topic": "顺着最近聊天对象往下问",
                    "probe_style": "轻探",
                    "must_appear_in_reply": False,
                    "avoid_repeating_probe": True,
                    "repeat_guard_note": "别重复问法",
                    "guidance_text": "顺着聊谁最聊得来。",
                    "push_mode": False,
                    "reason": "补充确认亲近感",
                },
                "reply_contract": {
                    "response_goal": "接住用户再轻探",
                    "must_include_probe": False,
                },
                "retrieval_advice": {
                    "intent": "direct",
                    "should_retrieve": False,
                    "source_preference": "none",
                },
                "repeat_guard": {"avoid_repeating_probe": False, "note": ""},
                "dynamic_profile_patch": {"should_update": False},
                "failure_reason": "",
            }
        ),
        user_input="平时能聊的人不算多，但也不是完全没有。",
        messages=[HumanMessage(content="平时能聊的人不算多，但也不是完全没有。")],
        profile=profile,
        dynamic_profile={},
        memory_snapshot={},
        session=session,
        retrieval_cooldown_remaining=0,
    )

    assert result.current_turn_evaluation.question_targeted is True


def test_apply_assessment_post_update_keeps_current_question_until_attempt_limit():
    """验证未落值且当前题未关闭时，会继续保留当前题而不是提前切走。"""

    created_at = utc_now_iso()
    session = ChatSessionState.build_default(
        thread_id="thread-sticky",
        user_id="U005",
        created_at=created_at,
    ).model_copy(
        update={
            "turn_count": 5,
            "last_selected_question_id": 4,
            "next_assessment_question": NextAssessmentQuestion(
                question_id=9,
                question_text="有足够多的人让我觉得彼此亲近。",
                target_signal="身边亲近的人够不够",
            ),
        }
    )

    updated_session, normalized = apply_assessment_post_update(
        session=session,
        post_update=AssessmentPostUpdateResult(
            question_id=4,
            question_targeted=True,
            value=None,
            evidence="还在试这题",
            progressed=False,
            close_current_question=False,
            close_as_zero=False,
            next_assessment_question=NextAssessmentQuestion(
                question_id=9,
                question_text="有足够多的人让我觉得彼此亲近。",
                target_signal="身边亲近的人够不够",
            ),
        ),
    )

    assert normalized.completion_ratio == 0.0
    assert updated_session.last_selected_question_id == 4
    assert updated_session.next_assessment_question is not None
    assert updated_session.next_assessment_question.question_id == 4
    assert updated_session.get_question_state(4).attempt_count == 1
    assert updated_session.extra["covered_question_ids"] == [4]
    assert 9 in updated_session.extra["uncovered_question_ids"]


def test_apply_assessment_post_update_closes_question_as_more_or_less_at_attempt_limit():
    """验证同题达到尝试上限后会按 more_or_less 关闭，并切到下一题。"""

    created_at = utc_now_iso()
    session = ChatSessionState.build_default(
        thread_id="thread-close-zero",
        user_id="U006",
        created_at=created_at,
    ).model_copy(
        update={
            "turn_count": 6,
            "last_selected_question_id": 2,
        }
    )
    current_item = session.get_question_state(2)
    session = session.model_copy(
        update={
                "assessment_items": [
                    item.model_copy(update={"attempt_count": 2})
                    if item.question_id == 2
                    else item
                    for item in session.assessment_items
            ],
            "next_assessment_question": NextAssessmentQuestion(
                question_id=2,
                question_text="我缺少一个真正亲近、知心的朋友。",
                target_signal="有没有真能交心的人",
            ),
        }
    )
    assert current_item is not None

    updated_session, normalized = apply_assessment_post_update(
        session=session,
        post_update=AssessmentPostUpdateResult(
            question_id=2,
            question_targeted=True,
            value=None,
            evidence="",
            progressed=False,
            close_current_question=False,
            close_as_zero=False,
            next_assessment_question=NextAssessmentQuestion(
                question_id=8,
                question_text="有很多人是我可以完全信任的。",
                target_signal="有没有真能放心开口的人",
            ),
        ),
    )

    assert normalized.answer_choice == "more_or_less"
    assert normalized.value == 1
    assert normalized.close_current_question is True
    assert normalized.close_as_zero is False
    assert normalized.completion_ratio > 0.0
    assert updated_session.get_question_state(2).answer_choice == "more_or_less"
    assert updated_session.get_question_state(2).resolution_source == "attempt_limit_more_or_less"
    assert updated_session.last_selected_question_id == 8


def test_apply_assessment_post_update_can_switch_question_without_closing_early():
    """验证未达尝试上限时允许先切题，但原题保持 unanswered。"""

    created_at = utc_now_iso()
    session = ChatSessionState.build_default(
        thread_id="thread-switch-unresolved",
        user_id="U003",
        created_at=created_at,
    ).model_copy(
        update={
            "turn_count": 4,
            "last_selected_question_id": 2,
            "assessment_items": [
                item.model_copy(update={"attempt_count": 1})
                if item.question_id == 2
                else item
                for item in ChatSessionState.build_default(
                    thread_id="thread-switch-unresolved",
                    user_id="U003",
                    created_at=created_at,
                ).assessment_items
            ],
            "next_assessment_question": NextAssessmentQuestion(
                question_id=2,
                question_text="我缺少一个真正亲近、知心的朋友。",
                target_signal="有没有真能交心的人",
            ),
        }
    )

    updated_session, normalized = apply_assessment_post_update(
        session=session,
        post_update=AssessmentPostUpdateResult(
            question_id=2,
            question_targeted=True,
            value=None,
            evidence="先换个角度",
            progressed=False,
            close_current_question=True,
            close_as_zero=False,
            next_assessment_question=NextAssessmentQuestion(
                question_id=8,
                question_text="有很多人是我可以完全信任的。",
                target_signal="有没有真能放心开口的人",
            ),
        ),
    )

    assert normalized.answer_choice == "unanswered"
    assert normalized.resolution_source == "switch_unresolved"
    assert updated_session.get_question_state(2).answer_choice == "unanswered"
    assert updated_session.get_question_state(2).status == "open"
    assert updated_session.last_selected_question_id == 8


def test_complete_assessment_if_needed_fills_remaining_questions_with_more_or_less(tmp_path: Path):
    """验证 20 轮收尾时未回答题会统一转成 more_or_less。"""

    session = ChatSessionState.build_default(
        thread_id="thread-endgame",
        user_id="U001",
        created_at=utc_now_iso(),
    ).model_copy(
        update={
            "turn_count": 20,
            "assessment_items": [
                item.model_copy(update={"answer_choice": "yes", "value": 1, "status": "closed"})
                if item.question_id == 1
                else item
                for item in ChatSessionState.build_default(
                    thread_id="thread-endgame",
                    user_id="U001",
                    created_at=utc_now_iso(),
                ).assessment_items
            ],
        }
    )
    profile = UserProfileRepository().get_profile("U001")

    updated_session, completion_result = complete_assessment_if_needed(
        session=session,
        profile=profile,
        loneliness_repository=LonelinessRepository(tmp_path / "runtime"),
        report_repository=ReportRepository(tmp_path / "runtime"),
        max_turns=20,
    )

    assert completion_result is not None
    assert completion_result["forced_completion"] is True
    assert completion_result["organic_answered_count"] == 1
    assert completion_result["finalized_answered_count"] == 11
    assert len(completion_result["forced_endgame_more_or_less_question_ids"]) == 10
    assert all(
        item.answer_choice != "unanswered"
        for item in updated_session.assessment_items
    )
