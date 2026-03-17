"""系统提示词测试。"""

from psybot.config import get_settings
from psybot.domain import (
    CommunicationStyle,
    DynamicUserProfile,
    MemorySnapshot,
    StaticUserProfile,
    UserProfileDocument,
)
from psybot.prompts import build_system_prompt
from psybot.prompts.system_prompt import _build_address_guidance
from psybot.repositories import UserProfileRepository
from psybot.workflows.turn_analysis_workflow import (
    _build_assessment_coordinator_system_prompt_v4,
)


def test_build_system_prompt_contains_profile_context():
    """验证系统提示词包含静态档案、动态档案和记忆摘要。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U001")

    prompt = build_system_prompt(
        profile,
        dynamic_profile=DynamicUserProfile(
            user_id="U001",
            summary="最近更关注社交连接。",
            recent_topics=["社交", "工作压力"],
            support_needs=["关系支持"],
            current_state={"mood": "low"},
            updated_at="2026-03-13T00:00:00+00:00",
        ),
        memory=MemorySnapshot(
            user_id="U001",
            summary="用户近期在适应新的工作节奏。",
            facts=["喜欢跑步"],
            updated_at="2026-03-13T00:00:00+00:00",
        ),
    )

    assert "你是 Psy-bot" in prompt
    assert "静态用户档案：" in prompt
    assert "动态用户档案：" in prompt
    assert "长期记忆摘要：" in prompt
    assert "最近一次结果：暂无。" in prompt


def test_build_address_guidance_prefers_formal_address_for_rational_male_profile():
    """验证理性偏正式男性人设会得到更克制的称呼建议。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U001")

    guidance = _build_address_guidance(profile)

    assert "林先生" in guidance


def test_build_address_guidance_prefers_friendlier_calling_for_gentle_female_profile():
    """验证温和口语化女性人设会得到更自然的称呼建议。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U002")

    guidance = _build_address_guidance(profile)

    assert "若彤" in guidance


def test_build_address_guidance_keeps_neutral_profile_from_over_addressing():
    """验证中性档案默认不强调高频称呼。"""

    profile = UserProfileDocument(
        static_profile=StaticUserProfile(
            role_id="UX01",
            name="阿禾",
            gender="",
            communication_style=CommunicationStyle(
                tone="平和自然",
                formality="中等",
                preferred_response_style="自然沟通",
            ),
            identity="测试用户",
        )
    )

    guidance = _build_address_guidance(profile)

    assert "不必频繁称呼" in guidance


def test_build_system_prompt_adds_greeting_guardrails_for_first_turn():
    """验证首轮打招呼场景会写入更轻的开场约束。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U001")

    prompt = build_system_prompt(
        profile,
        turn_context={
            "latest_user_input": "你好",
            "session": {
                "turn_count": 1,
                "completion_ratio": 0.0,
            },
            "assessment_coordination": {
                "turn_phase": "opening",
                "should_probe_this_turn": False,
                "should_run_coach_revision": False,
            },
            "retrieval": {},
            "assessment_guidance": {},
            "retrieval_notes": [],
        },
    )

    assert "严禁在对用户的回复里出现这些词" in prompt
    assert "控制在 2 到 3 句" in prompt
    assert "本轮禁止做评测探测" in prompt
    assert "首轮不要主动抛职业、城市或详细背景" in prompt


def test_build_system_prompt_opening_phase_does_not_force_probe():
    """验证 opening 阶段即使后台已有下一题也不会强行要求探测。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U001")

    prompt = build_system_prompt(
        profile,
        turn_context={
            "latest_user_input": "你好呀",
            "session": {
                "turn_count": 1,
                "completion_ratio": 0.0,
            },
            "assessment_coordination": {
                "turn_phase": "opening",
                "should_probe_this_turn": False,
                "should_run_coach_revision": False,
                "next_assessment_question": {
                    "question_id": 2,
                    "question_text": "我缺少一个真正亲近、知心的朋友。",
                    "target_signal": "是否缺少知心朋友",
                    "bridge_from_current_topic": "从旅行话题转到通常会和谁一起",
                    "probe_style": "自然追问",
                    "must_appear_in_reply": True,
                },
                "reply_contract": {
                    "must_include_probe": True,
                    "probe_target_signal": "是否缺少知心朋友",
                    "probe_bridge": "从旅行话题转到通常会和谁一起",
                },
            },
            "reply_contract": {
                "must_include_probe": True,
                "probe_target_signal": "是否缺少知心朋友",
            },
            "next_assessment_question": {
                "question_id": 2,
                "question_text": "我缺少一个真正亲近、知心的朋友。",
                "target_signal": "是否缺少知心朋友",
            },
            "retrieval_notes": [
                {"title": "春天去杭州散心的一天", "nickname": "阿青"},
            ],
        },
    )

    assert "本轮禁止做评测探测" in prompt
    assert "即使后台已经规划了下一题，这轮也不要主动去问" in prompt
    assert "这轮回复里必须出现一个有效探测问题" not in prompt


def test_build_system_prompt_discourages_formal_tests_and_allows_third_party_probe():
    """验证主系统提示词会禁止主动发起测试并允许第三方视角探测。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U005")

    prompt = build_system_prompt(
        profile,
        turn_context={
            "latest_user_input": "最近有点烦，但也说不上来。",
            "session": {
                "turn_count": 4,
                "completion_ratio": 0.2,
            },
            "assessment_coordination": {
                "turn_phase": "natural_probe",
                "should_probe_this_turn": True,
                "should_run_coach_revision": False,
            },
            "next_assessment_question": {
                "question_id": 9,
                "question_text": "我有足够多的人让我觉得彼此亲近。",
                "target_signal": "让人觉得亲近、相处不累的人够不够",
                "bridge_from_current_topic": "顺着最近有点烦这个状态聊下去",
                "probe_style": "第三方小场景",
                "must_appear_in_reply": False,
            },
            "retrieval_notes": [
                {"title": "周末一个人去郊外散心", "nickname": "阿青"},
            ],
        },
    )

    assert "不要主动发起小测评、测试、问卷或量表邀请" in prompt
    assert "不要主动说明自己是 AI、AI 程序、系统或客服" in prompt
    assert "第三方小场景" in prompt
    assert "如果换成你会怎么想/怎么做" in prompt


def test_coordinator_prompt_discourages_formal_tests_and_prefers_third_party_probe():
    """验证协调器提示词会压制正式测试语言并允许第三方视角。"""

    prompt = _build_assessment_coordinator_system_prompt_v4(get_settings())

    assert "不要建议用户做测试、小测评、量表或问卷" in prompt
    assert "第三方小场景" in prompt
