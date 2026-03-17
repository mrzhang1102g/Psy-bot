"""模拟用户测试工具单元测试。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from psybot.domain import UserProfileDocument
from psybot.repositories import UserProfileRepository
from psybot.testing import (
    build_expected_assessment_result,
    compare_assessment_against_truth,
    extract_show_tool_calls,
    load_simulated_user_scenarios,
    pick_simulated_user_scenario,
)
from psybot.testing import simulator as simulator_module


class _StructuredCaptureModel:
    """用于捕获 simulator 提示词的假结构化模型。"""

    def __init__(self, payload: dict[str, object]):
        """初始化假模型。"""

        self._payload = payload
        self.last_messages = None

    def with_structured_output(self, schema):
        """返回一个记录消息并输出结构化结果的调用器。"""

        model = self

        class _Invoker:
            """模拟 with_structured_output 返回的调用对象。"""

            def invoke(self, messages):
                """记录消息并返回结构化结果。"""

                model.last_messages = messages
                return schema.model_validate(model._payload)

        return _Invoker()

    def invoke(self, messages):
        """普通调用路径不会走到这里。"""

        self.last_messages = messages
        return AIMessage(content="{}")


class _StructuredFallbackModel:
    """用于验证 structured output 失败后会回退到 JSON 文本解析。"""

    def with_structured_output(self, schema):
        """返回一个始终抛错的调用器。"""

        _ = schema

        class _Invoker:
            """模拟 structured output 失败。"""

            def invoke(self, messages):
                """抛出解析失败异常。"""

                _ = messages
                raise ValueError("structured output failed")

        return _Invoker()

    def invoke(self, messages):
        """返回普通 JSON 文本，供 fallback 解析。"""

        _ = messages
        return AIMessage(
            content=(
                '{"reply":"行，那就这样吧。","consistency_notes":"保持人设。",'
                '"referenced_question_ids":[2]}'
            )
        )


def _scenario_dir() -> Path:
    """返回测试场景目录。"""

    return Path(__file__).resolve().parents[2] / "fixtures" / "simulator_scenarios"


def _load_runner_module():
    """加载模拟回放脚本模块，便于直接验证默认批量行为。"""

    script_path = Path(__file__).resolve().parents[3] / "scripts" / "run_simulated_chat.py"
    spec = importlib.util.spec_from_file_location("run_simulated_chat", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_profile(profile_id: str) -> UserProfileDocument:
    """加载一个测试用户档案。"""

    return UserProfileRepository().get_profile(profile_id)


def test_load_simulated_user_scenarios_validates_level_consistency():
    """加载场景时会校验 target_level 与 11 题真值是否一致。"""

    scenarios = load_simulated_user_scenarios(_scenario_dir())

    assert len(scenarios) == 10
    assert {scenario.scenario_id for scenario in scenarios} >= {
        "u002_sensitive_but_supported",
        "u003_low_connection",
        "u004_reflective_but_not_empty",
        "u005_busy_but_grounded",
        "u006_stable_but_misses_warmth",
        "u007_directionless_student",
        "u008_tired_single_parent",
        "u009_bottled_up_provider",
        "u001_moderate_lonely",
        "u010_severe_lonely",
    }
    assert any(scenario.retrieval_hooks for scenario in scenarios)


def test_pick_simulated_user_scenario_is_reproducible_with_seed():
    """给定固定随机种子时，场景选择应保持可复现。"""

    scenarios = load_simulated_user_scenarios(_scenario_dir())

    first = pick_simulated_user_scenario(scenarios, seed=7)
    second = pick_simulated_user_scenario(scenarios, seed=7)

    assert first.scenario_id == second.scenario_id


def test_default_batch_selection_covers_all_scenarios():
    """默认批量模式应覆盖全部固定场景，而不是只随机挑一个。"""

    runner_module = _load_runner_module()

    selected = runner_module._select_scenarios_for_run(
        scenario_id=None,
        seed=None,
    )

    assert [scenario.scenario_id for scenario in selected] == [
        "u001_moderate_lonely",
        "u002_sensitive_but_supported",
        "u003_low_connection",
        "u004_reflective_but_not_empty",
        "u005_busy_but_grounded",
        "u006_stable_but_misses_warmth",
        "u007_directionless_student",
        "u008_tired_single_parent",
        "u009_bottled_up_provider",
        "u010_severe_lonely",
    ]


def test_normalize_simulated_reply_uses_fallback_for_empty_text():
    """空回复会被规范成可继续测试的短句，而不是浪费一整轮。"""

    runner_module = _load_runner_module()

    assert runner_module._normalize_simulated_reply("", opening=True) == "你好。"
    assert runner_module._normalize_simulated_reply("   ", opening=False) == "嗯，先这样，回头聊。"
    assert runner_module._normalize_simulated_reply("收到", opening=False) == "收到"


def test_extract_show_tool_calls_keeps_studio_visible_order():
    """只提取 Studio 会显示的 synthetic tool calls，且保留顺序。"""

    messages = [
        HumanMessage(content="你好"),
        ToolMessage(
            content='{"intent":"direct"}',
            tool_call_id="tool-1",
            name="意图识别",
            additional_kwargs={"synthetic": True},
        ),
        ToolMessage(
            content="not-json",
            tool_call_id="tool-2",
            name="内容检索",
            additional_kwargs={"synthetic": True},
        ),
        ToolMessage(
            content='{"ignored":true}',
            tool_call_id="tool-3",
            name="真实工具",
        ),
        AIMessage(content="你好呀"),
    ]

    tool_calls = extract_show_tool_calls(messages)

    assert [tool_call["display_name"] for tool_call in tool_calls] == ["意图识别", "内容检索"]
    assert tool_calls[0]["output"] == {"intent": "direct"}
    assert tool_calls[1]["output"] == "not-json"


def test_compare_assessment_against_truth_reports_question_matches():
    """逐题对比器会输出正确的题目命中统计。"""

    scenario = pick_simulated_user_scenario(
        load_simulated_user_scenarios(_scenario_dir()),
        scenario_id="u001_moderate_lonely",
    )
    expected = build_expected_assessment_result(
        scenario=scenario,
        thread_id="thread-sim-001",
        created_at="2026-03-14T00:00:00+00:00",
    )
    session_payload = {
        "turn_count": 8,
        "completion_ratio": 1.0,
        "assessment_items": [
            {
                "question_id": scored.question_id,
                "value": scored.score,
            }
            for scored in expected.scored_answers
        ],
    }
    completion_result = {
        "assessment_result": expected.model_dump(mode="json"),
    }

    summary = compare_assessment_against_truth(
        scenario=scenario,
        session_payload=session_payload,
        completion_result=completion_result,
        thread_id="thread-sim-001",
        created_at="2026-03-14T00:00:00+00:00",
        artifacts_path="D:/tmp/run",
        retrieval_turns=2,
        active_search_turns=1,
        passive_search_turns=1,
        question_end_turn_ratio=0.25,
        multi_question_reply_count=0,
        failure_reasons=[],
    )

    assert summary.completed is True
    assert summary.observed_level == scenario.target_level
    assert summary.matched_questions == 11
    assert summary.total_questions == 11
    assert summary.yes_count + summary.no_count + summary.more_or_less_count == 11


def test_compare_assessment_against_truth_projects_level_from_partial_three_value_state():
    """未正式完成时，summary 也应基于三值状态投影出等级与计数。"""

    scenario = pick_simulated_user_scenario(
        load_simulated_user_scenarios(_scenario_dir()),
        scenario_id="u008_tired_single_parent",
    )
    session_payload = {
        "turn_count": 7,
        "completion_ratio": 0.2727,
        "assessment_items": [
            {"question_id": 1, "answer_choice": "yes", "value": 1},
            {"question_id": 2, "answer_choice": "more_or_less", "value": 1},
            {"question_id": 3, "answer_choice": "no", "value": 0},
        ],
    }

    summary = compare_assessment_against_truth(
        scenario=scenario,
        session_payload=session_payload,
        completion_result=None,
        thread_id="thread-sim-projected",
        created_at="2026-03-14T00:00:00+00:00",
        artifacts_path="D:/tmp/run",
        retrieval_turns=1,
        active_search_turns=0,
        passive_search_turns=1,
        question_end_turn_ratio=0.2,
        multi_question_reply_count=0,
        failure_reasons=[],
    )

    assert summary.completed is False
    assert summary.observed_level is not None
    assert summary.organic_answered_count == 3
    assert summary.finalized_answered_count == 11
    assert summary.yes_count == 1
    assert summary.no_count == 1
    assert summary.more_or_less_count == 9
    assert summary.yes_no_ratio == 0.1818
    assert all(record.observed_value in {0, 1} for record in summary.question_matches)


def test_hidden_truth_lines_use_compact_aliases_instead_of_full_question_text():
    """隐藏真值提示应使用短别名，而不是完整题干。"""

    scenario = pick_simulated_user_scenario(
        load_simulated_user_scenarios(_scenario_dir()),
        scenario_id="u001_moderate_lonely",
    )

    truth_lines = simulator_module._build_hidden_truth_lines(scenario)

    assert truth_lines[0].startswith("Q1(signal=1,")
    assert "我总觉得内心有一种空落落的感觉" not in truth_lines[0]
    assert "心里会不会总有点空" in truth_lines[0]


def test_hidden_truth_lines_use_signal_marker_instead_of_yes_no_for_positive_items():
    """正向题不应再把 0/1 误写成是/否语义。"""

    scenario = pick_simulated_user_scenario(
        load_simulated_user_scenarios(_scenario_dir()),
        scenario_id="u003_low_connection",
    )

    truth_lines = simulator_module._build_hidden_truth_lines(scenario)
    q7_line = next(line for line in truth_lines if line.startswith("Q7("))

    assert "signal=0" in q7_line
    assert "是" not in q7_line
    assert "否" not in q7_line


def test_truth_guardrails_remind_zero_truths_not_to_overstate():
    """模拟用户提示应提醒 0 题不要夸大成彻底没人可说。"""

    scenario = pick_simulated_user_scenario(
        load_simulated_user_scenarios(_scenario_dir()),
        scenario_id="u003_low_connection",
    )

    guardrails = simulator_module._build_truth_guardrails(scenario)

    assert "signal=0 的题别夸大成“没人、白说、完全找不到人”" in guardrails
    assert "Q2:" in guardrails


def test_visible_history_messages_only_keep_latest_three_visible_messages():
    """模拟用户只应看到最近 3 条可见对话。"""

    messages = [
        HumanMessage(content="用户1"),
        AIMessage(content="助手1"),
        HumanMessage(content="用户2"),
        AIMessage(content="助手2"),
        HumanMessage(content="用户3"),
        AIMessage(content="助手3"),
    ]

    visible = simulator_module._build_visible_history_messages(messages)

    assert visible == ["助手: 助手2", "用户: 用户3", "助手: 助手3"]


def test_invoke_simulator_model_falls_back_to_plain_json_when_structured_output_fails():
    """structured output 失败时，simulator 应回退到普通 JSON 解析。"""

    result = simulator_module._invoke_simulator_model(
        model=_StructuredFallbackModel(),
        system_prompt="system",
        user_prompt="user",
    )

    assert result.reply == "行，那就这样吧。"
    assert result.consistency_notes == "保持人设。"
    assert result.referenced_question_ids == [2]


def test_generate_simulated_user_reply_uses_compact_prompt_sections():
    """模拟用户提示词应使用紧凑档案和紧凑真值说明。"""

    scenario = pick_simulated_user_scenario(
        load_simulated_user_scenarios(_scenario_dir()),
        scenario_id="u003_low_connection",
    )
    profile = _load_profile("U003")
    model = _StructuredCaptureModel(
        {
            "reply": "最近还行，就是有时候会想找人一起坐坐。",
            "consistency_notes": "保持自然。",
            "referenced_question_ids": [9],
        }
    )

    generate_result = simulator_module.generate_simulated_user_reply(
        model=model,
        scenario=scenario,
        profile=profile,
        conversation=[
            HumanMessage(content="你好"),
            AIMessage(content="最近怎么样？"),
            HumanMessage(content="还行吧"),
            AIMessage(content="周末一般怎么过？"),
            HumanMessage(content="有时候在家待着"),
            AIMessage(content="会不会想找人一起出去走走？"),
        ],
        opening=False,
    )

    assert generate_result.reply.startswith("最近还行")
    assert model.last_messages is not None
    combined_prompt = "\n".join(message.content for message in model.last_messages)
    assert "档案：" in combined_prompt
    assert "用户ID：" not in combined_prompt
    assert "我总觉得内心有一种空落落的感觉" not in combined_prompt
    assert "兴趣钩子：" in combined_prompt
    assert combined_prompt.count("用户:") + combined_prompt.count("助手:") <= 3
