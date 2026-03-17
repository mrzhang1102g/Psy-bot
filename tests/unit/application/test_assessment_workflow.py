"""孤独量表工作流测试。"""

from psybot.repositories import DynamicProfileRepository, LonelinessRepository
from psybot.tools.loneliness_tools import LonelinessToolProvider
from psybot.workflows.assessment_workflow import (
    parse_answer_choices,
    start_assessment,
    submit_assessment_answers,
)


def test_parse_answer_choices_extracts_multiple_answers():
    """验证工作流可以从自然语言中提取多个标准答案。"""

    choices = parse_answer_choices("是、否、说不清 / 或多或少")

    assert len(choices) == 3


def test_assessment_workflow_can_complete_full_questionnaire(tmp_path):
    """验证量表可以跨多次提交完成。"""

    dynamic_profile_repository = DynamicProfileRepository(tmp_path / "dynamic")
    loneliness_repository = LonelinessRepository(tmp_path / "runtime")

    start_payload = start_assessment(
        "U001",
        "thread-001",
        loneliness_repository,
        dynamic_profile_repository,
    )

    assert start_payload["status"] == "in_progress"
    assert start_payload["next_question"]["question_id"] == 1

    answers = [
        "是",
        "否",
        "说不清",
        "否",
        "否",
        "是",
        "是",
        "否",
        "说不清",
        "是",
        "否",
    ]
    payload = {}
    for answer in answers:
        payload = submit_assessment_answers(
            "U001",
            "thread-001",
            answer,
            loneliness_repository,
            dynamic_profile_repository,
        )

    assert payload["status"] == "completed"
    assert payload["assessment_result"]["total_score"] == 6
    assert loneliness_repository.get_latest_result("U001") is not None


def test_assessment_workflow_rejects_invalid_answer(tmp_path):
    """验证量表续答时无法识别的输入会被拦下。"""

    dynamic_profile_repository = DynamicProfileRepository(tmp_path / "dynamic")
    loneliness_repository = LonelinessRepository(tmp_path / "runtime")
    start_assessment(
        "U001",
        "thread-001",
        loneliness_repository,
        dynamic_profile_repository,
    )

    payload = submit_assessment_answers(
        "U001",
        "thread-001",
        "我也不知道怎么选",
        loneliness_repository,
        dynamic_profile_repository,
    )

    assert payload["status"] == "invalid_answer"


def test_loneliness_tool_provider_hides_full_manual_scoring_tool(tmp_path):
    """验证主聊天链路不会直接暴露整份量表手工打分工具。"""

    provider = LonelinessToolProvider(
        loneliness_repository=LonelinessRepository(tmp_path / "runtime"),
        dynamic_profile_repository=DynamicProfileRepository(tmp_path / "dynamic"),
    )

    tool_names = {tool.name for tool in provider.get_tools()}

    assert "score_loneliness_assessment" not in tool_names
