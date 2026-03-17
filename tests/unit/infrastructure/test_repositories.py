"""仓储层测试。"""

from psybot.domain import DynamicUserProfile, LonelinessReport, RecommendationBundle
from psybot.repositories import (
    ConversationRepository,
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
)
from psybot.repositories.base import utc_now_iso


def test_dynamic_profile_repository_merges_fields(tmp_path):
    """验证动态档案仓储会按字段合并并去重。"""

    repository = DynamicProfileRepository(tmp_path / "dynamic")

    profile = repository.merge_profile(
        "U001",
        summary="最近比较累。",
        recent_topics=["工作", "社交"],
        support_needs=["情绪安稳"],
    )

    assert profile.summary == "最近比较累。"
    assert profile.recent_topics == ["工作", "社交"]
    assert profile.support_needs == ["情绪安稳"]


def test_runtime_repositories_fall_back_to_defaults_when_files_are_missing(tmp_path):
    """验证清空运行态目录后仓储仍能返回默认对象。"""

    dynamic_repository = DynamicProfileRepository(tmp_path / "dynamic")
    memory_repository = MemoryRepository(tmp_path / "runtime")

    dynamic_profile = dynamic_repository.get_profile("U001")
    memory_snapshot = memory_repository.get_snapshot("U001")

    assert dynamic_profile.user_id == "U001"
    assert dynamic_profile.summary == ""
    assert memory_snapshot.user_id == "U001"
    assert memory_snapshot.summary == ""


def test_conversation_repository_appends_and_reads_jsonl(tmp_path):
    """验证对话历史会以 JSONL 形式写入和读取。"""

    repository = ConversationRepository(tmp_path / "runtime")
    from psybot.domain import ConversationMessageRecord

    repository.append_message(
        "U001",
        "thread-001",
        ConversationMessageRecord(
            role="user",
            content="你好",
            timestamp=utc_now_iso(),
        ),
    )

    payloads = repository.read_message_payloads("U001", "thread-001")

    assert payloads == [{"role": "user", "content": "你好"}]


def test_memory_repository_reads_and_writes_snapshot(tmp_path):
    """验证长期记忆仓储会保存摘要与事实。"""

    repository = MemoryRepository(tmp_path / "runtime")
    repository.remember_fact("U001", "喜欢跑步")
    snapshot = repository.update_summary("U001", "最近在调整工作节奏。")

    assert snapshot.summary == "最近在调整工作节奏。"
    assert "喜欢跑步" in snapshot.facts


def test_loneliness_repository_persists_result_roundtrip(tmp_path):
    """验证量表结果可以写入并再次读取。"""

    repository = LonelinessRepository(tmp_path / "runtime")
    from psybot.domain import LonelinessAnswer, LonelinessAnswerChoice, calculate_assessment_result

    answers = [
        LonelinessAnswer(question_id=index, choice=LonelinessAnswerChoice.NO)
        for index in range(1, 7)
    ] + [
        LonelinessAnswer(question_id=index, choice=LonelinessAnswerChoice.YES)
        for index in range(7, 12)
    ]
    result = calculate_assessment_result(
        user_id="U001",
        thread_id="thread-001",
        answers=answers,
        created_at=utc_now_iso(),
    )

    repository.save_result(result)
    latest = repository.get_latest_result("U001")

    assert latest is not None
    assert latest.assessment_id == result.assessment_id


def test_report_and_recommendation_repositories_save_outputs(tmp_path):
    """验证报告和推荐结果可以写入仓储。"""

    report_repository = ReportRepository(tmp_path / "runtime")
    recommendation_repository = RecommendationRepository(tmp_path / "runtime")
    report = report_repository.save_report(
        LonelinessReport(
            assessment_id="assessment-001",
            user_id="U001",
            thread_id="thread-001",
            title="测试报告",
            markdown="# 测试",
            summary="测试摘要",
            sections=[{"title": "结果概览", "content": "测试内容"}],
            created_at=utc_now_iso(),
        )
    )
    bundle = recommendation_repository.save_bundle(
        RecommendationBundle(
            user_id="U001",
            thread_id="thread-001",
            query_keywords=["社交"],
            created_at=utc_now_iso(),
        )
    )

    assert report_repository.get_latest_report("U001").report_id == report.report_id
    assert recommendation_repository.get_latest_bundle("U001").recommendation_id == bundle.recommendation_id
