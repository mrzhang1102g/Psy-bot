"""孤独量表领域逻辑测试。"""

from psybot.domain import (
    LonelinessAnswer,
    LonelinessAnswerChoice,
    calculate_assessment_result,
    classify_total_score,
    get_next_unanswered_question,
    list_question_anchors,
)


def test_calculate_assessment_result_matches_document_example():
    """验证量表示例答案的计分结果与文档一致。"""

    answers = [
        LonelinessAnswer(question_id=1, choice=LonelinessAnswerChoice.YES),
        LonelinessAnswer(question_id=2, choice=LonelinessAnswerChoice.NO),
        LonelinessAnswer(question_id=3, choice=LonelinessAnswerChoice.MORE_OR_LESS),
        LonelinessAnswer(question_id=4, choice=LonelinessAnswerChoice.NO),
        LonelinessAnswer(question_id=5, choice=LonelinessAnswerChoice.NO),
        LonelinessAnswer(question_id=6, choice=LonelinessAnswerChoice.YES),
        LonelinessAnswer(question_id=7, choice=LonelinessAnswerChoice.YES),
        LonelinessAnswer(question_id=8, choice=LonelinessAnswerChoice.NO),
        LonelinessAnswer(question_id=9, choice=LonelinessAnswerChoice.MORE_OR_LESS),
        LonelinessAnswer(question_id=10, choice=LonelinessAnswerChoice.YES),
        LonelinessAnswer(question_id=11, choice=LonelinessAnswerChoice.NO),
    ]

    result = calculate_assessment_result(
        user_id="U001",
        thread_id="thread-001",
        answers=answers,
        created_at="2026-03-13T00:00:00+00:00",
    )

    assert result.total_score == 6
    assert result.emotional_loneliness_score == 3
    assert result.social_loneliness_score == 3
    assert result.level == "中度孤独"


def test_all_more_or_less_answers_score_to_eleven():
    """验证全部“说不清 / 或多或少”会得到 11 分。"""

    answers = [
        LonelinessAnswer(
            question_id=index,
            choice=LonelinessAnswerChoice.MORE_OR_LESS,
        )
        for index in range(1, 12)
    ]

    result = calculate_assessment_result(
        user_id="U001",
        thread_id="thread-001",
        answers=answers,
        created_at="2026-03-13T00:00:00+00:00",
    )

    assert result.total_score == 11
    assert result.level == "极重度孤独"


def test_classify_total_score_boundaries():
    """验证量表等级边界判定。"""

    assert classify_total_score(2)[0] == "不孤独"
    assert classify_total_score(3)[0] == "中度孤独"
    assert classify_total_score(9)[0] == "重度孤独"
    assert classify_total_score(11)[0] == "极重度孤独"


def test_get_next_unanswered_question_returns_first_missing_item():
    """验证下一题选择逻辑会返回首个未回答题目。"""

    answers = [
        LonelinessAnswer(question_id=1, choice=LonelinessAnswerChoice.YES),
        LonelinessAnswer(question_id=2, choice=LonelinessAnswerChoice.NO),
    ]

    next_question = get_next_unanswered_question(answers)

    assert next_question is not None
    assert next_question.question_id == 3


def test_question_anchors_use_colloquial_signal_wording():
    """量表语义锚点应使用更口语化的信号表达。"""

    anchors = {anchor.question_id: anchor for anchor in list_question_anchors()}

    assert anchors[2].canonical_focus == "有没有那种真的聊得深、能放心开口的人"
    assert anchors[7].canonical_focus == "真遇到事的时候，有没有人能帮一把"
    assert anchors[8].canonical_focus == "有没有至少一两个，你真敢把心里话交出去的人"
    assert anchors[11].canonical_focus == "真需要朋友支持时，联系出去会不会有人回你、接你一下"
    assert all("支持系统缺失" not in anchor.canonical_focus for anchor in anchors.values())
