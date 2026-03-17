"""孤独评估报告生成工作流。"""

from __future__ import annotations

from ..domain import LonelinessAssessmentResult, LonelinessReport, UserProfileDocument
from ..prompts import build_report_prompt
from ..repositories import ReportRepository
from ..repositories.base import utc_now_iso


def _build_dimension_interpretation(result: LonelinessAssessmentResult) -> list[dict[str, str]]:
    """生成报告中的维度解释段落。"""

    emotional_text = (
        "情感孤独相对突出，说明你可能更在意亲密关系、稳定陪伴和被理解感。"
        if result.emotional_loneliness_score >= 4
        else "情感孤独维度暂未明显拉高，说明你在亲密陪伴感方面并非完全失衡。"
    )
    social_text = (
        "社会孤独相对突出，说明你可能在社交网络、可依靠的人际支持和群体归属上感到不足。"
        if result.social_loneliness_score >= 3
        else "社会孤独维度暂未明显拉高，说明你仍保有一定可触达的社会支持。"
    )
    return [
        {"title": "结果概览", "content": result.interpretation},
        {"title": "情感孤独维度", "content": emotional_text},
        {"title": "社会孤独维度", "content": social_text},
    ]


def _build_support_suggestions(result: LonelinessAssessmentResult) -> list[str]:
    """根据量表结果生成轻量支持建议。"""

    suggestions = [
        "优先保留一位你愿意主动联系的人，把求助门槛降到更低。",
        "把最近一周最想被理解的一件事写下来，帮助自己澄清真正缺的是什么。",
    ]
    if result.emotional_loneliness_score >= 4:
        suggestions.append("尝试安排一段稳定、低压力的一对一陪伴，例如散步、通话或共同吃饭。")
    if result.social_loneliness_score >= 3:
        suggestions.append("优先选择轻社交场景扩展连接，例如兴趣群、跑步搭子或线下小型活动。")
    return suggestions


def generate_loneliness_report(
    profile: UserProfileDocument,
    result: LonelinessAssessmentResult,
    report_repository: ReportRepository,
) -> LonelinessReport:
    """根据评估结果生成并保存基础 Markdown 报告。"""

    sections = _build_dimension_interpretation(result)
    support_suggestions = _build_support_suggestions(result)
    next_topics = [
        "最近哪一种时刻最容易让你感到孤单？",
        "你最希望先改善的是亲密陪伴，还是日常社交支持？",
        "有没有一个你愿意重新建立联系的人？",
    ]
    prompt = build_report_prompt(profile, result)
    markdown = "\n".join(
        [
            f"# 孤独评估报告 - {profile.static_profile.name}",
            "",
            "## 结果概览",
            f"- 总分：{result.total_score}/11",
            f"- 情感孤独：{result.emotional_loneliness_score}/6",
            f"- 社会孤独：{result.social_loneliness_score}/5",
            f"- 等级：{result.level}",
            "",
            "## 详细解释",
            *[f"### {section['title']}\n{section['content']}\n" for section in sections],
            "## 支持性建议",
            *[f"- {item}" for item in support_suggestions],
            "",
            "## 下一步建议话题",
            *[f"- {item}" for item in next_topics],
            "",
            "## 生成依据",
            prompt,
        ]
    ).strip()
    report = LonelinessReport(
        assessment_id=result.assessment_id,
        user_id=result.user_id,
        thread_id=result.thread_id,
        title=f"{profile.static_profile.name} 的孤独评估报告",
        markdown=markdown,
        summary=f"总分 {result.total_score}/11，等级 {result.level}。",
        sections=sections
        + [
            {
                "title": "支持性建议",
                "content": "；".join(support_suggestions),
            },
            {
                "title": "下一步建议话题",
                "content": "；".join(next_topics),
            },
        ],
        created_at=utc_now_iso(),
    )
    return report_repository.save_report(report)
