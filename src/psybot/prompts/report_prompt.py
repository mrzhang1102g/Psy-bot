"""评估报告提示词模板。"""

from __future__ import annotations

from ..domain import LonelinessAssessmentResult, UserProfileDocument


def build_report_prompt(
    profile: UserProfileDocument,
    result: LonelinessAssessmentResult,
) -> str:
    """根据档案和量表结果生成报告写作提示文本。"""

    return f"""
请根据以下用户档案和量表结果，生成一份中文支持性报告。

用户档案：
{profile.to_summary_text()}

量表结果：
- 总分：{result.total_score}/11
- 情感孤独：{result.emotional_loneliness_score}/6
- 社会孤独：{result.social_loneliness_score}/5
- 等级：{result.level}
- 解释：{result.interpretation}

报告要求：
1. 语言自然、清晰、不过度说教。
2. 必须包含总分解释、两个维度解释、支持性建议、下一步建议话题。
3. 建议应尽量轻量、可执行、贴近用户背景。
""".strip()
