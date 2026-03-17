"""孤独量表领域模型与计分逻辑。"""

from __future__ import annotations

from enum import Enum
from typing import Iterable
import uuid

from pydantic import BaseModel, Field


def _new_assessment_id() -> str:
    """生成新的评估记录 ID。"""

    return f"assessment-{uuid.uuid4().hex[:12]}"


def _normalize_text(value: str) -> str:
    """将自然语言答案归一化为便于匹配的文本。"""

    return value.strip().lower().replace(" ", "")


class LonelinessDimension(str, Enum):
    """定义孤独量表的维度。"""

    EMOTIONAL = "emotional"
    SOCIAL = "social"


class LonelinessDirection(str, Enum):
    """定义题目的表述方向。"""

    NEGATIVE = "negative"
    POSITIVE = "positive"


class LonelinessAnswerChoice(str, Enum):
    """定义量表题的标准答案选项。"""

    YES = "yes"
    MORE_OR_LESS = "more_or_less"
    NO = "no"

    @classmethod
    def from_text(cls, value: str) -> "LonelinessAnswerChoice":
        """将中文自然语言答案转换成标准选项。"""

        normalized = _normalize_text(value)
        if normalized in {"是", "yes", "y", "1"}:
            return cls.YES
        if normalized in {
            "说不清",
            "或多或少",
            "说不清/或多或少",
            "moreorless",
            "more_or_less",
            "2",
        }:
            return cls.MORE_OR_LESS
        if normalized in {"否", "no", "n", "3"}:
            return cls.NO
        raise ValueError(f"无法识别的量表答案：{value}")

    def to_display_text(self) -> str:
        """返回适合展示给用户的中文答案文本。"""

        mapping = {
            self.YES: "是",
            self.MORE_OR_LESS: "说不清 / 或多或少",
            self.NO: "否",
        }
        return mapping[self]


class LonelinessQuestion(BaseModel):
    """定义量表中的单个题目。"""

    question_id: int
    text: str
    dimension: LonelinessDimension
    direction: LonelinessDirection


class LonelinessQuestionAnchor(BaseModel):
    """定义量表题目在陪伴式评测中的语义锚点。"""

    question_id: int
    canonical_focus: str
    allowed_signals: list[str] = Field(default_factory=list)
    disallowed_drift: list[str] = Field(default_factory=list)
    bridge_hints: list[str] = Field(default_factory=list)


class LonelinessAnswer(BaseModel):
    """定义量表中的单个作答。"""

    question_id: int
    choice: LonelinessAnswerChoice


class LonelinessScoredAnswer(BaseModel):
    """保存单题计分结果。"""

    question_id: int
    choice: LonelinessAnswerChoice
    score: int
    dimension: LonelinessDimension
    direction: LonelinessDirection


class LonelinessAssessmentDraft(BaseModel):
    """保存进行中的量表作答草稿。"""

    draft_id: str = Field(default_factory=_new_assessment_id)
    user_id: str
    thread_id: str
    answers: list[LonelinessAnswer] = Field(default_factory=list)
    created_at: str
    updated_at: str

    def get_answer_map(self) -> dict[int, LonelinessAnswerChoice]:
        """返回按题号索引的答案映射。"""

        return {answer.question_id: answer.choice for answer in self.answers}


class LonelinessAssessmentResult(BaseModel):
    """保存完整量表评估结果。"""

    assessment_id: str = Field(default_factory=_new_assessment_id)
    user_id: str
    thread_id: str
    answers: list[LonelinessAnswer]
    scored_answers: list[LonelinessScoredAnswer]
    total_score: int
    emotional_loneliness_score: int
    social_loneliness_score: int
    level: str
    interpretation: str
    created_at: str


QUESTIONS: tuple[LonelinessQuestion, ...] = (
    LonelinessQuestion(
        question_id=1,
        text="我总觉得内心有一种空落落的感觉。",
        dimension=LonelinessDimension.EMOTIONAL,
        direction=LonelinessDirection.NEGATIVE,
    ),
    LonelinessQuestion(
        question_id=2,
        text="我缺少一个真正亲近、知心的朋友。",
        dimension=LonelinessDimension.EMOTIONAL,
        direction=LonelinessDirection.NEGATIVE,
    ),
    LonelinessQuestion(
        question_id=3,
        text="我怀念有人陪伴在身边的感觉。",
        dimension=LonelinessDimension.EMOTIONAL,
        direction=LonelinessDirection.NEGATIVE,
    ),
    LonelinessQuestion(
        question_id=4,
        text="我常常有被人排斥的感觉。",
        dimension=LonelinessDimension.EMOTIONAL,
        direction=LonelinessDirection.NEGATIVE,
    ),
    LonelinessQuestion(
        question_id=5,
        text="我会怀念和他人相处作伴的那种愉快感觉。",
        dimension=LonelinessDimension.EMOTIONAL,
        direction=LonelinessDirection.NEGATIVE,
    ),
    LonelinessQuestion(
        question_id=6,
        text="我觉得自己的朋友和熟人圈子太小了。",
        dimension=LonelinessDimension.EMOTIONAL,
        direction=LonelinessDirection.NEGATIVE,
    ),
    LonelinessQuestion(
        question_id=7,
        text="当我遇到问题时，有不少人可以依靠。",
        dimension=LonelinessDimension.SOCIAL,
        direction=LonelinessDirection.POSITIVE,
    ),
    LonelinessQuestion(
        question_id=8,
        text="有很多人是我可以完全信任的。",
        dimension=LonelinessDimension.SOCIAL,
        direction=LonelinessDirection.POSITIVE,
    ),
    LonelinessQuestion(
        question_id=9,
        text="有足够多的人让我觉得彼此亲近。",
        dimension=LonelinessDimension.SOCIAL,
        direction=LonelinessDirection.POSITIVE,
    ),
    LonelinessQuestion(
        question_id=10,
        text="总有人可以听我说日常生活里的烦恼。",
        dimension=LonelinessDimension.SOCIAL,
        direction=LonelinessDirection.POSITIVE,
    ),
    LonelinessQuestion(
        question_id=11,
        text="当我需要朋友时，我能够联系到他们并获得支持。",
        dimension=LonelinessDimension.SOCIAL,
        direction=LonelinessDirection.POSITIVE,
    ),
)


QUESTION_ANCHORS: tuple[LonelinessQuestionAnchor, ...] = (
    LonelinessQuestionAnchor(
        question_id=1,
        canonical_focus="心里会不会总有点空",
        allowed_signals=["心里发空", "空落落的", "回到家更空", "热闹完更失落", "少了点情感上的满足"],
        disallowed_drift=["单纯分享欲", "普通闲聊开放度", "工作热闹程度"],
        bridge_hints=["从下班后的状态", "从热闹散场后的感觉", "从一个人待着的时候聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=2,
        canonical_focus="有没有那种真的聊得深、能放心开口的人",
        allowed_signals=["能说心里话的人", "真正聊得深的人", "知心朋友", "有人懂自己", "关系够不够贴心"],
        disallowed_drift=["一般社交活跃度", "是否愿意聊天", "工作场景开放程度"],
        bridge_hints=["从平时最常联系的人聊", "从遇到事会找谁说聊", "从想一起做事的人聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=3,
        canonical_focus="一个人的时候会不会想有人陪",
        allowed_signals=["想有人陪", "怀念有人在身边", "一个人时会想被陪着", "会想找个人一起待着"],
        disallowed_drift=["普通旅游搭子", "泛化的热闹偏好"],
        bridge_hints=["从一个人出门聊", "从下班后的空档聊", "从节假日安排聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=4,
        canonical_focus="会不会常觉得自己说了也接不住，像被晾在一边",
        allowed_signals=["被忽略", "被落下", "说了也白说", "回了也接不住", "像被晾在一边"],
        disallowed_drift=["单次冲突", "简单抱怨工作忙"],
        bridge_hints=["从别人接不接话聊", "从聚会里的感觉聊", "从家人回应方式聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=5,
        canonical_focus="会不会想念和人亲近相处时那种舒服劲儿",
        allowed_signals=["想念亲近相处", "怀念被陪着时的舒服感", "关系里的轻松劲儿", "会想以前那种亲近状态"],
        disallowed_drift=["一般娱乐活动", "日常轻松聊天"],
        bridge_hints=["从以前舒服的相处体验聊", "从周末安排聊", "从你最放松的时候聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=6,
        canonical_focus="平时能联系、能约出来的人是不是偏少",
        allowed_signals=["圈子小", "能联系的人少", "能约出来的人不多", "熟人和朋友比较少"],
        disallowed_drift=["社交意愿低", "单纯喜欢安静"],
        bridge_hints=["从平时能约谁聊", "从节假日会联系谁聊", "从身边熟悉的人群聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=7,
        canonical_focus="真遇到事的时候，有没有人能帮一把",
        allowed_signals=["遇事有人帮", "真有事能找谁", "有人能搭把手", "遇到麻烦能不能求助"],
        disallowed_drift=["一般共情表达", "单纯礼貌回应"],
        bridge_hints=["从最近遇到麻烦时聊", "从工作压力聊", "从生活小事求助聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=8,
        canonical_focus="有没有至少一两个，你真敢把心里话交出去的人",
        allowed_signals=["真敢开口的人", "能放心托付的人", "不怕被嫌烦的人", "能交心的人"],
        disallowed_drift=["泛泛认识的人", "只是聊得来的人", "普通同事同学"],
        bridge_hints=["从怕不怕打扰别人聊", "从秘密和烦恼会告诉谁聊", "从托付事情时聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=9,
        canonical_focus="让你真觉得亲近、相处不累的人够不够",
        allowed_signals=["亲近的人够不够", "相处不累的人多不多", "敢主动靠近的人", "熟悉又舒服的人少不少"],
        disallowed_drift=["是否爱热闹", "是否健谈", "只是认识的人"],
        bridge_hints=["从见面会不会更累聊", "从节日会想到谁聊", "从平时想见面的人聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=10,
        canonical_focus="心里堵的时候，有没有人能听你说说",
        allowed_signals=["有人听烦恼", "有人接情绪", "能说日常烦心事", "说出口后有人接得住"],
        disallowed_drift=["单次倾诉", "只愿意独自消化"],
        bridge_hints=["从最近烦心事聊", "从下班后的碎碎念聊", "从想找人说说的时候聊"],
    ),
    LonelinessQuestionAnchor(
        question_id=11,
        canonical_focus="真需要朋友支持时，联系出去会不会有人回你、接你一下",
        allowed_signals=["需要朋友时能不能联系到人", "联系后有没有回应", "想找人时心里有没有底", "朋友支持会不会掉线"],
        disallowed_drift=["通讯录里有人", "泛泛认识的人", "单纯怕打扰别人", "只在网上看看内容"],
        bridge_hints=["从真有事先想到谁聊", "从需要朋友支持时会不会联系聊", "从联系出去后有没有回应聊"],
    ),
)


def list_questions() -> tuple[LonelinessQuestion, ...]:
    """返回量表题目列表。"""

    return QUESTIONS


def list_question_anchors() -> tuple[LonelinessQuestionAnchor, ...]:
    """返回量表题目的语义锚点列表。"""

    return QUESTION_ANCHORS


def get_question(question_id: int) -> LonelinessQuestion:
    """根据题号获取量表题目。"""

    for question in QUESTIONS:
        if question.question_id == question_id:
            return question
    raise KeyError(f"未找到题号为 {question_id} 的量表题目。")


def get_question_anchor(question_id: int) -> LonelinessQuestionAnchor:
    """根据题号获取量表题目的语义锚点。"""

    for anchor in QUESTION_ANCHORS:
        if anchor.question_id == question_id:
            return anchor
    raise KeyError(f"未找到题号为 {question_id} 的题目语义锚点。")


def score_answer(question: LonelinessQuestion, choice: LonelinessAnswerChoice) -> int:
    """按量表标准规则对单题作答计分。"""

    if question.direction == LonelinessDirection.NEGATIVE:
        return 0 if choice == LonelinessAnswerChoice.NO else 1
    return 0 if choice == LonelinessAnswerChoice.YES else 1


def classify_total_score(total_score: int) -> tuple[str, str]:
    """根据总分返回等级和解释文本。"""

    if total_score <= 2:
        return "不孤独", "当前量表结果显示你的孤独感整体较低，现有支持连接相对稳定。"
    if total_score <= 8:
        return "中度孤独", "当前量表结果提示你存在一定程度的孤独感，建议结合近期处境进一步了解触发因素。"
    if total_score <= 10:
        return "重度孤独", "当前量表结果提示你的孤独感较强，需要更认真地关注陪伴、支持和情绪承接。"
    return "极重度孤独", "当前量表结果提示你的孤独感处于很高水平，建议尽快建立更稳定的支持与求助路径。"


def calculate_assessment_result(
    *,
    user_id: str,
    thread_id: str,
    answers: Iterable[LonelinessAnswer],
    created_at: str,
) -> LonelinessAssessmentResult:
    """将 11 题作答转换为结构化评估结果。"""

    normalized_answers = sorted(answers, key=lambda item: item.question_id)
    if len(normalized_answers) != len(QUESTIONS):
        raise ValueError("量表作答不完整，必须包含全部 11 题答案。")

    scored_answers: list[LonelinessScoredAnswer] = []
    emotional_score = 0
    social_score = 0
    total_score = 0

    for answer in normalized_answers:
        question = get_question(answer.question_id)
        score = score_answer(question, answer.choice)
        scored_answer = LonelinessScoredAnswer(
            question_id=answer.question_id,
            choice=answer.choice,
            score=score,
            dimension=question.dimension,
            direction=question.direction,
        )
        scored_answers.append(scored_answer)
        total_score += score
        if question.dimension == LonelinessDimension.EMOTIONAL:
            emotional_score += score
        else:
            social_score += score

    level, interpretation = classify_total_score(total_score)
    return LonelinessAssessmentResult(
        user_id=user_id,
        thread_id=thread_id,
        answers=normalized_answers,
        scored_answers=scored_answers,
        total_score=total_score,
        emotional_loneliness_score=emotional_score,
        social_loneliness_score=social_score,
        level=level,
        interpretation=interpretation,
        created_at=created_at,
    )


def get_next_unanswered_question(
    answers: Iterable[LonelinessAnswer],
) -> LonelinessQuestion | None:
    """返回当前草稿中下一道未回答的题目。"""

    answered_question_ids = {answer.question_id for answer in answers}
    for question in QUESTIONS:
        if question.question_id not in answered_question_ids:
            return question
    return None
