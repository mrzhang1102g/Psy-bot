"""用户档案领域模型。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class CommunicationStyle(BaseModel):
    """描述用户沟通偏好的数据模型。"""

    tone: str = ""
    formality: str = ""
    default_verbosity: str = ""
    preferred_response_style: str = ""


class HealthBackground(BaseModel):
    """描述用户健康背景的数据模型。"""

    sleep_pattern: str = ""
    exercise_habit: str = ""
    mental_health_history: str = ""


class StaticUserProfile(BaseModel):
    """描述静态用户档案的数据模型。"""

    role_id: str
    name: str
    gender: str = ""
    birthday: str = ""
    age: int | None = None
    city: str = ""
    education: str = ""
    occupation: str = ""
    company_type: str = ""
    marital_status: str = ""
    living_situation: str = ""
    identity: str = ""
    persona_traits: list[str] = Field(default_factory=list)
    communication_style: CommunicationStyle = Field(
        default_factory=CommunicationStyle
    )
    interests: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    support_system: list[str] = Field(default_factory=list)
    health_background: HealthBackground = Field(default_factory=HealthBackground)
    boundaries: list[str] = Field(default_factory=list)

    def to_summary_text(self) -> str:
        """将用户档案整理为适合提示词使用的摘要文本。"""

        summary_lines = [
            f"用户ID：{self.role_id}",
            f"身份概述：{self.identity or self.name}",
            f"所在城市：{self.city or '未知'}",
            f"职业：{self.occupation or '未知'}",
            f"沟通语气偏好：{self.communication_style.tone or '未提供'}",
            f"偏好的回答风格：{self.communication_style.preferred_response_style or '未提供'}",
            f"人格特征：{', '.join(self.persona_traits) or '未提供'}",
            f"兴趣爱好：{', '.join(self.interests) or '未提供'}",
            f"支持系统：{', '.join(self.support_system) or '未提供'}",
            f"边界偏好：{', '.join(self.boundaries) or '未提供'}",
        ]
        return "\n".join(summary_lines)


class UserProfileDocument(BaseModel):
    """描述用户档案文件结构的数据模型。"""

    static_profile: StaticUserProfile

    def to_summary_text(self) -> str:
        """输出档案摘要文本。"""

        return self.static_profile.to_summary_text()
