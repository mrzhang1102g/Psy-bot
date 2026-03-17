"""用户档案仓储测试。"""

from psybot.domain.user_profile import UserProfileDocument
from psybot.repositories import UserProfileRepository


def test_profile_repository_reads_static_profile():
    """验证仓储可以读取现有静态用户档案。"""

    repository = UserProfileRepository()

    profile = repository.get_profile("U001")

    assert isinstance(profile, UserProfileDocument)
    assert profile.static_profile.role_id == "U001"
    assert profile.static_profile.name


def test_profile_summary_contains_identity():
    """验证档案摘要会输出身份信息。"""

    repository = UserProfileRepository()
    profile = repository.get_profile("U001")

    summary = profile.to_summary_text()

    assert "用户ID：U001" in summary
    assert "身份概述：" in summary
