"""xhs-services skill 冒烟测试。"""

from __future__ import annotations

import pytest

from xhs_skill import XHSSkill


def test_xhs_skill_can_be_initialized() -> None:
    """验证 skill 外壳能够被实例化。"""

    skill = XHSSkill()

    available, _ = skill._service.is_available()
    assert isinstance(available, bool)
