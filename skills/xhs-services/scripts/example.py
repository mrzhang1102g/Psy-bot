"""xhs-services skill 使用示例。"""

from __future__ import annotations

from xhs_skill import XHSSkill


def main() -> None:
    """执行一组最小示例调用。"""

    skill = XHSSkill()
    print(skill.get_channels())


if __name__ == "__main__":
    main()
