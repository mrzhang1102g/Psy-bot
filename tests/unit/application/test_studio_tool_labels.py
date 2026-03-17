"""Studio Tool Calls 显示名测试。"""

from psybot.interfaces.studio_tool_labels import get_studio_tool_display_name


def test_get_studio_tool_display_name_maps_known_internal_keys():
    """验证内部 trace 键会映射为固定中文业务名。"""

    assert get_studio_tool_display_name("get_user_profile") == "读取静态档案"
    assert get_studio_tool_display_name("assessment_coordinator") == "评测协调规划"
    assert get_studio_tool_display_name("assessment_turn_plan") == "评测协调规划"
    assert get_studio_tool_display_name("content_retrieval") == "内容检索"
    assert get_studio_tool_display_name("next_assessment_question") == "下一轮评测问题"


def test_get_studio_tool_display_name_falls_back_to_original_name():
    """验证未知键会保留原始名称。"""

    assert get_studio_tool_display_name("unknown_tool") == "unknown_tool"
