"""Studio Tool Calls 显示名映射。"""

from __future__ import annotations


STUDIO_TOOL_DISPLAY_NAMES: dict[str, str] = {
    "get_user_profile": "读取静态档案",
    "get_dynamic_profile": "读取动态档案",
    "assessment_coordinator": "评测协调规划",
    "assessment_turn_plan": "评测协调规划",
    "intent_classification": "意图识别",
    "query_rewrite": "query重写",
    "content_retrieval": "内容检索",
    "opening_retrieval": "开场检索",
    "active_content_retrieval": "主动检索",
    "passive_content_retrieval": "被动检索",
    "get_xhs_note_info": "帖子详情",
    "get_xhs_note_comments": "帖子评论",
    "coach_reply_revision": "主回复修订",
    "assessment_post_update": "评测进度更新",
    "next_assessment_question": "下一轮评测问题",
    "dynamic_profile_post_update": "更新档案",
    "conversation_persist": "写入历史",
    "save_loneliness_result": "保存评测结果",
    "generate_loneliness_report": "生成简要报告",
}


def get_studio_tool_display_name(tool_name: str) -> str:
    """返回 Studio 中展示给调试者看的工具名称。"""

    return STUDIO_TOOL_DISPLAY_NAMES.get(tool_name, tool_name)
