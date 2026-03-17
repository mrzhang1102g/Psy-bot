"""xhs-services skill 的协议适配入口。"""

from __future__ import annotations

from pathlib import Path
import sys

from dotenv import load_dotenv


def _ensure_project_src_in_path() -> None:
    """确保项目 `src` 目录可被当前 skill 导入。"""

    project_root = Path(__file__).resolve().parents[3]
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


class XHSSkill:
    """对外暴露 skill 协议所需命令的适配类。"""

    def __init__(self) -> None:
        """初始化 skill，并加载项目根目录 `.env`。"""

        project_root = Path(__file__).resolve().parents[3]
        load_dotenv(project_root / ".env")
        _ensure_project_src_in_path()
        from psybot.integrations.xhs import XhsService

        self._service = XhsService()

    def get_homefeed_recommend(
        self,
        require_num: int = 10,
        category: str = "",
    ) -> dict:
        """获取小红书首页推荐笔记。"""

        return self._service.get_homefeed_recommend(
            require_num=require_num,
            category=category,
        )

    def search_note(
        self,
        query: str,
        require_num: int = 10,
        sort_type: int = 0,
    ) -> dict:
        """按关键词搜索小红书笔记。"""

        return self._service.search_note(
            query,
            require_num=require_num,
            sort_type_choice=sort_type,
        )

    def get_note_info(self, url: str) -> dict:
        """获取指定笔记详情。"""

        return self._service.get_note_info(url)

    def get_note_comments(
        self,
        url: str,
        require_num: int = 10,
    ) -> dict:
        """获取指定笔记评论。"""

        return self._service.get_note_comments(url, require_num=require_num)

    def get_channels(self) -> dict:
        """获取小红书主页频道列表。"""

        return self._service.get_channels()
