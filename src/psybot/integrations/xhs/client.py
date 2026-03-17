"""小红书高层服务封装。"""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, urlparse

from ...config import get_settings
from .xhs_pc_apis import XhsApis


class XhsServiceError(RuntimeError):
    """表示小红书服务调用失败。"""


class XhsService:
    """对外提供结构化小红书能力的高层服务。"""

    def __init__(
        self,
        cookies_str: str | None = None,
        *,
        cache_dir: str | Path | None = None,
    ) -> None:
        """初始化小红书服务。"""

        settings = get_settings()
        self._cookies_str = settings.api.xhs_cookies if cookies_str is None else cookies_str
        self._cache_dir = Path(cache_dir) if cache_dir else settings.paths.xhs_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._apis = XhsApis()
        self._node_binary = settings.dependencies.node_binary
        self._crypto_js_available: bool | None = None
        self._ensure_node_on_path()

    def _ensure_node_on_path(self) -> None:
        """在运行前将检测到的 Node.js 目录补入 PATH。"""

        if self._node_binary is None:
            return
        node_dir = str(self._node_binary.parent)
        current_path = os.environ.get("PATH", "")
        path_entries = current_path.split(os.pathsep) if current_path else []
        if node_dir not in path_entries:
            os.environ["PATH"] = node_dir + os.pathsep + current_path if current_path else node_dir

    def _missing_static_assets(self) -> list[str]:
        """返回当前 XHS 集成缺失的静态脚本文件列表。"""

        static_dir = Path(__file__).resolve().parent / "static"
        required_files = [
            "xhs_xs_xsc_56.js",
        ]
        return [
            filename
            for filename in required_files
            if not (static_dir / filename).exists()
        ]

    def _has_crypto_js(self) -> bool:
        """检查当前 Node.js 运行环境中是否可解析 `crypto-js`。"""

        if self._crypto_js_available is not None:
            return self._crypto_js_available
        if self._node_binary is None:
            self._crypto_js_available = False
            return self._crypto_js_available

        completed = subprocess.run(
            [str(self._node_binary), "-e", "require('crypto-js')"],
            check=False,
            capture_output=True,
            text=True,
        )
        self._crypto_js_available = completed.returncode == 0
        return self._crypto_js_available

    def is_available(self) -> tuple[bool, str]:
        """检查当前环境是否满足小红书真实调用条件。"""

        settings = get_settings()
        self._ensure_node_on_path()
        if not self._cookies_str:
            return False, "缺少 XHS_COOKIES，无法调用小红书能力。"
        if not settings.dependencies.has_node or self._node_binary is None:
            return False, "未找到 Node.js，请确认 NODEJS_DIR 或 NODE_BINARY 配置正确。"
        missing_assets = self._missing_static_assets()
        if missing_assets:
            return False, "缺少 XHS 静态脚本：" + ", ".join(missing_assets)
        if not self._has_crypto_js():
            return False, "缺少 Node 模块 crypto-js，请在项目根目录执行 `npm install crypto-js`。"
        return True, f"ok:{self._node_binary}"

    def _require_available(self) -> None:
        """在真实调用前检查可用性。"""

        available, message = self.is_available()
        if not available:
            raise XhsServiceError(message)

    def _parse_note(self, note: dict) -> dict[str, str]:
        """将小红书笔记对象整理成扁平结构。"""

        note_card = note.get("note_card", {})
        user = note_card.get("user", {})
        interact_info = note_card.get("interact_info", {})
        title = note_card.get("display_title", note_card.get("title", "无标题"))
        nickname = user.get("nickname", user.get("nick_name", "未知用户"))
        note_id = note.get("id", "")
        xsec_token = note.get("xsec_token", "")
        note_url = ""
        if note_id and xsec_token:
            note_url = (
                "https://www.xiaohongshu.com/explore/"
                f"{note_id}?xsec_token={xsec_token}&xsec_source=pc_user"
            )
        return {
            "title": title,
            "nickname": nickname,
            "liked_count": str(interact_info.get("liked_count", "0")),
            "comment_count": str(interact_info.get("comment_count", "0")),
            "collect_count": str(interact_info.get("collected_count", "0")),
            "share_count": str(interact_info.get("share_count", "0")),
            "note_url": note_url,
            "note_id": note_id,
            "xsec_token": xsec_token,
        }

    def get_channels(self) -> dict[str, object]:
        """获取首页频道列表。"""

        self._require_available()
        success, msg, result = self._apis.get_homefeed_all_channel(self._cookies_str)
        if not success:
            raise XhsServiceError(msg)
        channels = [
            {
                "id": item.get("id", ""),
                "name": item.get("name", ""),
            }
            for item in result.get("data", {}).get("categories", [])
        ]
        return {
            "success": True,
            "message": f"获取成功，共 {len(channels)} 个频道。",
            "channels": channels,
        }

    def get_homefeed_recommend(
        self,
        *,
        require_num: int = 10,
        category: str = "",
    ) -> dict[str, object]:
        """获取首页推荐笔记。"""

        self._require_available()
        success, msg, notes = self._apis.get_homefeed_recommend_by_num(
            category,
            require_num,
            self._cookies_str,
        )
        if not success:
            raise XhsServiceError(msg)
        parsed_notes = [self._parse_note(note) for note in notes]
        return {
            "success": True,
            "message": f"获取成功，共 {len(parsed_notes)} 条笔记。",
            "notes": parsed_notes,
        }

    def search_note(
        self,
        query: str,
        *,
        require_num: int = 10,
        sort_type_choice: int = 0,
    ) -> dict[str, object]:
        """根据关键词搜索小红书笔记。"""

        self._require_available()
        success, msg, notes = self._apis.search_some_note(
            query,
            require_num,
            self._cookies_str,
            sort_type_choice,
        )
        if not success:
            raise XhsServiceError(msg)
        parsed_notes = [self._parse_note(note) for note in notes]
        return {
            "success": True,
            "message": f"搜索成功，共 {len(parsed_notes)} 条笔记。",
            "query": query,
            "notes": parsed_notes,
        }

    def get_note_info(self, url: str) -> dict[str, object]:
        """获取笔记详情。"""

        self._require_available()
        invalid_reason = self._validate_note_url(url)
        if invalid_reason:
            return {
                "success": False,
                "message": invalid_reason,
                "note": {},
                "degraded_reason": invalid_reason,
            }
        success, msg, result = self._apis.get_note_info(url, self._cookies_str)
        if not success:
            return {
                "success": False,
                "message": msg,
                "note": {},
                "degraded_reason": msg,
            }
        item_list = result.get("data", {}).get("items", [])
        note_card = item_list[0].get("note_card", {}) if item_list else {}
        user = note_card.get("user", {})
        interact = note_card.get("interact_info", {})
        return {
            "success": True,
            "message": "获取成功。",
            "note": {
                "title": note_card.get("title", ""),
                "description": note_card.get("desc", ""),
                "nickname": user.get("nickname", user.get("nick_name", "")),
                "publish_time": str(note_card.get("time", "")),
                "ip_location": note_card.get("ip_location", ""),
                "liked_count": str(interact.get("liked_count", "0")),
                "comment_count": str(interact.get("comment_count", "0")),
                "collect_count": str(interact.get("collected_count", "0")),
                "share_count": str(interact.get("share_count", "0")),
                "url": url,
            },
        }

    def get_note_comments(
        self,
        url: str,
        *,
        require_num: int = 10,
    ) -> dict[str, object]:
        """获取笔记评论。"""

        self._require_available()
        invalid_reason = self._validate_note_url(url)
        if invalid_reason:
            return {
                "success": False,
                "message": invalid_reason,
                "comments": [],
                "degraded_reason": invalid_reason,
            }
        success, msg, comments = self._apis.get_note_all_comment(url, self._cookies_str)
        if not success:
            return {
                "success": False,
                "message": msg,
                "comments": [],
                "degraded_reason": msg,
            }
        normalized_comments: list[dict[str, str]] = []
        for comment in comments[:require_num]:
            user_info = comment.get("user_info", {})
            normalized_comments.append(
                {
                    "content": comment.get("content", ""),
                    "nickname": user_info.get("nickname", "未知用户"),
                    "liked_count": str(comment.get("like_count", "0")),
                }
            )
        return {
            "success": True,
            "message": f"获取成功，共 {len(normalized_comments)} 条评论。",
            "comments": normalized_comments,
        }

    def extract_note_id(self, url: str) -> str | None:
        """从笔记 URL 中抽取 note_id。"""

        match = re.search(r"/explore/([0-9a-fA-F]+)", url)
        if match is None:
            return None
        return match.group(1)

    def _validate_note_url(self, url: str) -> str:
        """鏍￠獙绗旇閾炬帴鏄惁鍏峰璇︽儏鍜岃瘎璁鸿皟鐢ㄦ潯浠躲€?"""

        normalized_url = str(url or "").strip()
        if not normalized_url:
            return "笔记链接为空"
        if self.extract_note_id(normalized_url) is None:
            return "笔记链接缺少 note_id"
        parsed = urlparse(normalized_url)
        xsec_token = parse_qs(parsed.query).get("xsec_token", [""])[0].strip()
        if not xsec_token:
            return "笔记链接缺少 xsec_token"
        return ""
