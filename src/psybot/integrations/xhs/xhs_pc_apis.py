"""小红书 PC API 访问实现。"""

from __future__ import annotations

import json
import urllib.parse

import requests

from .xhs_utils import generate_request_params, generate_x_b3_traceid, splice_str


class XhsApis:
    """封装小红书 PC 侧常用 API。"""

    def __init__(self) -> None:
        """初始化 API 客户端。"""

        self.base_url = "https://edith.xiaohongshu.com"

    def get_homefeed_all_channel(
        self,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取主页所有频道。"""

        res_json: dict | None = None
        try:
            api = "/api/sns/web/v1/homefeed/category"
            headers, cookies, _ = generate_request_params(cookies_str, api, "", "GET")
            response = requests.get(
                self.base_url + api,
                headers=headers,
                cookies=cookies,
                proxies=proxies,
                timeout=30,
            )
            res_json = response.json()
            success, msg = res_json["success"], res_json["msg"]
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, res_json or {}

    def get_homefeed_recommend(
        self,
        category: str,
        cursor_score: str,
        refresh_type: int,
        note_index: int,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取一页首页推荐笔记。"""

        res_json: dict | None = None
        try:
            api = "/api/sns/web/v1/homefeed"
            data = {
                "cursor_score": cursor_score,
                "num": 20,
                "refresh_type": refresh_type,
                "note_index": note_index,
                "unread_begin_note_id": "",
                "unread_end_note_id": "",
                "unread_note_count": 0,
                "category": category,
                "search_key": "",
                "need_num": 10,
                "image_formats": ["jpg", "webp", "avif"],
                "need_filter_image": False,
            }
            headers, cookies, trans_data = generate_request_params(
                cookies_str,
                api,
                data,
                "POST",
            )
            response = requests.post(
                self.base_url + api,
                headers=headers,
                data=trans_data,
                cookies=cookies,
                proxies=proxies,
                timeout=30,
            )
            res_json = response.json()
            success, msg = res_json["success"], res_json["msg"]
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, res_json or {}

    def get_homefeed_recommend_by_num(
        self,
        category: str,
        require_num: int,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, list[dict]]:
        """按数量获取首页推荐笔记。"""

        cursor_score = ""
        refresh_type = 1
        note_index = 0
        note_list: list[dict] = []
        success = True
        msg = "success"
        try:
            while True:
                success, msg, res_json = self.get_homefeed_recommend(
                    category,
                    cursor_score,
                    refresh_type,
                    note_index,
                    cookies_str,
                    proxies,
                )
                if not success:
                    raise RuntimeError(msg)
                if "items" not in res_json.get("data", {}):
                    break
                notes = res_json["data"]["items"]
                note_list.extend(notes)
                cursor_score = res_json["data"]["cursor_score"]
                refresh_type = 3
                note_index += 20
                if len(note_list) >= require_num:
                    break
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, note_list[:require_num]

    def get_note_info(
        self,
        url: str,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取单篇笔记详情。"""

        res_json: dict | None = None
        try:
            url_parse = urllib.parse.urlparse(url)
            note_id = url_parse.path.split("/")[-1]
            kvs = url_parse.query.split("&") if url_parse.query else []
            kv_dist = {
                kv.split("=")[0]: kv.split("=")[1]
                for kv in kvs
                if "=" in kv
            }
            api = "/api/sns/web/v1/feed"
            data = {
                "source_note_id": note_id,
                "image_formats": ["jpg", "webp", "avif"],
                "extra": {"need_body_topic": "1"},
                "xsec_source": kv_dist.get("xsec_source", "pc_search"),
                "xsec_token": kv_dist["xsec_token"],
            }
            headers, cookies, serialized_data = generate_request_params(
                cookies_str,
                api,
                data,
                "POST",
            )
            response = requests.post(
                self.base_url + api,
                headers=headers,
                data=serialized_data,
                cookies=cookies,
                proxies=proxies,
                timeout=30,
            )
            res_json = response.json()
            success, msg = res_json["success"], res_json["msg"]
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, res_json or {}

    def search_note(
        self,
        query: str,
        cookies_str: str,
        page: int = 1,
        sort_type_choice: int = 0,
        note_type: int = 0,
        note_time: int = 0,
        note_range: int = 0,
        pos_distance: int = 0,
        geo: str = "",
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取一页搜索笔记结果。"""

        res_json: dict | None = None
        sort_type = "general"
        if sort_type_choice == 1:
            sort_type = "time_descending"
        elif sort_type_choice == 2:
            sort_type = "popularity_descending"
        elif sort_type_choice == 3:
            sort_type = "comment_descending"
        elif sort_type_choice == 4:
            sort_type = "collect_descending"
        filter_note_type = "不限"
        if note_type == 1:
            filter_note_type = "视频笔记"
        elif note_type == 2:
            filter_note_type = "普通笔记"
        filter_note_time = "不限"
        if note_time == 1:
            filter_note_time = "一天内"
        elif note_time == 2:
            filter_note_time = "一周内"
        elif note_time == 3:
            filter_note_time = "半年内"
        filter_note_range = "不限"
        if note_range == 1:
            filter_note_range = "已看过"
        elif note_range == 2:
            filter_note_range = "未看过"
        elif note_range == 3:
            filter_note_range = "已关注"
        filter_pos_distance = "不限"
        if pos_distance == 1:
            filter_pos_distance = "同城"
        elif pos_distance == 2:
            filter_pos_distance = "附近"
        if geo:
            geo = json.dumps(geo, separators=(",", ":"))

        try:
            api = "/api/sns/web/v1/search/notes"
            data = {
                "keyword": query,
                "page": page,
                "page_size": 20,
                "search_id": generate_x_b3_traceid(21),
                "sort": "general",
                "note_type": 0,
                "ext_flags": [],
                "filters": [
                    {"tags": [sort_type], "type": "sort_type"},
                    {"tags": [filter_note_type], "type": "filter_note_type"},
                    {"tags": [filter_note_time], "type": "filter_note_time"},
                    {"tags": [filter_note_range], "type": "filter_note_range"},
                    {"tags": [filter_pos_distance], "type": "filter_pos_distance"},
                ],
                "geo": geo,
                "image_formats": ["jpg", "webp", "avif"],
            }
            headers, cookies, serialized_data = generate_request_params(
                cookies_str,
                api,
                data,
                "POST",
            )
            response = requests.post(
                self.base_url + api,
                headers=headers,
                data=serialized_data.encode("utf-8"),
                cookies=cookies,
                proxies=proxies,
                timeout=30,
            )
            res_json = response.json()
            success, msg = res_json["success"], res_json["msg"]
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, res_json or {}

    def search_some_note(
        self,
        query: str,
        require_num: int,
        cookies_str: str,
        sort_type_choice: int = 0,
        note_type: int = 0,
        note_time: int = 0,
        note_range: int = 0,
        pos_distance: int = 0,
        geo: str = "",
        proxies: dict | None = None,
    ) -> tuple[bool, str, list[dict]]:
        """按数量搜索笔记。"""

        page = 1
        note_list: list[dict] = []
        success = True
        msg = "success"
        try:
            while True:
                success, msg, res_json = self.search_note(
                    query,
                    cookies_str,
                    page,
                    sort_type_choice,
                    note_type,
                    note_time,
                    note_range,
                    pos_distance,
                    geo,
                    proxies,
                )
                if not success:
                    raise RuntimeError(msg)
                if "items" not in res_json.get("data", {}):
                    break
                notes = res_json["data"]["items"]
                note_list.extend(notes)
                page += 1
                if len(note_list) >= require_num or not res_json["data"]["has_more"]:
                    break
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, note_list[:require_num]

    def get_note_out_comment(
        self,
        note_id: str,
        cursor: str,
        xsec_token: str,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取笔记一级评论分页结果。"""

        res_json: dict | None = None
        try:
            api = "/api/sns/web/v2/comment/page"
            params = {
                "note_id": note_id,
                "cursor": cursor,
                "top_comment_id": "",
                "image_formats": "jpg,webp,avif",
                "xsec_token": xsec_token,
            }
            splice_api = splice_str(api, params)
            headers, cookies, _ = generate_request_params(
                cookies_str,
                splice_api,
                "",
                "GET",
            )
            response = requests.get(
                self.base_url + splice_api,
                headers=headers,
                cookies=cookies,
                proxies=proxies,
                timeout=30,
            )
            res_json = response.json()
            success, msg = res_json["success"], res_json["msg"]
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, res_json or {}

    def get_note_all_out_comment(
        self,
        note_id: str,
        xsec_token: str,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, list[dict]]:
        """获取全部一级评论。"""

        cursor = ""
        comment_list: list[dict] = []
        success = True
        msg = "success"
        try:
            while True:
                success, msg, res_json = self.get_note_out_comment(
                    note_id,
                    cursor,
                    xsec_token,
                    cookies_str,
                    proxies,
                )
                if not success:
                    raise RuntimeError(msg)
                comments = res_json["data"]["comments"]
                cursor = str(res_json["data"].get("cursor", ""))
                comment_list.extend(comments)
                if len(comment_list) == 0 or not res_json["data"]["has_more"]:
                    break
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, comment_list

    def get_note_inner_comment(
        self,
        comment: dict,
        cursor: str,
        xsec_token: str,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取笔记二级评论分页结果。"""

        res_json: dict | None = None
        try:
            api = "/api/sns/web/v2/comment/sub/page"
            params = {
                "note_id": comment["note_id"],
                "root_comment_id": comment["id"],
                "num": "10",
                "cursor": cursor,
                "image_formats": "jpg,webp,avif",
                "top_comment_id": "",
                "xsec_token": xsec_token,
            }
            splice_api = splice_str(api, params)
            headers, cookies, _ = generate_request_params(
                cookies_str,
                splice_api,
                "",
                "GET",
            )
            response = requests.get(
                self.base_url + splice_api,
                headers=headers,
                cookies=cookies,
                proxies=proxies,
                timeout=30,
            )
            res_json = response.json()
            success, msg = res_json["success"], res_json["msg"]
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, res_json or {}

    def get_note_all_inner_comment(
        self,
        comment: dict,
        xsec_token: str,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, dict]:
        """获取某条一级评论下的全部二级评论。"""

        try:
            if not comment["sub_comment_has_more"]:
                return True, "success", comment
            cursor = comment["sub_comment_cursor"]
            inner_comment_list: list[dict] = []
            while True:
                success, msg, res_json = self.get_note_inner_comment(
                    comment,
                    cursor,
                    xsec_token,
                    cookies_str,
                    proxies,
                )
                if not success:
                    raise RuntimeError(msg)
                comments = res_json["data"]["comments"]
                cursor = str(res_json["data"].get("cursor", ""))
                inner_comment_list.extend(comments)
                if not res_json["data"]["has_more"]:
                    break
            comment["sub_comments"].extend(inner_comment_list)
            success, msg = True, "success"
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, comment

    def get_note_all_comment(
        self,
        url: str,
        cookies_str: str,
        proxies: dict | None = None,
    ) -> tuple[bool, str, list[dict]]:
        """获取一篇笔记的全部评论。"""

        out_comment_list: list[dict] = []
        success = True
        msg = "success"
        try:
            url_parse = urllib.parse.urlparse(url)
            note_id = url_parse.path.split("/")[-1]
            kvs = url_parse.query.split("&") if url_parse.query else []
            kv_dist = {
                kv.split("=")[0]: kv.split("=")[1]
                for kv in kvs
                if "=" in kv
            }
            success, msg, out_comment_list = self.get_note_all_out_comment(
                note_id,
                kv_dist["xsec_token"],
                cookies_str,
                proxies,
            )
            if not success:
                raise RuntimeError(msg)
            for comment in out_comment_list:
                success, msg, _ = self.get_note_all_inner_comment(
                    comment,
                    kv_dist["xsec_token"],
                    cookies_str,
                    proxies,
                )
                if not success:
                    raise RuntimeError(msg)
        except Exception as exc:  # pragma: no cover
            success = False
            msg = str(exc)
        return success, msg, out_comment_list
