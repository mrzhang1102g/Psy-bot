"""小红书集成服务测试。"""

from psybot.integrations.xhs import XhsService


def test_xhs_service_reports_unavailable_without_cookie():
    """验证未配置 Cookie 时服务会报告不可用。"""

    service = XhsService(cookies_str="")

    available, message = service.is_available()

    assert available is False
    assert "XHS_COOKIES" in message


def test_xhs_service_formats_search_result(monkeypatch):
    """验证搜索结果会被整理成扁平结构。"""

    service = XhsService(cookies_str="a1=test-cookie")
    monkeypatch.setattr(service, "_require_available", lambda: None)
    monkeypatch.setattr(
        service._apis,
        "search_some_note",
        lambda query, require_num, cookies_str, sort_type_choice=0: (
            True,
            "ok",
            [
                {
                    "id": "note-001",
                    "xsec_token": "token-001",
                    "note_card": {
                        "display_title": "低压力社交活动",
                        "user": {"nickname": "作者A"},
                        "interact_info": {
                            "liked_count": "12",
                            "comment_count": "3",
                            "collected_count": "4",
                            "share_count": "1",
                        },
                    },
                }
            ],
        ),
    )

    payload = service.search_note("社交", require_num=1)

    assert payload["notes"][0]["title"] == "低压力社交活动"
    assert payload["notes"][0]["nickname"] == "作者A"


def test_xhs_service_degrades_note_info_when_xsec_token_missing(monkeypatch):
    """验证详情链接缺少 xsec_token 时会降级返回而不是抛错。"""

    service = XhsService(cookies_str="a1=test-cookie")
    monkeypatch.setattr(service, "_require_available", lambda: None)

    payload = service.get_note_info("https://www.xiaohongshu.com/explore/64abc001")

    assert payload["success"] is False
    assert "xsec_token" in payload["message"]
    assert payload["note"] == {}
