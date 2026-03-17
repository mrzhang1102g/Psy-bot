"""小红书 Cookies 处理工具。"""

from __future__ import annotations


def trans_cookies(cookies_str: str) -> dict[str, str]:
    """将 Cookie 字符串转换成字典。"""

    if "; " in cookies_str:
        pairs = cookies_str.split("; ")
    else:
        pairs = cookies_str.split(";")
    return {
        item.split("=")[0]: "=".join(item.split("=")[1:])
        for item in pairs
        if "=" in item
    }
