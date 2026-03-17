"""小红书请求签名与请求参数工具。"""

from __future__ import annotations

import json
from pathlib import Path
import secrets
import shutil
import subprocess

from ....config import get_settings
from .cookie_util import trans_cookies


def _get_static_dir() -> Path:
    """返回 XHS JS 静态文件目录。"""

    return Path(__file__).resolve().parents[1] / "static"


def _get_node_binary() -> str:
    """返回用于执行签名脚本的 Node.js 可执行文件路径。"""

    settings = get_settings()
    if settings.dependencies.node_binary is not None:
        return str(settings.dependencies.node_binary)
    resolved = shutil.which("node")
    if resolved:
        return resolved
    raise RuntimeError("未找到 Node.js，可通过 NODE_BINARY 或 NODEJS_DIR 指定。")


def _run_signature_script(
    api: str,
    data: str | dict | list | None,
    a1: str,
    method: str,
) -> dict[str, str | int]:
    """通过 Node.js 子进程执行签名脚本并解析结构化结果。"""

    static_dir = _get_static_dir()
    script_path = static_dir / "xhs_xs_xsc_56.js"
    node_binary = _get_node_binary()
    payload = ""
    if data:
        if isinstance(data, str):
            payload = data
        else:
            payload = json.dumps(data, separators=(",", ":"), ensure_ascii=False)

    runner = """
const path = require("path");
const [modulePath, api, payload, a1, method] = process.argv.slice(1);
const mod = require(path.resolve(modulePath));
let parsedPayload = payload;
if (payload && typeof payload === "string") {
  try {
    parsedPayload = JSON.parse(payload);
  } catch (error) {
    parsedPayload = payload;
  }
}
const result = mod.get_request_headers_params(api, parsedPayload, a1, method || "POST");
process.stdout.write("\\n__PSYBOT_RESULT__" + JSON.stringify(result));
""".strip()

    completed = subprocess.run(
        [
            node_binary,
            "-e",
            runner,
            str(script_path),
            api,
            payload,
            a1,
            method,
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=str(static_dir),
    )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        stdout = completed.stdout.strip()
        message = stderr or stdout or "Node.js 签名脚本执行失败。"
        raise RuntimeError(message)

    marker = "__PSYBOT_RESULT__"
    marker_index = completed.stdout.rfind(marker)
    if marker_index < 0:
        stdout = completed.stdout.strip()
        raise RuntimeError(stdout or "签名脚本未返回可解析结果。")
    result_text = completed.stdout[marker_index + len(marker):].strip()
    return json.loads(result_text)


def generate_x_b3_traceid(length: int = 16) -> str:
    """生成请求链路追踪 ID。"""

    return "".join(secrets.choice("abcdef0123456789") for _ in range(length))


def generate_xs_xs_common(
    a1: str,
    api: str,
    data: str | dict | list | None = "",
    method: str = "POST",
) -> tuple[str, str, str]:
    """生成小红书请求头中的核心签名字段。"""

    ret = _run_signature_script(api, data or "", a1, method)
    return ret["xs"], ret["xt"], ret["xs_common"]


def generate_xray_traceid() -> str:
    """生成 `x-xray-traceid` 值。"""

    return secrets.token_hex(16)


def get_common_headers() -> dict[str, str]:
    """返回访问小红书网页时的默认请求头。"""

    return {
        "authority": "www.xiaohongshu.com",
        "accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
        "accept-language": "zh-CN,zh;q=0.9",
        "cache-control": "no-cache",
        "pragma": "no-cache",
        "referer": "https://www.xiaohongshu.com/",
        "sec-ch-ua": "\"Chromium\";v=\"122\", \"Not(A:Brand\";v=\"24\", \"Google Chrome\";v=\"122\"",
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": "\"Windows\"",
        "sec-fetch-dest": "document",
        "sec-fetch-mode": "navigate",
        "sec-fetch-site": "same-origin",
        "sec-fetch-user": "?1",
        "upgrade-insecure-requests": "1",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    }


def get_request_headers_template() -> dict[str, str]:
    """返回小红书 API 请求头模板。"""

    return {
        "authority": "edith.xiaohongshu.com",
        "accept": "application/json, text/plain, */*",
        "accept-language": "zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6",
        "cache-control": "no-cache",
        "content-type": "application/json;charset=UTF-8",
        "origin": "https://www.xiaohongshu.com",
        "pragma": "no-cache",
        "referer": "https://www.xiaohongshu.com/",
        "sec-ch-ua": "\"Not A(Brand\";v=\"99\", \"Microsoft Edge\";v=\"121\", \"Chromium\";v=\"121\"",
        "sec-ch-ua-mobile": "?0",
        "sec-ch-ua-platform": "\"Windows\"",
        "sec-fetch-dest": "empty",
        "sec-fetch-mode": "cors",
        "sec-fetch-site": "same-site",
        "user-agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36 Edg/121.0.0.0",
        "x-b3-traceid": "",
        "x-mns": "unload",
        "x-s": "",
        "x-s-common": "",
        "x-t": "",
        "x-xray-traceid": generate_xray_traceid(),
    }


def generate_headers(
    a1: str,
    api: str,
    data: str | dict | list | None = "",
    method: str = "POST",
) -> tuple[dict[str, str], str]:
    """根据 Cookie 主键生成请求头和序列化数据。"""

    xs, xt, xs_common = generate_xs_xs_common(a1, api, data or "", method)
    headers = get_request_headers_template()
    headers["x-s"] = xs
    headers["x-t"] = str(xt)
    headers["x-s-common"] = xs_common
    headers["x-b3-traceid"] = generate_x_b3_traceid()
    serialized_data = ""
    if data:
        serialized_data = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    return headers, serialized_data


def generate_request_params(
    cookies_str: str,
    api: str,
    data: str | dict | list | None = "",
    method: str = "POST",
) -> tuple[dict[str, str], dict[str, str], str]:
    """根据 Cookie 和接口参数生成请求参数。"""

    cookies = trans_cookies(cookies_str)
    a1 = cookies["a1"]
    headers, serialized_data = generate_headers(a1, api, data, method)
    return headers, cookies, serialized_data


def splice_str(api: str, params: dict[str, str]) -> str:
    """将查询参数拼接到 API 路径后。"""

    segments = [
        f"{key}={value if value is not None else ''}"
        for key, value in params.items()
    ]
    return api + "?" + "&".join(segments)
