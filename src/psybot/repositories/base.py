"""仓储层文件读写基础工具。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from datetime import datetime, timezone


def utc_now_iso() -> str:
    """返回 UTC ISO 格式时间戳。"""

    return datetime.now(timezone.utc).isoformat()


def ensure_parent_dir(path: str | Path) -> Path:
    """确保目标文件的父目录存在。"""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def read_json(path: str | Path, default: Any = None) -> Any:
    """读取 JSON 文件，不存在时返回默认值。"""

    file_path = Path(path)
    if not file_path.exists():
        return default
    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: str | Path, payload: Any) -> Path:
    """将对象写入 JSON 文件。"""

    file_path = ensure_parent_dir(path)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
    return file_path


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL 文件中的全部记录。"""

    file_path = Path(path)
    if not file_path.exists():
        return []

    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def append_jsonl(path: str | Path, record: dict[str, Any]) -> Path:
    """向 JSONL 文件追加一条记录。"""

    file_path = ensure_parent_dir(path)
    with file_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")
    return file_path
