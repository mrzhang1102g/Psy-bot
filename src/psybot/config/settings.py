"""集中管理项目运行配置的设置模块。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import os
import shutil
from typing import Any

from dotenv import dotenv_values
from pydantic import BaseModel, Field


def _as_bool(value: Any, default: bool) -> bool:
    """将环境变量等输入安全地转换为布尔值。"""

    if value is None:
        return default
    if isinstance(value, bool):
        return value

    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _as_int(value: Any, default: int) -> int:
    """将环境变量等输入安全地转换为整数值。"""

    if value is None:
        return default
    if isinstance(value, int):
        return value
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return default


def _resolve_path(value: str | None, default: Path, root_dir: Path) -> Path:
    """将相对路径解析为仓库根目录下的绝对路径。"""

    if not value:
        return default.resolve()

    candidate = Path(value).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    return (root_dir / candidate).resolve()


def _resolve_root_dir() -> Path:
    """返回当前仓库根目录。"""

    return Path(__file__).resolve().parents[3]


def _load_env_values(env_file: str | Path | None, root_dir: Path) -> dict[str, Any]:
    """合并 `.env` 文件和系统环境变量。"""

    default_env_file = root_dir / ".env"
    target_env_file = Path(env_file) if env_file else default_env_file
    file_values = {
        key: value
        for key, value in dotenv_values(target_env_file).items()
        if value is not None
    }
    return {**file_values, **os.environ}


def _candidate_node_binaries(values: dict[str, Any]) -> list[Path]:
    """返回当前环境可尝试使用的 Node.js 可执行文件候选列表。"""

    candidates: list[Path] = []
    env_binary = values.get("NODE_BINARY") or values.get("NODEJS_BINARY")
    env_dir = values.get("NODE_DIR") or values.get("NODEJS_DIR")
    executable_name = "node.exe" if os.name == "nt" else "node"

    if env_binary:
        candidates.append(Path(str(env_binary)).expanduser())
    if env_dir:
        candidates.append(Path(str(env_dir)).expanduser() / executable_name)

    resolved_in_path = shutil.which("node")
    if resolved_in_path:
        candidates.append(Path(resolved_in_path))

    candidates.extend(
        [
            Path(r"D:\DevelopSoftware\Nodejs") / executable_name,
            Path(r"C:\Program Files\nodejs") / executable_name,
            Path(r"C:\Program Files (x86)\nodejs") / executable_name,
        ]
    )
    return candidates


def _detect_node_binary(values: dict[str, Any]) -> Path | None:
    """检测当前环境可用的 Node.js 可执行文件路径。"""

    for candidate in _candidate_node_binaries(values):
        expanded = candidate.expanduser()
        if expanded.exists() and expanded.is_file():
            return expanded.resolve()
    return None


class PathSettings(BaseModel):
    """保存项目运行时会用到的关键路径配置。"""

    root_dir: Path
    src_dir: Path
    docs_dir: Path
    skills_dir: Path
    data_dir: Path
    runtime_dir: Path
    threads_dir: Path
    runtime_users_dir: Path
    xhs_cache_dir: Path
    profiles_dir: Path
    static_profiles_dir: Path
    dynamic_profiles_dir: Path
    logs_dir: Path
    simulator_runs_dir: Path


class ModelSettings(BaseModel):
    """保存模型相关配置项。"""

    default_model: str = Field(default="Pro/MiniMaxAI/MiniMax-M2.5")
    chat_model: str | None = None
    reasoning_model: str | None = None
    embedding_model: str | None = None
    simulator_model: str | None = None


class FeatureFlags(BaseModel):
    """保存运行期开关配置。"""

    enable_guardrails: bool = True
    enable_memory: bool = True
    enable_recommendation: bool = True
    enable_report: bool = True
    enable_profile_store: bool = True
    enable_langsmith_tracing: bool = False
    enable_xhs_tools: bool = True


class LogSettings(BaseModel):
    """保存日志输出相关配置。"""

    level: str = "INFO"
    directory: Path
    filename: str = "psybot.log"
    rotation: str = "10 MB"
    retention: str = "7 days"
    serialize: bool = False


class APISettings(BaseModel):
    """保存外部服务的凭据与访问地址。"""

    openai_api_key: str | None = None
    openai_base_url: str | None = None
    langsmith_api_key: str | None = None
    langchain_api_key: str | None = None
    xhs_cookies: str | None = None


class DependencySettings(BaseModel):
    """保存可选运行依赖的检测结果。"""

    has_node: bool = False
    node_binary: Path | None = None
    has_execjs: bool = False


class Settings(BaseModel):
    """聚合项目全部运行配置的统一设置对象。"""

    env: str = Field(default="development")
    default_user_id: str = "U001"
    default_thread_id: str = "thread-default"
    assessment_max_turns: int = 20
    assessment_same_question_max_attempts: int = 3
    retrieval_cooldown_turns: int = 2
    sim_test_max_turns: int = 20
    paths: PathSettings
    models: ModelSettings
    flags: FeatureFlags
    log: LogSettings
    api: APISettings
    dependencies: DependencySettings


def _build_paths(values: dict[str, Any], root_dir: Path) -> PathSettings:
    """根据环境变量构建路径配置。"""

    data_dir = _resolve_path(values.get("DATA_DIR"), root_dir / "data", root_dir)
    profiles_dir = _resolve_path(values.get("PROFILES_DIR"), data_dir / "profiles", root_dir)
    runtime_dir = _resolve_path(values.get("RUNTIME_DIR"), data_dir / "runtime", root_dir)
    threads_dir = _resolve_path(values.get("THREADS_DIR"), runtime_dir / "threads", root_dir)
    runtime_users_dir = _resolve_path(
        values.get("RUNTIME_USERS_DIR"),
        runtime_dir / "users",
        root_dir,
    )
    skills_dir = _resolve_path(values.get("SKILLS_DIR"), root_dir / "skills", root_dir)
    xhs_cache_dir = _resolve_path(values.get("XHS_CACHE_DIR"), runtime_dir / "xhs-cache", root_dir)
    logs_dir = _resolve_path(values.get("LOG_DIR"), runtime_dir / "logs", root_dir)
    simulator_runs_dir = _resolve_path(
        values.get("SIM_TEST_OUTPUT_DIR"),
        runtime_dir / "simulator-runs",
        root_dir,
    )

    return PathSettings(
        root_dir=root_dir,
        src_dir=root_dir / "src",
        docs_dir=root_dir / "docs",
        skills_dir=skills_dir,
        data_dir=data_dir,
        runtime_dir=runtime_dir,
        threads_dir=threads_dir,
        runtime_users_dir=runtime_users_dir,
        xhs_cache_dir=xhs_cache_dir,
        profiles_dir=profiles_dir,
        static_profiles_dir=_resolve_path(
            values.get("STATIC_PROFILES_DIR"),
            profiles_dir / "static",
            root_dir,
        ),
        dynamic_profiles_dir=_resolve_path(
            values.get("DYNAMIC_PROFILES_DIR"),
            profiles_dir / "dynamic",
            root_dir,
        ),
        logs_dir=logs_dir,
        simulator_runs_dir=simulator_runs_dir,
    )


def _build_models(values: dict[str, Any]) -> ModelSettings:
    """根据环境变量构建模型配置。"""

    default_model = values.get(
        "MODEL_NAME",
        ModelSettings.model_fields["default_model"].default,
    )
    return ModelSettings(
        default_model=default_model,
        chat_model=values.get("CHAT_MODEL") or default_model,
        reasoning_model=values.get("REASONING_MODEL"),
        embedding_model=values.get("EMBEDDING_MODEL"),
        simulator_model=values.get("SIMULATOR_MODEL") or values.get("SIM_TEST_MODEL"),
    )


def _build_flags(values: dict[str, Any]) -> FeatureFlags:
    """根据环境变量构建功能开关配置。"""

    return FeatureFlags(
        enable_guardrails=_as_bool(values.get("ENABLE_GUARDRAILS"), True),
        enable_memory=_as_bool(values.get("ENABLE_MEMORY"), True),
        enable_recommendation=_as_bool(values.get("ENABLE_RECOMMENDATION"), True),
        enable_report=_as_bool(values.get("ENABLE_REPORT"), True),
        enable_profile_store=_as_bool(values.get("ENABLE_PROFILE_STORE"), True),
        enable_langsmith_tracing=_as_bool(values.get("LANGCHAIN_TRACING_V2"), False),
        enable_xhs_tools=_as_bool(values.get("ENABLE_XHS_TOOLS"), True),
    )


def _build_api_settings(values: dict[str, Any]) -> APISettings:
    """根据环境变量构建外部服务配置。"""

    return APISettings(
        openai_api_key=values.get("OPENAI_API_KEY"),
        openai_base_url=values.get("OPENAI_BASE_URL"),
        langsmith_api_key=values.get("LANGSMITH_API_KEY") or values.get("LANGCHAIN_API_KEY"),
        langchain_api_key=values.get("LANGCHAIN_API_KEY"),
        xhs_cookies=values.get("XHS_COOKIES") or values.get("xhs_cookies") or values.get("COOKIES"),
    )


def _build_dependencies(values: dict[str, Any]) -> DependencySettings:
    """检测当前环境中和外部集成相关的依赖。"""

    try:
        import execjs  # noqa: F401

        has_execjs = True
    except ImportError:
        has_execjs = False

    node_binary = _detect_node_binary(values)
    return DependencySettings(
        has_node=node_binary is not None,
        node_binary=node_binary,
        has_execjs=has_execjs,
    )


def _ensure_runtime_directories(paths: PathSettings) -> None:
    """创建运行时需要的目录。"""

    for directory in [
        paths.data_dir,
        paths.runtime_dir,
        paths.threads_dir,
        paths.runtime_users_dir,
        paths.xhs_cache_dir,
        paths.profiles_dir,
        paths.static_profiles_dir,
        paths.dynamic_profiles_dir,
        paths.logs_dir,
        paths.skills_dir,
        paths.simulator_runs_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def load_settings(env_file: str | Path | None = None) -> Settings:
    """从默认值、`.env` 文件和系统环境变量中加载配置。"""

    root_dir = _resolve_root_dir()
    values = _load_env_values(env_file, root_dir)
    paths = _build_paths(values, root_dir)
    _ensure_runtime_directories(paths)

    log = LogSettings(
        level=str(values.get("LOG_LEVEL", "INFO")).upper(),
        directory=paths.logs_dir,
        filename=values.get("LOG_FILENAME", "psybot.log"),
        rotation=values.get("LOG_ROTATION", "10 MB"),
        retention=values.get("LOG_RETENTION", "7 days"),
        serialize=_as_bool(values.get("LOG_SERIALIZE"), False),
    )

    return Settings(
        env=values.get("APP_ENV", "development"),
        default_user_id=values.get("DEFAULT_USER_ID", "U001"),
        default_thread_id=values.get("DEFAULT_THREAD_ID", "thread-default"),
        assessment_max_turns=max(_as_int(values.get("ASSESSMENT_MAX_TURNS"), 20), 1),
        assessment_same_question_max_attempts=max(
            _as_int(values.get("ASSESSMENT_SAME_QUESTION_MAX_ATTEMPTS"), 3),
            1,
        ),
        retrieval_cooldown_turns=max(
            _as_int(values.get("RETRIEVAL_COOLDOWN_TURNS"), 2),
            0,
        ),
        sim_test_max_turns=max(
            _as_int(
                values.get("SIM_TEST_MAX_TURNS"),
                _as_int(values.get("ASSESSMENT_MAX_TURNS"), 20),
            ),
            1,
        ),
        paths=paths,
        models=_build_models(values),
        flags=_build_flags(values),
        log=log,
        api=_build_api_settings(values),
        dependencies=_build_dependencies(values),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回缓存后的默认配置实例。"""

    return load_settings()


def clear_settings_cache() -> None:
    """清理配置缓存，便于测试脚本在覆写环境变量后重新加载设置。"""

    get_settings.cache_clear()
