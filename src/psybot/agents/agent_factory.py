"""Agent 构建工厂。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config import Settings, get_settings
from ..domain import (
    DynamicUserProfile,
    LonelinessAssessmentResult,
    MemorySnapshot,
    RecommendationBundle,
    UserProfileDocument,
)
from ..integrations.xhs import XhsService
from ..prompts import build_system_prompt
from ..repositories import (
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
    UserProfileRepository,
)
from ..tools import (
    LonelinessToolProvider,
    MemoryToolProvider,
    ProfileToolProvider,
    RecommendationToolProvider,
    ReportToolProvider,
    XhsToolProvider,
)
from ..utils.logger import get_logger
from .state import PsybotAgentState

logger = get_logger("agent_factory")

try:
    from langchain.agents import create_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover
    create_agent = None
    AgentMiddleware = None
    BaseChatModel = None
    ChatOpenAI = None


def _require_langchain_dependencies() -> None:
    """检查 Agent 运行依赖是否已经安装。"""

    if create_agent is None or ChatOpenAI is None:
        raise ImportError(
            "未安装 langchain / langchain-openai，请先执行 `pip install -r requirements.txt`。"
        )


def build_chat_model(settings: Settings):
    """根据系统配置构建聊天模型实例。"""

    _require_langchain_dependencies()
    if not settings.api.openai_api_key:
        raise ValueError("缺少 OPENAI_API_KEY，无法初始化对话模型。")

    model_name = settings.models.chat_model or settings.models.default_model
    return ChatOpenAI(
        model=model_name,
        api_key=settings.api.openai_api_key,
        base_url=settings.api.openai_base_url,
        temperature=0.7,
    )


def _model_supports_tools(model: Any) -> bool:
    """判断当前模型是否实现了工具绑定能力。"""

    if model is None:
        return False
    if not hasattr(model, "bind_tools"):
        return False
    if BaseChatModel is None or not isinstance(model, BaseChatModel):
        return True
    return model.__class__.bind_tools is not BaseChatModel.bind_tools


class _AgentResultScaffoldMiddleware(AgentMiddleware):
    """为直接调用 `create_chat_agent` 的场景保留稳定返回结构。"""

    def before_agent(self, state: dict[str, Any], runtime) -> dict[str, Any]:
        """在 Agent 执行前补齐默认结果字段。"""

        _ = runtime
        return {
            "artifacts": dict(state.get("artifacts", {})),
            "state": dict(state.get("state", {})),
            "tool_trace": list(state.get("tool_trace", [])),
        }

    def after_agent(self, state: dict[str, Any], runtime) -> dict[str, Any]:
        """在 Agent 执行后保留结果字段。"""

        _ = runtime
        return {
            "artifacts": dict(state.get("artifacts", {})),
            "state": dict(state.get("state", {})),
            "tool_trace": list(state.get("tool_trace", [])),
        }


def _resolve_user_id(
    settings: Settings,
    configurable: Mapping[str, Any] | None = None,
) -> str:
    """从运行时配置中解析当前对话用户 ID。"""

    if configurable and configurable.get("user_id"):
        return str(configurable["user_id"])
    return settings.default_user_id


def _resolve_thread_id(
    settings: Settings,
    configurable: Mapping[str, Any] | None = None,
) -> str:
    """从运行时配置中解析当前线程 ID。"""

    if configurable and configurable.get("thread_id"):
        return str(configurable["thread_id"])
    return settings.default_thread_id


def _resolve_turn_context(
    configurable: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """从运行时配置中解析当前回合上下文。"""

    if not configurable:
        return None
    raw = configurable.get("turn_context")
    if raw is None:
        return None
    return dict(raw)


def _load_cached_context(
    *,
    user_id: str,
    turn_context: dict[str, Any] | None,
) -> tuple[
    UserProfileDocument,
    DynamicUserProfile | None,
    MemorySnapshot | None,
    LonelinessAssessmentResult | None,
    RecommendationBundle | None,
]:
    """优先从线程缓存读取上下文，缺失时再回仓储加载。"""

    cache = dict((turn_context or {}).get("cached_context", {}))
    cached_profile = cache.get("profile")
    cached_dynamic_profile = cache.get("dynamic_profile")
    cached_memory = cache.get("memory")
    cached_assessment = cache.get("latest_assessment")
    cached_recommendation = cache.get("latest_recommendation")

    if cached_profile:
        profile = UserProfileDocument.model_validate(cached_profile)
    else:
        profile = UserProfileRepository().get_profile(user_id)

    dynamic_profile = (
        DynamicUserProfile.model_validate(cached_dynamic_profile)
        if cached_dynamic_profile
        else DynamicProfileRepository().get_profile(user_id)
    )
    memory = (
        MemorySnapshot.model_validate(cached_memory)
        if cached_memory
        else MemoryRepository().get_snapshot(user_id)
    )
    latest_assessment = (
        LonelinessAssessmentResult.model_validate(cached_assessment)
        if cached_assessment
        else LonelinessRepository().get_latest_result(user_id)
    )
    latest_recommendation = (
        RecommendationBundle.model_validate(cached_recommendation)
        if cached_recommendation
        else RecommendationRepository().get_latest_bundle(user_id)
    )
    return (
        profile,
        dynamic_profile,
        memory,
        latest_assessment,
        latest_recommendation,
    )


def _build_providers(
    *,
    settings: Settings,
) -> dict[str, Any]:
    """构建全部工具 Provider。"""

    profile_repository = UserProfileRepository()
    dynamic_profile_repository = DynamicProfileRepository()
    memory_repository = MemoryRepository()
    loneliness_repository = LonelinessRepository()
    report_repository = ReportRepository()
    recommendation_repository = RecommendationRepository()
    xhs_service = XhsService()

    providers = {
        "profile": ProfileToolProvider(profile_repository, dynamic_profile_repository),
        "memory": MemoryToolProvider(memory_repository),
        "loneliness": LonelinessToolProvider(
            loneliness_repository,
            dynamic_profile_repository,
        ),
        "report": ReportToolProvider(
            profile_repository,
            loneliness_repository,
            report_repository,
            dynamic_profile_repository,
        ),
        "recommendation": RecommendationToolProvider(
            profile_repository,
            dynamic_profile_repository,
            loneliness_repository,
            recommendation_repository,
            xhs_service if settings.flags.enable_xhs_tools else None,
        ),
        "xhs": XhsToolProvider(xhs_service),
    }
    return providers


def _resolve_active_provider_names(
    *,
    settings: Settings,
    turn_context: dict[str, Any] | None,
) -> list[str]:
    """根据当前回合上下文决定本轮需要挂载的工具 Provider。"""

    active_provider_names = ["profile", "memory", "loneliness", "report"]
    reply_bundle = dict((turn_context or {}).get("reply_input_bundle", {}))
    intent_pipeline = dict(
        reply_bundle.get("intent_pipeline")
        or (turn_context or {}).get("intent_pipeline", {})
        or (turn_context or {}).get("analysis", {})
    )
    should_retrieve = bool(intent_pipeline.get("should_retrieve"))
    _ = should_retrieve, settings

    unique_names: list[str] = []
    for provider_name in active_provider_names:
        if provider_name not in unique_names:
            unique_names.append(provider_name)
    return unique_names


def create_chat_agent(
    configurable: Mapping[str, Any] | None = None,
    *,
    model=None,
):
    """创建用于自然对话、量表评测和推荐的单 Agent。"""

    settings = get_settings()
    user_id = _resolve_user_id(settings, configurable)
    thread_id = _resolve_thread_id(settings, configurable)
    turn_context = _resolve_turn_context(configurable)

    (
        profile,
        dynamic_profile,
        memory,
        latest_assessment,
        latest_recommendation,
    ) = _load_cached_context(
        user_id=user_id,
        turn_context=turn_context,
    )
    system_prompt = build_system_prompt(
        profile,
        dynamic_profile=dynamic_profile,
        memory=memory,
        latest_assessment=latest_assessment,
        latest_recommendation=latest_recommendation,
        turn_context=turn_context,
    )
    effective_model = model or build_chat_model(settings)
    providers = _build_providers(settings=settings)
    active_provider_names = _resolve_active_provider_names(
        settings=settings,
        turn_context=turn_context,
    )
    active_tools = []
    for provider_name in active_provider_names:
        provider = providers.get(provider_name)
        if provider is None:
            continue
        active_tools.extend(provider.get_tools())
    if not _model_supports_tools(effective_model):
        active_tools = []

    logger.info(
        "chat agent created: user_id={} thread_id={} providers={} turn_context_keys={}",
        user_id,
        thread_id,
        active_provider_names,
        sorted(turn_context.keys()) if turn_context else [],
    )

    return create_agent(
        model=effective_model,
        tools=active_tools,
        middleware=[_AgentResultScaffoldMiddleware()],
        system_prompt=system_prompt,
        state_schema=PsybotAgentState,
        name="psybot_chat",
    )
