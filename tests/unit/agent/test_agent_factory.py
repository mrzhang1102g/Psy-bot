"""Agent 工厂与工具选择测试。"""

from pathlib import Path

from langchain_core.language_models.fake_chat_models import ParrotFakeChatModel

from psybot.agents import create_chat_agent
from psybot.agents.agent_factory import _resolve_active_provider_names
from psybot.config import get_settings
from psybot.integrations.xhs import XhsService
from psybot.repositories import (
    ConversationRepository,
    DynamicProfileRepository,
    LonelinessRepository,
    MemoryRepository,
    RecommendationRepository,
    ReportRepository,
    UserProfileRepository,
)
from psybot.tools import ToolRegistry, ToolSelectionContext
from psybot.tools.profile_tools import ProfileToolProvider
from psybot.tools.report_tools import ReportToolProvider
from psybot.tools.xhs_tools import XhsToolProvider


def test_tool_registry_resolves_matching_providers(monkeypatch):
    """验证工具注册表会按上下文选择 Provider。"""

    profile_provider = ProfileToolProvider(
        UserProfileRepository(),
        DynamicProfileRepository("data/profiles/dynamic"),
    )
    report_provider = ReportToolProvider(
        UserProfileRepository(),
        LonelinessRepository("data/runtime/users"),
        ReportRepository("data/runtime/users"),
        DynamicProfileRepository("data/profiles/dynamic"),
    )
    xhs_service = XhsService(cookies_str="a1=test-cookie")
    monkeypatch.setattr(xhs_service, "is_available", lambda: (False, "missing node"))
    xhs_provider = XhsToolProvider(xhs_service)
    registry = ToolRegistry([profile_provider, report_provider, xhs_provider])

    resolved = registry.resolve(
        ToolSelectionContext(
            user_input="给我一份报告",
            user_id="U001",
            thread_id="thread-001",
            has_pending_assessment=False,
            has_latest_assessment=True,
            has_latest_report=False,
            recommendation_enabled=True,
            xhs_enabled=True,
        )
    )

    assert "profile" in resolved.providers
    assert "report" in resolved.providers
    assert "xhs" not in resolved.providers


def test_create_chat_agent_returns_compiled_graph(tmp_path, monkeypatch):
    """验证 Agent 工厂会返回可调用的图对象。"""

    static_profiles_dir = Path.cwd() / "data" / "profiles" / "static"
    get_settings.cache_clear()
    tmp_root = tmp_path / "data"
    monkeypatch.setenv("DATA_DIR", str(tmp_root))
    monkeypatch.setenv("STATIC_PROFILES_DIR", str(static_profiles_dir))
    monkeypatch.setenv("DYNAMIC_PROFILES_DIR", str(tmp_root / "profiles" / "dynamic"))
    monkeypatch.setenv("RUNTIME_USERS_DIR", str(tmp_root / "runtime" / "users"))
    monkeypatch.setenv("THREADS_DIR", str(tmp_root / "runtime" / "threads"))
    monkeypatch.setenv("LOG_DIR", str(tmp_root / "runtime" / "logs"))

    try:
        agent = create_chat_agent(
            {"user_id": "U001", "thread_id": "thread-unit"},
            model=ParrotFakeChatModel(),
        )

        result = agent.invoke(
            {"messages": [{"role": "user", "content": "你好"}]},
            config={"configurable": {"user_id": "U001", "thread_id": "thread-unit"}},
        )

        assert "messages" in result
        assert "artifacts" in result
        assert "state" in result
        assert "tool_trace" in result
    finally:
        get_settings.cache_clear()


def test_reply_agent_does_not_activate_xhs_or_recommendation_tools(monkeypatch):
    """验证回复阶段即使判断需要检索，也不会直接暴露 XHS/推荐工具。"""

    tmp_root = Path.cwd() / "data"
    get_settings.cache_clear()
    monkeypatch.setenv("DATA_DIR", str(tmp_root))
    try:
        settings = get_settings()

        provider_names = _resolve_active_provider_names(
            settings=settings,
            turn_context={
                "reply_input_bundle": {
                    "intent_pipeline": {
                        "should_retrieve": True,
                        "intent": "active_search",
                    }
                }
            },
        )

        assert "xhs" not in provider_names
        assert "recommendation" not in provider_names
    finally:
        get_settings.cache_clear()
