"""自然对话工作流测试。"""

from psybot.workflows.chat_workflow import run_chat_turn


class _FakeGraph:
    """用于替代真实 LangGraph 包装图的测试桩。"""

    def invoke(self, payload, config=None):
        """模拟图调用结果。"""

        return {
            "messages": payload["messages"]
            + [{"role": "assistant", "content": "收到你的消息"}],
            "artifacts": {"ok": True},
            "state": {"phase": "chat"},
            "tool_trace": [],
        }


def test_run_chat_turn_calls_graph(monkeypatch):
    """验证工作流会调用包装图并返回增强结果。"""

    monkeypatch.setattr(
        "psybot.workflows.chat_workflow.make_graph",
        lambda: _FakeGraph(),
    )

    result = run_chat_turn("你好", user_id="U001", thread_id="thread-test")

    assert result["messages"][-1]["role"] == "assistant"
    assert result["messages"][-1]["content"] == "收到你的消息"
    assert result["artifacts"]["ok"] is True
    assert result["state"]["phase"] == "chat"
