"""LangGraph Studio 入口测试。"""

from psybot.interfaces.langgraph_app import make_graph


def test_make_graph_returns_compiled_state_graph():
    """验证 LangGraph 入口会返回可供 Studio 加载的编译图对象。"""

    graph = make_graph({"configurable": {"user_id": "U009", "thread_id": "thread-009"}})
    graph_view = graph.get_graph()

    assert graph.name == "psybot_chat"
    assert "chat_turn" in graph_view.nodes


def test_make_graph_exposes_messages_schema():
    """验证 Studio 入口会暴露以 messages 为核心的输入模式。"""

    graph = make_graph()
    schema = graph.get_input_jsonschema()

    assert "messages" in schema["properties"]
