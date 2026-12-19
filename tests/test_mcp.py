import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from src.agents.mcp_client import McpGraphTool, in_memory_sessions, stdio_sessions
from src.agents.tools import LocalGraphTool
from src.config import PROJECT_ROOT
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.retriever import GraphRetriever
from src.mcp_server import create_server


@pytest.fixture(scope="module")
def style_graph():
    return build_graph()


@pytest.fixture(scope="module")
def server(style_graph):
    return create_server(style_graph)


def test_server_lists_its_tools(server):
    async def run():
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    assert sorted(anyio.run(run)) == ["explain_rule", "link_text", "list_entities", "query_graph"]


def test_mcp_tool_returns_the_same_paths_as_a_local_call(style_graph, server):
    remote = McpGraphTool(in_memory_sessions(server))
    local = LocalGraphTool(GraphRetriever(style_graph))
    args = (["Colour:navy", "Garment:blazer"], ["Occasion:smart_casual"], 2, 8)
    assert remote.query(*args) == local.query(*args)


def test_link_text_and_explain_rule(server):
    tool = McpGraphTool(in_memory_sessions(server))
    linked = tool.call("link_text", {"text": "a light blue dress shirt for summer"})
    assert linked == {"items": ["Colour:light_blue", "Garment:dress_shirt"],
                      "context": ["Season:summer"]}
    rule = tool.call("explain_rule", {"rule_id": "R05", "context": ["Occasion:business"]})
    assert rule["condition"] == "violated"
    assert "tonal" in rule["source"].lower()


def test_unknown_rule_is_a_tool_error(server):
    tool = McpGraphTool(in_memory_sessions(server))
    with pytest.raises(RuntimeError, match="Unknown rule id"):
        tool.call("explain_rule", {"rule_id": "R999"})


def test_arguments_are_clamped(server):
    tool = McpGraphTool(in_memory_sessions(server))
    assert len(tool.query(["Colour:navy"], [], hops=10, top_k=1000)) <= 30


def test_stdio_server_answers_a_query():
    tool = McpGraphTool(stdio_sessions(cwd=str(PROJECT_ROOT)))
    paths = tool.query(["Colour:olive"], [], 1, 3)
    assert [p.rule_id for p in paths] == ["R16", "R15"]
