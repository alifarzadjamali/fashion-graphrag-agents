"""Assemble the agent from its parts."""

from __future__ import annotations

from src.agents.mcp_client import McpGraphTool, in_memory_sessions, stdio_sessions
from src.agents.stylist import TemplateStylist
from src.agents.supervisor import AgentConfig, AgentDeps, build_agent
from src.agents.tools import LocalGraphTool
from src.config import PROJECT_ROOT
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.embeddings import HashingEmbedder, HuggingFaceEmbedder
from src.knowledge_graph.retriever import GraphRetriever
from src.knowledge_graph.vector_index import RuleVectorIndex


def create_embedder(kind: str):
    return HashingEmbedder() if kind == "hashing" else HuggingFaceEmbedder()


def create_graph_tool(kind: str, style_graph):
    """``mcp``: MCP client, in-process server. ``mcp-stdio``: MCP client, server
    subprocess. ``local``: direct function call, no MCP."""
    if kind == "local":
        return LocalGraphTool(GraphRetriever(style_graph))
    if kind == "mcp-stdio":
        return McpGraphTool(stdio_sessions(cwd=str(PROJECT_ROOT)))
    from src.mcp_server import create_server

    return McpGraphTool(in_memory_sessions(create_server(style_graph)))


def create_deps(
    *,
    embedder: str = "hf",
    graph_tool: str = "mcp",
    stylist=None,
    config: AgentConfig | None = None,
):
    style_graph = build_graph()
    return AgentDeps(
        style_graph=style_graph,
        graph_tool=create_graph_tool(graph_tool, style_graph),
        vector_index=RuleVectorIndex(style_graph, create_embedder(embedder)),
        stylist=stylist or TemplateStylist(),
        config=config or AgentConfig(),
    )


def create_agent(
    *, embedder: str = "hf", graph_tool: str = "mcp", stylist=None, **build_kwargs
):
    deps = create_deps(embedder=embedder, graph_tool=graph_tool, stylist=stylist)
    return build_agent(deps, **build_kwargs)
