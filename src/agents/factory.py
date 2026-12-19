"""Assemble the agent from its parts."""

from __future__ import annotations

from src.agents.stylist import TemplateStylist
from src.agents.supervisor import AgentConfig, AgentDeps, build_agent
from src.agents.tools import LocalGraphTool
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.embeddings import HashingEmbedder, HuggingFaceEmbedder
from src.knowledge_graph.retriever import GraphRetriever
from src.knowledge_graph.vector_index import RuleVectorIndex


def create_embedder(kind: str):
    return HashingEmbedder() if kind == "hashing" else HuggingFaceEmbedder()


def create_deps(*, embedder: str = "hf", stylist=None, config: AgentConfig | None = None):
    style_graph = build_graph()
    return AgentDeps(
        style_graph=style_graph,
        graph_tool=LocalGraphTool(GraphRetriever(style_graph)),
        vector_index=RuleVectorIndex(style_graph, create_embedder(embedder)),
        stylist=stylist or TemplateStylist(),
        config=config or AgentConfig(),
    )


def create_agent(*, embedder: str = "hf", stylist=None, **build_kwargs):
    return build_agent(create_deps(embedder=embedder, stylist=stylist), **build_kwargs)
