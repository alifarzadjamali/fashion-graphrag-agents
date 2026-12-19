"""Tool interfaces the retriever workers call."""

from __future__ import annotations

from typing import Protocol

from src.knowledge_graph.retriever import EvidencePath, GraphRetriever


class GraphTool(Protocol):
    def query(
        self, items: list[str], context: list[str], hops: int, top_k: int
    ) -> list[EvidencePath]: ...


class LocalGraphTool:
    """Call the graph retriever in-process."""

    def __init__(self, retriever: GraphRetriever):
        self.retriever = retriever

    def query(
        self, items: list[str], context: list[str], hops: int, top_k: int
    ) -> list[EvidencePath]:
        return self.retriever.retrieve(items, context, hops=hops, top_k=top_k)
