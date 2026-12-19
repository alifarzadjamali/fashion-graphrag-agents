"""Hybrid retrieval: merge graph evidence paths and vector hits by rule id.

Scoring rule:

    hybrid = ALPHA * graph_score + (1 - ALPHA) * vector_score / max_vector_score

* A rule found by only one retriever gets 0 for the other term.
* Vector scores are divided by the best vector score of the query, so both terms
  are on a 0..1 scale. Graph scores already are.
* Vector hits are passed through the same occasion/season condition check as
  graph paths; a hit whose condition the request violates is dropped. This is
  where the graph corrects the fuzzy matcher.
"""

from __future__ import annotations

from dataclasses import replace

from src.knowledge_graph.retriever import EvidencePath, GraphRetriever, condition_status
from src.knowledge_graph.vector_index import RuleVectorIndex

ALPHA = 0.6


class HybridRetriever:
    def __init__(self, graph: GraphRetriever, vectors: RuleVectorIndex, alpha: float = ALPHA):
        self.graph = graph
        self.vectors = vectors
        self.alpha = alpha

    def retrieve(
        self,
        query: str,
        items: list[str],
        context: list[str] | None = None,
        *,
        hops: int = 1,
        top_k: int = 8,
    ) -> list[EvidencePath]:
        context = list(context or [])
        graph_paths = self.graph.retrieve(items, context, hops=hops, top_k=top_k * 2)
        vector_paths = filter_by_context(
            self.vectors.retrieve(query, top_k=top_k * 2), self.graph.style_graph, context
        )
        return merge(graph_paths, vector_paths, alpha=self.alpha, top_k=top_k)


def filter_by_context(paths: list[EvidencePath], style_graph, context: list[str]):
    kept = []
    for path in paths:
        status = condition_status(style_graph.rules[path.rule_id], context)
        if status != "violated":
            kept.append(replace(path, condition=status))
    return kept


def merge(
    graph_paths: list[EvidencePath],
    vector_paths: list[EvidencePath],
    *,
    alpha: float = ALPHA,
    top_k: int = 8,
) -> list[EvidencePath]:
    best_vector = max((p.score for p in vector_paths), default=0.0) or 1.0
    graph_by_id = {p.rule_id: p for p in graph_paths}
    vector_by_id = {p.rule_id: p for p in vector_paths}

    merged = []
    for rule_id in graph_by_id.keys() | vector_by_id.keys():
        graph_path = graph_by_id.get(rule_id)
        vector_path = vector_by_id.get(rule_id)
        graph_score = graph_path.score if graph_path else 0.0
        vector_score = vector_path.score / best_vector if vector_path else 0.0
        base = graph_path or vector_path
        label = "both" if graph_path and vector_path else base.retriever
        score = alpha * graph_score + (1 - alpha) * vector_score
        merged.append(replace(base, score=round(score, 4), retriever=label))
    merged.sort(key=lambda p: (-p.score, p.rule_id))
    return merged[:top_k]
