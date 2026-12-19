"""Qdrant (local mode) index of rule texts for fuzzy, wording-based retrieval.

Each rule is indexed as one point whose payload carries the rule id, so vector
hits and graph paths can be merged by rule id. The indexed document is the rule
sentence plus its entity labels, which is what a reader of the rule file sees.
"""

from __future__ import annotations

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.embeddings import Embedder
from src.knowledge_graph.retriever import EvidencePath
from src.knowledge_graph.schema import Rule, split_node_id

COLLECTION = "style_rules"
RELATION_WORDS = {
    "COMPLEMENTS": "goes well with",
    "CLASHES_WITH": "clashes with",
    "SUITS": "suits",
}


def rule_document(rule: Rule) -> str:
    def label(node: str) -> str:
        return split_node_id(node)[1].replace("_", " ")

    head = f"{label(rule.subject)} {RELATION_WORDS[rule.relation]} {label(rule.object)}"
    when = f" When: {', '.join(label(c) for c in rule.when)}." if rule.when else ""
    return f"{head}.{when} {rule.text}"


class RuleVectorIndex:
    def __init__(self, style_graph: StyleGraph, embedder: Embedder, location: str = ":memory:"):
        self.style_graph = style_graph
        self.embedder = embedder
        self.client = QdrantClient(location=location) if location == ":memory:" else QdrantClient(
            path=location
        )
        self._build()

    def _build(self) -> None:
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=self.embedder.dimension, distance=Distance.COSINE),
        )
        rules = sorted(self.style_graph.rules.values(), key=lambda r: r.id)
        vectors = self.embedder.embed([rule_document(rule) for rule in rules])
        self.client.upsert(
            COLLECTION,
            points=[
                PointStruct(id=index, vector=vector, payload={"rule_id": rule.id})
                for index, (rule, vector) in enumerate(zip(rules, vectors, strict=True))
            ],
        )

    def retrieve(self, query: str, top_k: int = 8) -> list[EvidencePath]:
        [vector] = self.embedder.embed([query])
        hits = self.client.query_points(COLLECTION, query=vector, limit=top_k).points
        paths = []
        for hit in hits:
            rule = self.style_graph.rules[hit.payload["rule_id"]]
            paths.append(
                EvidencePath(
                    rule_id=rule.id,
                    relation=rule.relation,
                    subject=rule.subject,
                    object=rule.object,
                    path=(rule.subject, rule.object),
                    hops=0,
                    score=round(float(hit.score), 4),
                    condition="unchecked",
                    text=rule.text,
                    source=rule.source,
                    retriever="vector",
                )
            )
        return paths
