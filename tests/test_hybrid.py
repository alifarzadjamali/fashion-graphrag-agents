import pytest

from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.embeddings import HashingEmbedder
from src.knowledge_graph.hybrid import HybridRetriever, merge
from src.knowledge_graph.retriever import EvidencePath, GraphRetriever
from src.knowledge_graph.vector_index import RuleVectorIndex


def path(rule_id: str, score: float, retriever: str) -> EvidencePath:
    return EvidencePath(rule_id, "COMPLEMENTS", "Colour:a", "Colour:b", ("Colour:a", "Colour:b"),
                        1, score, "none", "text", "itten", retriever)


def test_merge_applies_the_documented_formula():
    merged = merge(
        [path("R1", 0.9, "graph"), path("R2", 0.5, "graph")],
        [path("R2", 0.8, "vector"), path("R3", 0.4, "vector")],
        alpha=0.6,
    )
    scores = {p.rule_id: (p.score, p.retriever) for p in merged}
    assert scores["R1"] == (0.54, "graph")
    assert scores["R2"] == (0.7, "both")  # 0.6 * 0.5 + 0.4 * 0.8 / 0.8
    assert scores["R3"] == (0.2, "vector")
    assert [p.rule_id for p in merged] == ["R2", "R1", "R3"]


def test_merge_respects_top_k():
    graph = [path(f"R{i}", 0.1 * i, "graph") for i in range(1, 6)]
    assert len(merge(graph, [], top_k=3)) == 3


@pytest.fixture(scope="module")
def hybrid():
    style_graph = build_graph()
    return HybridRetriever(
        GraphRetriever(style_graph), RuleVectorIndex(style_graph, HashingEmbedder())
    )


def test_vector_hits_with_violated_conditions_are_dropped(hybrid):
    paths = hybrid.retrieve(
        "tonal dark styling navy black evening", ["Colour:navy"], ["Occasion:business"]
    )
    assert "R05" not in {p.rule_id for p in paths}


def test_hybrid_finds_rules_the_linker_missed(hybrid):
    # "couple" and "guests" are not aliases, so the graph gets no seeds.
    paths = hybrid.retrieve("guests should not compete with the couple", [], [])
    assert paths and paths[0].rule_id == "R28"
    assert paths[0].retriever == "vector"
