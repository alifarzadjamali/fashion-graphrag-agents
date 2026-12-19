import pytest

from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.embeddings import HashingEmbedder
from src.knowledge_graph.vector_index import RuleVectorIndex, rule_document


@pytest.fixture(scope="module")
def style_graph():
    return build_graph()


@pytest.fixture(scope="module")
def index(style_graph):
    return RuleVectorIndex(style_graph, HashingEmbedder())


def test_rule_document_includes_entities_and_conditions(style_graph):
    document = rule_document(style_graph.rules["R09"])
    assert document.startswith("grey goes well with light blue.")
    assert "When: business, interview." in document


def test_every_rule_is_indexed(index, style_graph):
    assert index.client.count("style_rules").count == len(style_graph.rules)


def test_query_returns_vector_evidence_with_rule_ids(index):
    paths = index.retrieve("guests avoid white at a wedding", top_k=3)
    assert paths[0].rule_id == "R28"
    assert all(p.retriever == "vector" and p.condition == "unchecked" for p in paths)
    assert [p.score for p in paths] == sorted((p.score for p in paths), reverse=True)


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder(64)
    first, second = embedder.embed(["navy blazer", "navy blazer"])
    assert first == second
    assert abs(sum(v * v for v in first) - 1.0) < 1e-9


def test_index_can_persist_to_disk(style_graph, tmp_path):
    location = str(tmp_path / "qdrant")
    index = RuleVectorIndex(style_graph, HashingEmbedder(), location=location)
    assert index.retrieve("olive", top_k=1)
    index.client.close()
