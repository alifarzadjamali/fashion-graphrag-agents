import pytest

from src.agents.factory import create_embedder
from src.agents.stylist import TemplateStylist
from src.evaluation import (
    evaluate_agent,
    evaluate_retrieval,
    gold_rules,
    load_cases,
    score_retrieval,
)
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.vector_index import RuleVectorIndex


@pytest.fixture(scope="module")
def style_graph():
    return build_graph()


def test_cases_use_known_entities(style_graph):
    names = {e.name for e in style_graph.entities.values()}
    cases = load_cases()
    assert len({c["id"] for c in cases}) == len(cases) == 30
    for case in cases:
        assert set(case["items"]) | set(case["context"]) <= names, case["id"]


def test_gold_follows_items_and_conditions(style_graph):
    case = {"items": ["navy", "black"], "context": ["business"]}
    gold = gold_rules(case, style_graph)
    assert {"R01", "R02", "R04"} <= gold
    assert "R05" not in gold  # tonal rule needs evening or smart casual
    assert "R26" not in gold  # about business only, and the case has items


def test_gold_without_items_uses_context(style_graph):
    gold = gold_rules({"items": [], "context": ["wedding_guest"]}, style_graph)
    assert gold == {"R28", "R29", "R45"}


def test_score_retrieval():
    assert score_retrieval(["a", "b"], {"a", "c", "d"}, k=2) == {"precision": 0.5, "recall": 0.5}
    assert score_retrieval([], {"a"}, k=5) == {"precision": 0.0, "recall": 0.0}


def test_retrieval_and_agent_evaluations_run(style_graph):
    cases = load_cases()[:3]
    index = RuleVectorIndex(style_graph, create_embedder("hashing"))
    retrieval = evaluate_retrieval(style_graph, index, cases, k=5)
    assert set(retrieval["summary"]) == {"graph", "vector", "hybrid"}
    agent = evaluate_agent(style_graph, cases, TemplateStylist(), "hashing", modes=("graph",))
    assert agent["summary"]["graph"]["claims"] > 0
    assert len(agent["cases"]) == 3
