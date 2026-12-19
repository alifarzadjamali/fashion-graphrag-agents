import pytest

from src.agents.claims import claim_problem
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.retriever import GraphRetriever
from src.schemas import Suggestion


@pytest.fixture(scope="module")
def setup():
    style_graph = build_graph()
    paths = GraphRetriever(style_graph).retrieve(
        ["Colour:navy", "Garment:blazer", "Garment:chinos"], ["Occasion:smart_casual"]
    )
    return style_graph, {p.rule_id: p for p in paths}


@pytest.mark.parametrize(
    ("text", "ids", "problem"),
    [
        ("Pair the navy blazer with white.", ["R01"], None),
        ("Wear the blazer with chinos.", [], "cites no rule"),
        ("Pair navy with white.", ["R99"], "not retrieved"),
        ("Pair it with something bright.", ["R01"], "mentions none"),
        ("Avoid loafers with chinos.", ["R39"], "advises against"),
    ],
)
def test_claim_checks(setup, text, ids, problem):
    style_graph, evidence = setup
    result = claim_problem(Suggestion(text, ids), evidence, style_graph)
    if problem is None:
        assert result is None
    else:
        assert problem in result


def test_positive_claim_citing_only_a_clash_is_unsupported():
    style_graph = build_graph()
    paths = GraphRetriever(style_graph).retrieve(["Colour:navy", "Colour:black"], [])
    evidence = {p.rule_id: p for p in paths}
    problem = claim_problem(Suggestion("Pair navy with black.", ["R04"]), evidence, style_graph)
    assert "advise against" in problem
    ok = claim_problem(Suggestion("Avoid navy with black.", ["R04"]), evidence, style_graph)
    assert ok is None
