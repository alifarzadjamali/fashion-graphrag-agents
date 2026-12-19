import pytest

from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.linking import link_entities, split_context
from src.knowledge_graph.retriever import GraphRetriever, condition_status, find_conflicts


@pytest.fixture(scope="module")
def style_graph():
    return build_graph()


@pytest.fixture(scope="module")
def retriever(style_graph):
    return GraphRetriever(style_graph)


def test_linking_prefers_the_longest_alias(style_graph):
    assert link_entities("A light blue shirt", style_graph) == ["Colour:light_blue"]


def test_linking_keeps_mention_order_and_splits_context(style_graph):
    ids = link_entities("Navy blazer with jeans for the office in winter", style_graph)
    items, context = split_context(ids)
    assert items == ["Colour:navy", "Garment:blazer", "Garment:jeans"]
    assert context == ["Occasion:business", "Season:winter"]


def test_unknown_words_link_to_nothing(style_graph):
    assert link_entities("something nice please", style_graph) == []


def test_pair_rule_outranks_single_seed_rules(retriever):
    paths = retriever.retrieve(["Colour:navy", "Colour:black"], ["Occasion:business"])
    assert paths[0].rule_id == "R04"
    assert paths[0].hops == 1


def test_violated_conditions_are_dropped(retriever):
    paths = retriever.retrieve(["Colour:navy"], ["Occasion:business"])
    ids = {p.rule_id for p in paths}
    assert "R02" in ids
    assert "R25" not in ids  # navy SUITS interview, but the request is business
    assert "R05" not in ids  # tonal navy/black is for evening or smart casual


def test_condition_status_values(style_graph):
    rules = style_graph.rules
    assert condition_status(rules["R01"], []) == "none"
    assert condition_status(rules["R02"], ["Occasion:business"]) == "met"
    assert condition_status(rules["R02"], []) == "unknown"
    assert condition_status(rules["R02"], ["Season:winter"]) == "unknown"
    assert condition_status(rules["R02"], ["Occasion:casual"]) == "violated"


def test_two_hops_reach_further_with_decayed_scores(retriever):
    one = retriever.retrieve(["Colour:olive"], hops=1, top_k=50)
    two = retriever.retrieve(["Colour:olive"], hops=2, top_k=50)
    assert {p.rule_id for p in one} < {p.rule_id for p in two}
    far = [p for p in two if p.hops == 2]
    assert far and all(len(p.path) == 3 for p in far)
    assert max(p.score for p in far) < max(p.score for p in one)


def test_conflicting_rules_are_reported(style_graph, retriever):
    paths = retriever.retrieve(["Colour:navy", "Colour:black"], ["Occasion:evening"])
    conflicts = find_conflicts(paths)
    assert len(conflicts) == 1
    assert conflicts[0].supporting == "R05"
    assert conflicts[0].opposing == "R04"
    assert "clash" in conflicts[0].describe(style_graph)


def test_no_seeds_returns_nothing(retriever):
    assert retriever.retrieve([], []) == []
