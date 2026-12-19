import copy

import pytest

from src.knowledge_graph.builder import GraphDataError, build_graph, load_graph_data
from src.knowledge_graph.schema import (
    CONTEXT_TYPES,
    EDGE_TYPES,
    FACT_RELATIONS,
    NODE_TYPES,
    node_id,
    split_node_id,
)


@pytest.fixture(scope="module")
def style_graph():
    return build_graph()


def test_every_node_and_edge_has_a_known_type(style_graph):
    graph = style_graph.graph
    assert {data["type"] for _, data in graph.nodes(data=True)} <= set(NODE_TYPES)
    assert {data["type"] for _, _, data in graph.edges(data=True)} <= set(EDGE_TYPES)


def test_no_orphan_rules(style_graph):
    graph = style_graph.graph
    for rule_id, rule in style_graph.rules.items():
        about = {
            target
            for _, target, data in graph.out_edges(node_id("Rule", rule_id), data=True)
            if data["type"] == "ABOUT"
        }
        assert about == set(rule.entities), rule_id
        fact_edges = graph.get_edge_data(rule.subject, rule.object)
        assert rule_id in fact_edges, rule_id


def test_every_rule_has_exactly_one_known_source(style_graph):
    graph = style_graph.graph
    for rule_id in style_graph.rules:
        targets = [
            target
            for _, target, data in graph.out_edges(node_id("Rule", rule_id), data=True)
            if data["type"] == "SUPPORTED_BY"
        ]
        assert len(targets) == 1, rule_id
        assert graph.nodes[targets[0]]["type"] == "Source"


def test_conditions_are_occasions_or_seasons(style_graph):
    for rule in style_graph.rules.values():
        for condition in rule.when:
            assert split_node_id(condition)[0] in CONTEXT_TYPES, rule.id


def test_relations_and_weights_are_valid(style_graph):
    for rule in style_graph.rules.values():
        assert rule.relation in FACT_RELATIONS
        assert 0.0 < rule.weight <= 1.0
        if rule.relation == "SUITS":
            assert split_node_id(rule.object)[0] in CONTEXT_TYPES, rule.id


def test_every_source_is_cited(style_graph):
    cited = {rule.source for rule in style_graph.rules.values()}
    assert cited == set(style_graph.sources)


def test_aliases_are_unique_across_entities(style_graph):
    seen: dict[str, str] = {}
    for entity in style_graph.entities.values():
        for alias in entity.aliases:
            assert alias not in seen, f"{alias!r} used by {seen.get(alias)} and {entity.id}"
            seen[alias] = entity.id


def test_unknown_entity_is_rejected():
    data = copy.deepcopy(load_graph_data())
    data["rules"][0]["object"] = "teal"
    with pytest.raises(GraphDataError, match="unknown entity 'teal'"):
        build_graph(data)


def test_unknown_source_is_rejected():
    data = copy.deepcopy(load_graph_data())
    data["rules"][0]["source"] = "blog"
    with pytest.raises(GraphDataError, match="unknown source"):
        build_graph(data)
