"""Build the styling knowledge graph from ``data/style_graph.json``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import networkx as nx

from src.config import DEFAULT_GRAPH_PATH
from src.knowledge_graph.schema import (
    ENTITY_TYPES,
    Entity,
    Rule,
    Source,
    node_id,
)


class GraphDataError(ValueError):
    """Raised when the rule file references an unknown entity or source."""


@dataclass
class StyleGraph:
    graph: nx.MultiDiGraph
    entities: dict[str, Entity]
    rules: dict[str, Rule]
    sources: dict[str, Source]

    def rule_entities(self, rule_id: str) -> tuple[str, str]:
        return self.rules[rule_id].entities

    def entities_of_type(self, entity_type: str) -> list[Entity]:
        return [e for e in self.entities.values() if e.type == entity_type]


def load_graph_data(path: Path | str = DEFAULT_GRAPH_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def build_graph(data: dict | None = None) -> StyleGraph:
    """Convert the rule file into a typed multigraph.

    Rule ``subject``/``object``/``when`` values use bare entity names; the builder
    resolves each to its typed node id and rejects unknown names.
    """
    data = data if data is not None else load_graph_data()
    graph = nx.MultiDiGraph()

    entities: dict[str, Entity] = {}
    by_name: dict[str, str] = {}
    for entity_type in ENTITY_TYPES:
        for name, aliases in data["entities"].get(entity_type, {}).items():
            if name in by_name:
                raise GraphDataError(f"Entity name {name!r} is used twice")
            entity = Entity(node_id(entity_type, name), entity_type, name, tuple(aliases))
            entities[entity.id] = entity
            by_name[name] = entity.id
            graph.add_node(entity.id, type=entity_type, name=name, label=entity.label)

    sources: dict[str, Source] = {}
    for raw in data["sources"]:
        source = Source(raw["id"], raw["title"], raw["kind"])
        sources[source.id] = source
        graph.add_node(node_id("Source", source.id), type="Source", name=source.id,
                       label=source.title)

    def resolve(name: str, rule_id: str) -> str:
        if name not in by_name:
            raise GraphDataError(f"Rule {rule_id} references unknown entity {name!r}")
        return by_name[name]

    rules: dict[str, Rule] = {}
    for raw in data["rules"]:
        rule_id = raw["id"]
        if rule_id in rules:
            raise GraphDataError(f"Rule id {rule_id} is used twice")
        if raw["source"] not in sources:
            raise GraphDataError(f"Rule {rule_id} cites unknown source {raw['source']!r}")
        rule = Rule(
            id=rule_id,
            relation=raw["relation"],
            subject=resolve(raw["subject"], rule_id),
            object=resolve(raw["object"], rule_id),
            when=tuple(resolve(name, rule_id) for name in raw["when"]),
            source=raw["source"],
            weight=float(raw["weight"]),
            text=raw["text"],
        )
        rules[rule_id] = rule

        rule_node = node_id("Rule", rule_id)
        graph.add_node(rule_node, type="Rule", name=rule_id, label=rule.text,
                       weight=rule.weight)
        graph.add_edge(rule.subject, rule.object, key=rule_id, type=rule.relation,
                       rule=rule_id)
        for entity in rule.entities:
            graph.add_edge(rule_node, entity, type="ABOUT")
        for condition in rule.when:
            graph.add_edge(rule_node, condition, type="APPLIES_WHEN")
        graph.add_edge(rule_node, node_id("Source", rule.source), type="SUPPORTED_BY")

    return StyleGraph(graph=graph, entities=entities, rules=rules, sources=sources)
