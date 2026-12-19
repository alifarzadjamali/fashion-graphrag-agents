"""Node and edge types of the styling knowledge graph.

Entity nodes are keyed ``"<Type>:<name>"`` (for example ``Colour:navy``). Each rule
is also a node, so a rule can carry its conditions and its source as edges:

    Colour:navy  -[COMPLEMENTS {rule: R01}]->  Colour:white      (the fact)
    Rule:R01     -[ABOUT]->                    Colour:navy        (what it is about)
    Rule:R01     -[APPLIES_WHEN]->             Occasion:business  (its condition)
    Rule:R01     -[SUPPORTED_BY]->             Source:itten       (its provenance)
"""

from __future__ import annotations

from dataclasses import dataclass, field

ENTITY_TYPES = ("Colour", "Garment", "Pattern", "Occasion", "Season")
NODE_TYPES = (*ENTITY_TYPES, "Rule", "Source")
CONTEXT_TYPES = ("Occasion", "Season")

FACT_RELATIONS = ("COMPLEMENTS", "CLASHES_WITH", "SUITS")
STRUCTURE_RELATIONS = ("ABOUT", "APPLIES_WHEN", "SUPPORTED_BY")
EDGE_TYPES = (*FACT_RELATIONS, *STRUCTURE_RELATIONS)


def node_id(node_type: str, name: str) -> str:
    return f"{node_type}:{name}"


def split_node_id(identifier: str) -> tuple[str, str]:
    node_type, _, name = identifier.partition(":")
    return node_type, name


@dataclass(frozen=True)
class Rule:
    id: str
    relation: str
    subject: str
    object: str
    when: tuple[str, ...]
    source: str
    weight: float
    text: str

    @property
    def entities(self) -> tuple[str, str]:
        return (self.subject, self.object)


@dataclass(frozen=True)
class Source:
    id: str
    title: str
    kind: str


@dataclass(frozen=True)
class Entity:
    id: str
    type: str
    name: str
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def label(self) -> str:
        return self.name.replace("_", " ")
