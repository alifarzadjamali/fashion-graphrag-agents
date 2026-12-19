"""Export the styling graph, or the neighbourhood of one entity, as Mermaid.

    uv run fashion-graph-export --entity navy --out docs/knowledge-graph.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.knowledge_graph.builder import StyleGraph, build_graph
from src.knowledge_graph.schema import split_node_id

EDGE_STYLE = {"COMPLEMENTS": "-->", "SUITS": "-.->", "CLASHES_WITH": "--x"}
CLASS_DEFS = {
    "Colour": "fill:#dbeafe,stroke:#1e3a8a",
    "Garment": "fill:#fef3c7,stroke:#92400e",
    "Pattern": "fill:#ede9fe,stroke:#5b21b6",
    "Occasion": "fill:#dcfce7,stroke:#166534",
    "Season": "fill:#fce7f3,stroke:#9d174d",
}


def mermaid_id(node: str) -> str:
    return node.replace(":", "_")


def to_mermaid(style_graph: StyleGraph, entity: str | None = None) -> str:
    """Fact edges labelled with rule ids; the whole graph, or one entity's neighbours."""
    rules = sorted(style_graph.rules.values(), key=lambda r: r.id)
    if entity is not None:
        rules = [r for r in rules if entity in r.entities]
    nodes = sorted({n for rule in rules for n in rule.entities})
    lines = ["flowchart LR"]
    for node in nodes:
        node_type, name = split_node_id(node)
        lines.append(f'    {mermaid_id(node)}["{name.replace("_", " ")}"]:::{node_type}')
    for rule in rules:
        arrow = EDGE_STYLE[rule.relation]
        when = f" when {'/'.join(split_node_id(c)[1] for c in rule.when)}" if rule.when else ""
        label = f"{rule.id} {rule.relation.lower()}{when}"
        lines.append(
            f'    {mermaid_id(rule.subject)} {arrow}|"{label}"| {mermaid_id(rule.object)}'
        )
    for node_type, style in CLASS_DEFS.items():
        lines.append(f"    classDef {node_type} {style}")
    return "\n".join(lines)


def schema_mermaid() -> str:
    return "\n".join(
        [
            "flowchart LR",
            "    R[Rule] -->|ABOUT| E[Colour / Garment / Pattern]",
            "    R -->|APPLIES_WHEN| C[Occasion / Season]",
            "    R -->|SUPPORTED_BY| S[Source]",
            "    E -->|COMPLEMENTS / CLASHES_WITH| E",
            "    E -->|SUITS| C",
        ]
    )


def write_document(style_graph: StyleGraph, entity: str, path: Path) -> None:
    entity_id = next(e.id for e in style_graph.entities.values() if e.name == entity)
    counts = {
        relation: sum(r.relation == relation for r in style_graph.rules.values())
        for relation in EDGE_STYLE
    }
    graph = style_graph.graph
    text = f"""# Styling knowledge graph

Produced by `uv run fashion-graph-export --entity {entity}` from `data/style_graph.json`.

The graph has {len(style_graph.entities)} entities, {len(style_graph.rules)} rules and \
{len(style_graph.sources)} sources: {graph.number_of_nodes()} nodes and \
{graph.number_of_edges()} edges in total. Rules: {counts["COMPLEMENTS"]} complements, \
{counts["CLASHES_WITH"]} clashes-with, {counts["SUITS"]} suits.

## Schema

Each rule is a node, so its condition and its source are edges that retrieval can follow.

```mermaid
{schema_mermaid()}
```

## Neighbourhood of `{entity_id}`

Solid arrow: complements. Dotted arrow: suits. Cross: clashes with. Labels give the rule id
and its condition. R04 and R05 disagree about navy with black; the agent refuses to
pick one when a request asks about exactly that pair in an evening setting.

```mermaid
{to_mermaid(style_graph, entity_id)}
```
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the styling graph as Mermaid.")
    parser.add_argument("--entity", default="navy")
    parser.add_argument("--out", type=Path, default=Path("docs/knowledge-graph.md"))
    args = parser.parse_args()
    write_document(build_graph(), args.entity, args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
