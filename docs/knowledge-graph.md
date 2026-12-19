# Styling knowledge graph

Produced by `uv run fashion-graph-export --entity navy` from `data/style_graph.json`.

The graph has 48 entities, 52 rules and 5 sources: 105 nodes and 238 edges in total. Rules: 26 complements, 11 clashes-with, 15 suits.

## Schema

Each rule is a node, so its condition and its source are edges that retrieval can follow.

```mermaid
flowchart LR
    R[Rule] -->|ABOUT| E[Colour / Garment / Pattern]
    R -->|APPLIES_WHEN| C[Occasion / Season]
    R -->|SUPPORTED_BY| S[Source]
    E -->|COMPLEMENTS / CLASHES_WITH| E
    E -->|SUITS| C
```

## Neighbourhood of `Colour:navy`

Solid arrow: complements. Dotted arrow: suits. Cross: clashes with. Labels give the rule id
and its condition. R04 and R05 disagree about navy with black; the agent refuses to
pick one when a request asks about exactly that pair in an evening setting.

```mermaid
flowchart LR
    Colour_beige["beige"]:::Colour
    Colour_black["black"]:::Colour
    Colour_camel["camel"]:::Colour
    Colour_grey["grey"]:::Colour
    Colour_navy["navy"]:::Colour
    Colour_white["white"]:::Colour
    Colour_yellow["yellow"]:::Colour
    Occasion_interview["interview"]:::Occasion
    Colour_navy -->|"R01 complements"| Colour_white
    Colour_navy -->|"R02 complements when business"| Colour_grey
    Colour_navy -->|"R03 complements when autumn/winter"| Colour_camel
    Colour_navy --x|"R04 clashes_with"| Colour_black
    Colour_navy -->|"R05 complements when evening/smart_casual"| Colour_black
    Colour_beige -->|"R11 complements"| Colour_navy
    Colour_yellow -->|"R20 complements when spring/summer"| Colour_navy
    Colour_navy -.->|"R25 suits"| Occasion_interview
    classDef Colour fill:#dbeafe,stroke:#1e3a8a
    classDef Garment fill:#fef3c7,stroke:#92400e
    classDef Pattern fill:#ede9fe,stroke:#5b21b6
    classDef Occasion fill:#dcfce7,stroke:#166534
    classDef Season fill:#fce7f3,stroke:#9d174d
```
