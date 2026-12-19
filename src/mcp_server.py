"""MCP server exposing the styling knowledge graph as tools.

Run over stdio with ``fashion-graph-mcp``. Any MCP client can launch it with that
command; the agent's graph_retriever worker is one such client.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from src.knowledge_graph.builder import StyleGraph, build_graph
from src.knowledge_graph.linking import link_entities, split_context
from src.knowledge_graph.retriever import GraphRetriever, condition_status
from src.knowledge_graph.schema import split_node_id

MAX_HOPS = 3
MAX_TOP_K = 30


def create_server(style_graph: StyleGraph | None = None) -> FastMCP:
    style_graph = style_graph or build_graph()
    retriever = GraphRetriever(style_graph)
    server = FastMCP(
        "fashion-graph",
        instructions=(
            "Query a styling knowledge graph of colours, garments, patterns, occasions and "
            "seasons. Entity ids look like 'Colour:navy' or 'Occasion:business'. Every "
            "returned path names the rule and the source it is based on."
        ),
    )

    @server.tool()
    def link_text(text: str) -> dict[str, list[str]]:
        """Find graph entities mentioned in free text, split into items and context."""
        items, context = split_context(link_entities(text, style_graph))
        return {"items": items, "context": context}

    @server.tool()
    def query_graph(
        items: list[str], context: list[str] | None = None, hops: int = 1, top_k: int = 6
    ) -> list[dict[str, Any]]:
        """Return scored evidence paths around the given entities (k-hop GraphRAG)."""
        hops = max(1, min(hops, MAX_HOPS))
        top_k = max(1, min(top_k, MAX_TOP_K))
        paths = retriever.retrieve(items, context or [], hops=hops, top_k=top_k)
        return [path.to_dict() for path in paths]

    @server.tool()
    def explain_rule(rule_id: str, context: list[str] | None = None) -> dict[str, Any]:
        """Show one rule with its source, conditions and whether they hold in a context."""
        rule = style_graph.rules.get(rule_id)
        if rule is None:
            raise ValueError(f"Unknown rule id {rule_id!r}")
        return {
            "rule_id": rule.id,
            "relation": rule.relation,
            "subject": rule.subject,
            "object": rule.object,
            "when": list(rule.when),
            "weight": rule.weight,
            "text": rule.text,
            "source": style_graph.sources[rule.source].title,
            "condition": condition_status(rule, context or []),
        }

    @server.tool()
    def list_entities(entity_type: str | None = None) -> list[str]:
        """List entity ids, optionally of one type (Colour, Garment, Pattern, Occasion, Season)."""
        return sorted(
            e.id
            for e in style_graph.entities.values()
            if entity_type is None or split_node_id(e.id)[0] == entity_type
        )

    return server


def main() -> None:
    create_server().run()


if __name__ == "__main__":
    main()
