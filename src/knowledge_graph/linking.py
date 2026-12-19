"""Entity linking: map request text to graph entities through their aliases."""

from __future__ import annotations

import re

from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.schema import CONTEXT_TYPES


def link_entities(text: str, style_graph: StyleGraph) -> list[str]:
    """Return entity ids mentioned in ``text``, in order of first mention.

    Longer aliases are matched first and their characters are consumed, so
    "light blue" links to ``Colour:light_blue`` and not also to ``Colour:blue``.
    """
    lowered = f" {text.lower()} "
    aliases = sorted(
        (
            (alias, entity.id)
            for entity in style_graph.entities.values()
            for alias in entity.aliases
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    found: list[tuple[int, str]] = []
    for alias, entity_id in aliases:
        pattern = re.compile(rf"(?<![a-z]){re.escape(alias)}(?![a-z])")
        for match in pattern.finditer(lowered):
            found.append((match.start(), entity_id))
            start, end = match.span()
            lowered = lowered[:start] + " " * (end - start) + lowered[end:]
    ordered: list[str] = []
    for _, entity_id in sorted(found):
        if entity_id not in ordered:
            ordered.append(entity_id)
    return ordered


def split_context(entity_ids: list[str]) -> tuple[list[str], list[str]]:
    """Separate items (colours, garments, patterns) from context (occasion, season)."""
    items = [e for e in entity_ids if e.split(":", 1)[0] not in CONTEXT_TYPES]
    context = [e for e in entity_ids if e.split(":", 1)[0] in CONTEXT_TYPES]
    return items, context
