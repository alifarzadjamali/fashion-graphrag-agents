"""Check whether one stylist claim is supported by the rules it cites.

A claim is supported when
1. it cites at least one rule, and every cited rule was retrieved;
2. it mentions at least one entity of a cited rule (linked through the aliases);
3. its polarity matches: advice to avoid something must cite a CLASHES_WITH
   rule, and positive advice must cite a COMPLEMENTS or SUITS rule.
"""

from __future__ import annotations

import re

from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.linking import link_entities
from src.knowledge_graph.retriever import EvidencePath
from src.schemas import Suggestion

# Imperative "avoid" forms only; a bare "not" also appears in positive advice ("smart but
# not stiff").
NEGATIVE = re.compile(r"\b(avoid|don'?t|do not|never|clash\w*|skip|steer clear)\b", re.I)


def claim_problem(
    suggestion: Suggestion, evidence: dict[str, EvidencePath], style_graph: StyleGraph
) -> str | None:
    """Return why the claim is unsupported, or None when it is supported."""
    if not suggestion.rule_ids:
        return "cites no rule"
    missing = [r for r in suggestion.rule_ids if r not in evidence]
    if missing:
        return f"cites rules that were not retrieved: {missing}"
    cited = [evidence[r] for r in suggestion.rule_ids]
    rule_entities = {e for path in cited for e in (path.subject, path.object)}
    if not set(link_entities(suggestion.text, style_graph)) & rule_entities:
        return "mentions none of the cited rules' entities"
    negative = bool(NEGATIVE.search(suggestion.text))
    clashes = any(path.relation == "CLASHES_WITH" for path in cited)
    positives = any(path.relation != "CLASHES_WITH" for path in cited)
    if negative and not clashes:
        return "advises against something the cited rules recommend"
    if not negative and not positives:
        return "recommends something the cited rules advise against"
    return None
