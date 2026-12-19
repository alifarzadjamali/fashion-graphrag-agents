"""GraphRAG retrieval: seed entities -> k-hop expansion -> scored evidence paths.

Scoring rule for a fact edge reached at hop ``h`` (1 = it touches a seed):

    score = weight * DECAY ** (h - 1) * anchor * condition_factor

* ``anchor`` is 1.0 when both ends of the edge are seeds, 0.6 when one is, and
  1.0 beyond the first hop (the decay already penalises distance).
* ``condition_factor`` is 1.0 when the rule's occasion/season condition is met
  or the rule has none, 0.7 when the request does not say (unknown), and the
  path is dropped when the request names a different occasion or season of the
  constrained type (violated). A rule whose object is itself an occasion or
  season ("navy SUITS interview") is treated as conditioned on that object.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import networkx as nx

from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.schema import CONTEXT_TYPES, FACT_RELATIONS, Rule, split_node_id

DECAY = 0.5
ONE_SEED_ANCHOR = 0.6
UNKNOWN_CONDITION = 0.7


@dataclass(frozen=True)
class EvidencePath:
    rule_id: str
    relation: str
    subject: str
    object: str
    path: tuple[str, ...]
    hops: int
    score: float
    condition: str
    text: str
    source: str
    retriever: str = "graph"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def describe(self) -> str:
        chain = " -> ".join(split_node_id(node)[1] for node in self.path)
        return f"[{self.rule_id}] {chain}: {self.text}"


@dataclass(frozen=True)
class Conflict:
    pair: tuple[str, str]
    supporting: str
    opposing: str

    def describe(self, style_graph: StyleGraph) -> str:
        left, right = (split_node_id(node)[1].replace("_", " ") for node in self.pair)
        support = style_graph.rules[self.supporting]
        oppose = style_graph.rules[self.opposing]
        return (
            f"{left} with {right}: {self.supporting} ({support.source}) says they work, "
            f"{self.opposing} ({oppose.source}) says they clash."
        )


def condition_status(rule: Rule, context: list[str]) -> str:
    """Return ``none``, ``met``, ``unknown`` or ``violated`` for a rule's conditions."""
    conditions = set(rule.when)
    if split_node_id(rule.object)[0] in CONTEXT_TYPES:
        conditions.add(rule.object)
    if not conditions:
        return "none"
    if conditions & set(context):
        return "met"
    constrained = {split_node_id(c)[0] for c in conditions}
    given = {split_node_id(c)[0] for c in context}
    return "violated" if constrained & given else "unknown"


class GraphRetriever:
    def __init__(self, style_graph: StyleGraph):
        self.style_graph = style_graph
        self._facts = nx.Graph()
        self._facts.add_nodes_from(style_graph.entities)
        for u, v, data in style_graph.graph.edges(data=True):
            if data["type"] in FACT_RELATIONS:
                self._facts.add_edge(u, v)

    def retrieve(
        self,
        items: list[str],
        context: list[str] | None = None,
        *,
        hops: int = 1,
        top_k: int = 8,
    ) -> list[EvidencePath]:
        context = list(context or [])
        seeds = [s for s in dict.fromkeys([*items, *context]) if s in self.style_graph.entities]
        if not seeds:
            return []
        parents = self._bfs(seeds, max_depth=max(hops - 1, 0))

        paths: list[EvidencePath] = []
        for rule in self.style_graph.rules.values():
            reached = [n for n in rule.entities if n in parents]
            if not reached:
                continue
            start = min(reached, key=lambda n: parents[n][1])
            depth = parents[start][1]
            other = rule.object if start == rule.subject else rule.subject
            status = condition_status(rule, context)
            if status == "violated":
                continue
            hop = depth + 1
            if hop == 1:
                anchor = 1.0 if all(n in seeds for n in rule.entities) else ONE_SEED_ANCHOR
            else:
                anchor = 1.0
            factor = UNKNOWN_CONDITION if status == "unknown" else 1.0
            score = rule.weight * DECAY ** (hop - 1) * anchor * factor
            paths.append(
                EvidencePath(
                    rule_id=rule.id,
                    relation=rule.relation,
                    subject=rule.subject,
                    object=rule.object,
                    path=(*self._trace(parents, start), other),
                    hops=hop,
                    score=round(score, 4),
                    condition=status,
                    text=rule.text,
                    source=rule.source,
                )
            )
        paths.sort(key=lambda p: (-p.score, p.rule_id))
        return paths[:top_k]

    def _bfs(self, seeds: list[str], max_depth: int) -> dict[str, tuple[str | None, int]]:
        parents: dict[str, tuple[str | None, int]] = {seed: (None, 0) for seed in seeds}
        queue = deque(seeds)
        while queue:
            node = queue.popleft()
            depth = parents[node][1]
            if depth >= max_depth:
                continue
            for neighbour in sorted(self._facts.neighbors(node)):
                if neighbour not in parents:
                    parents[neighbour] = (node, depth + 1)
                    queue.append(neighbour)
        return parents

    @staticmethod
    def _trace(parents: dict[str, tuple[str | None, int]], node: str) -> tuple[str, ...]:
        chain = [node]
        while parents[chain[-1]][0] is not None:
            chain.append(parents[chain[-1]][0])
        return tuple(reversed(chain))


def find_conflicts(paths: list[EvidencePath]) -> list[Conflict]:
    """Pairs that one retrieved rule calls compatible and another calls a clash."""
    by_pair: dict[frozenset[str], dict[str, EvidencePath]] = {}
    for path in paths:
        if path.relation not in ("COMPLEMENTS", "CLASHES_WITH"):
            continue
        slot = by_pair.setdefault(frozenset((path.subject, path.object)), {})
        best = slot.get(path.relation)
        if best is None or path.score > best.score:
            slot[path.relation] = path
    conflicts = []
    for pair, relations in by_pair.items():
        if "COMPLEMENTS" in relations and "CLASHES_WITH" in relations:
            conflicts.append(
                Conflict(
                    pair=tuple(sorted(pair)),
                    supporting=relations["COMPLEMENTS"].rule_id,
                    opposing=relations["CLASHES_WITH"].rule_id,
                )
            )
    return sorted(conflicts, key=lambda c: c.pair)
