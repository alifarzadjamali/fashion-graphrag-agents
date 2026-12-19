"""Stylists turn evidence paths into suggestions that cite rule ids."""

from __future__ import annotations

from typing import Protocol

from src.knowledge_graph.retriever import EvidencePath
from src.knowledge_graph.schema import CONTEXT_TYPES, split_node_id
from src.schemas import Answer, Suggestion

MAX_SUGGESTIONS = 4


class Stylist(Protocol):
    name: str

    def write(
        self,
        request: str,
        evidence: list[EvidencePath],
        feedback: str | None = None,
    ) -> Answer: ...


def label(node: str) -> str:
    return split_node_id(node)[1].replace("_", " ")


class TemplateStylist:
    """Deterministic stylist: one sentence per evidence path, no language model."""

    name = "template"

    def write(
        self,
        request: str,
        evidence: list[EvidencePath],
        feedback: str | None = None,
    ) -> Answer:
        suggestions = [self._sentence(path) for path in evidence[:MAX_SUGGESTIONS]]
        summary = f"{len(suggestions)} suggestion(s) from the styling graph."
        return Answer(summary=summary, suggestions=suggestions, stylist=self.name)

    @staticmethod
    def _sentence(path: EvidencePath) -> Suggestion:
        subject, obj = label(path.subject), label(path.object)
        if path.relation == "COMPLEMENTS":
            text = f"Pair {subject} with {obj}. {path.text}"
        elif path.relation == "CLASHES_WITH" and split_node_id(path.object)[0] in CONTEXT_TYPES:
            text = f"Avoid {subject} for {obj}. {path.text}"
        elif path.relation == "CLASHES_WITH":
            text = f"Avoid {subject} with {obj}. {path.text}"
        else:
            text = f"{subject.capitalize()}: suited to {obj}. {path.text}"
        return Suggestion(text=text, rule_ids=[path.rule_id])
