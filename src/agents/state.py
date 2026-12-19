"""Shared state of the supervisor graph."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from src.knowledge_graph.retriever import EvidencePath
from src.schemas import Answer, CriticReport


class AgentState(TypedDict, total=False):
    request: str
    user_id: str
    image_path: str | None

    items: list[str]
    context: list[str]
    image_colours: list[str]
    caption: str | None

    graph_evidence: list[EvidencePath] | None
    vector_evidence: list[EvidencePath] | None
    evidence: list[EvidencePath]

    answer: Answer | None
    critic: CriticReport | None

    next: str
    step_count: int
    status: str
    final: str
    trace: Annotated[list[str], operator.add]
