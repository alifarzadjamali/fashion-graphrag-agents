"""Shared state of the supervisor graph."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from src.knowledge_graph.retriever import Conflict, EvidencePath
from src.schemas import Answer, CriticReport


class AgentState(TypedDict, total=False):
    request: str
    user_id: str
    image_path: str | None

    items: list[str]
    context: list[str]
    image_colours: list[str]
    caption: str | None
    new_preferences: dict[str, list[str]]
    preferences: dict[str, list[str]]

    graph_evidence: list[EvidencePath] | None
    vector_evidence: list[EvidencePath] | None
    evidence: list[EvidencePath]
    evidence_strength: float
    conflicts: list[Conflict]
    hops: int

    usable_evidence: list[EvidencePath]
    left_out: list[EvidencePath]
    answer: Answer | None
    draft_answer: Answer | None
    critic: CriticReport | None
    critic_verdict: str | None
    feedback: str | None

    next: str
    step_count: int
    evidence_retries: int
    revisions: int
    status: str
    final: str
    trace: Annotated[list[str], operator.add]
