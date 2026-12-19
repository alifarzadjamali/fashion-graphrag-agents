"""LangGraph supervisor that decides which worker runs next.

Every worker returns to the supervisor. The supervisor reads the decision
variables in the state and picks the next worker with ``route``, a plain
function, so each routing decision can be tested without running the workers.

    START -> intake -> remember -> supervisor -> {vision, graph_retriever, vector_retriever,
                                      stylist, critic, finish, refuse}
    every worker -> supervisor;  finish, refuse -> END

Decision variables
------------------
evidence_strength  mean score of the top three evidence paths (missing = 0)
conflicts_found    rule pairs where one rule says "complements", another "clashes"
critic_verdict     accept | more_evidence | revise
step_count         supervisor turns so far; ``max_steps`` stops any loop
evidence_retries   times the critic sent work back for more evidence
revisions          times the critic sent the draft back to the stylist
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore

from src.agents.claims import claim_problem
from src.agents.memory import (
    Preferences,
    apply_preferences,
    load_preferences,
    parse_preferences,
    save_preferences,
)
from src.agents.state import AgentState
from src.agents.stylist import Stylist
from src.agents.tools import GraphTool
from src.agents.visual_agent import VisualAgent
from src.generation.response_builder import build_answer_text, build_refusal_text
from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.hybrid import filter_by_context, merge
from src.knowledge_graph.linking import link_entities, split_context
from src.knowledge_graph.retriever import Conflict, EvidencePath, find_conflicts
from src.knowledge_graph.vector_index import RuleVectorIndex
from src.schemas import CriticReport
from src.utils.color_naming import simple_color_name
from src.utils.image_io import load_image

WORKERS = ("vision", "graph_retriever", "vector_retriever", "stylist", "critic")


@dataclass
class AgentConfig:
    top_k: int = 6
    hops: int = 1
    min_strength: float = 0.45
    max_evidence_retries: int = 2
    max_revisions: int = 1
    max_steps: int = 16
    # adaptive: the supervisor calls the vector retriever only when graph evidence is weak.
    # graph / vector / hybrid: fixed retrieval, used to compare the retrievers.
    retrieval: str = "adaptive"


@dataclass
class AgentDeps:
    style_graph: StyleGraph
    graph_tool: GraphTool
    vector_index: RuleVectorIndex
    stylist: Stylist
    visual_agent: VisualAgent = field(default_factory=VisualAgent)
    config: AgentConfig = field(default_factory=AgentConfig)


def evidence_strength(paths: list[EvidencePath]) -> float:
    top = sorted((p.score for p in paths), reverse=True)[:3]
    return round(sum(top) / 3, 4)


def blocking_conflicts(conflicts: list[Conflict], items: list[str]) -> list[Conflict]:
    """Conflicts about a pair the user asked about; those cannot be answered."""
    asked = set(items)
    return [c for c in conflicts if set(c.pair) <= asked]


def route(state: AgentState, config: AgentConfig) -> str:
    if state.get("step_count", 0) >= config.max_steps:
        return "refuse"
    if state.get("image_path") and "image_colours" not in state:
        return "vision"
    if state.get("graph_evidence") is None:
        return "graph_retriever"
    weak = state.get("evidence_strength", 0.0) < config.min_strength
    wants_vector = {
        "adaptive": weak or not state.get("items"),
        "graph": False,
        "vector": True,
        "hybrid": True,
    }[config.retrieval]
    if state.get("vector_evidence") is None and wants_vector:
        return "vector_retriever"
    if blocking_conflicts(state.get("conflicts", []), state.get("items", [])):
        return "refuse"
    if not state.get("evidence"):
        return "refuse"
    if state.get("answer") is None:
        return "stylist"
    critic = state.get("critic")
    if critic is None:
        return "critic"
    if critic.verdict == "accept":
        return "finish"
    if critic.verdict == "revise":
        if state.get("revisions", 0) < config.max_revisions:
            return "stylist"
        # Out of revisions: keep the supported claims if there are any.
        return "finish" if critic.supported_claim_rate > 0 else "refuse"
    if critic.verdict == "more_evidence":
        if not state.get("items") and not state.get("context"):
            return "refuse"  # nothing to expand from: more hops cannot help
        if config.retrieval == "vector":
            return "finish"  # no graph to widen
        if state.get("evidence_retries", 0) < config.max_evidence_retries:
            return "graph_retriever"
        return "finish"
    return "refuse"


def build_agent(deps: AgentDeps, *, checkpointer=None, store=None):
    style_graph = deps.style_graph
    config = deps.config

    def intake(state: AgentState) -> dict:
        stated, remaining = parse_preferences(state["request"], style_graph)
        items, context = split_context(link_entities(remaining, style_graph))
        return {
            "new_preferences": stated.to_dict(),
            "items": items,
            "context": context,
            "graph_evidence": [] if config.retrieval == "vector" else None,
            "vector_evidence": None,
            "evidence": [],
            "evidence_strength": 0.0,
            "conflicts": [],
            "answer": None,
            "critic": None,
            "critic_verdict": None,
            "feedback": None,
            "hops": config.hops,
            "step_count": 0,
            "evidence_retries": 0,
            "revisions": 0,
            "status": "running",
            "trace": [f"intake: linked items={items} context={context}"],
        }

    def remember(state: AgentState, *, store: BaseStore) -> dict:
        user_id = state.get("user_id", "default")
        stored = load_preferences(store, user_id)
        stated = Preferences(**state["new_preferences"])
        preferences = stored.merge(stated)
        if stated:
            save_preferences(store, user_id, preferences)
        note = "saved" if stated and store is not None else "loaded"
        return {
            "preferences": preferences.to_dict(),
            "trace": [f"memory: {note} preferences {preferences.to_dict()} for {user_id}"],
        }

    def supervisor(state: AgentState) -> dict:
        decision = route(state, config)
        update: dict = {"next": decision, "step_count": state.get("step_count", 0) + 1}
        verdict = state["critic"].verdict if state.get("critic") else None
        note = ""
        if decision == "graph_retriever" and verdict == "more_evidence":
            update |= {
                "hops": state["hops"] + 1,
                "evidence_retries": state["evidence_retries"] + 1,
                "graph_evidence": None,
                "answer": None,
                "critic": None,
            }
            note = f" (retry {update['evidence_retries']}, hops={update['hops']})"
        elif decision == "stylist" and verdict == "revise":
            update |= {
                "revisions": state["revisions"] + 1,
                "feedback": state["critic"].feedback,
                "answer": None,
                "critic": None,
            }
            note = f" (revision {update['revisions']})"
        update["trace"] = [
            f"supervisor: next={decision}{note} "
            f"[strength={state.get('evidence_strength', 0.0):.2f} "
            f"conflicts={len(state.get('conflicts', []))} verdict={verdict} "
            f"step={update['step_count']}]"
        ]
        return update

    def with_evidence(paths: list[EvidencePath], items: list[str]) -> dict:
        conflicts = find_conflicts(paths)
        blocking = blocking_conflicts(conflicts, items)
        if conflicts and not blocking:
            # The user did not ask about these pairs: drop both sides instead of refusing.
            dropped = {r for c in conflicts for r in (c.supporting, c.opposing)}
            paths = [p for p in paths if p.rule_id not in dropped]
            conflicts = []
        return {
            "evidence": paths,
            "evidence_strength": evidence_strength(paths),
            "conflicts": conflicts,
        }

    def vision(state: AgentState) -> dict:
        analysis = deps.visual_agent.analyze(
            load_image(state["image_path"]), image_path=state["image_path"]
        )
        colours = list(dict.fromkeys(f"Colour:{simple_color_name(c)}" for c in analysis.palette))
        items = list(state.get("items", []))
        has_colour = any(item.startswith("Colour:") for item in items)
        if not has_colour:
            items += [c for c in colours if c not in items]
        return {
            "image_colours": colours,
            "caption": analysis.caption,
            "items": items,
            "trace": [
                f"vision: palette={analysis.palette} colours={colours}"
                + ("" if not has_colour else " (request colours kept)")
            ],
        }

    def graph_retriever(state: AgentState) -> dict:
        hops = state.get("hops", config.hops)
        paths = deps.graph_tool.query(
            state.get("items", []), state.get("context", []), hops, config.top_k
        )
        # On a retry the vector hits are kept and merged again with the wider graph search.
        vector_hits = state.get("vector_evidence")
        merged = paths if vector_hits is None else merge(paths, vector_hits, top_k=config.top_k)
        update = with_evidence(merged, state.get("items", []))
        update |= {
            "graph_evidence": paths,
            "trace": [
                f"graph_retriever: hops={hops} paths={[p.rule_id for p in paths]} "
                f"strength={update['evidence_strength']:.2f}"
            ],
        }
        return update

    def vector_retriever(state: AgentState) -> dict:
        query = " ".join([state["request"], *state.get("image_colours", [])])
        hits = deps.vector_index.retrieve(query, top_k=config.top_k)
        if config.retrieval != "vector":
            hits = filter_by_context(hits, style_graph, state.get("context", []))
        merged = merge(state.get("graph_evidence") or [], hits, top_k=config.top_k)
        update = with_evidence(merged, state.get("items", []))
        update |= {
            "vector_evidence": hits,
            "trace": [
                f"vector_retriever: hits={[p.rule_id for p in hits]} "
                f"strength={update['evidence_strength']:.2f}"
            ],
        }
        return update

    def stylist(state: AgentState) -> dict:
        feedback = state.get("feedback")
        preferences = Preferences(**state.get("preferences", {}))
        usable, left_out = apply_preferences(state["evidence"], preferences)
        answer = deps.stylist.write(state["request"], usable, feedback)
        note = f"; left out {[p.rule_id for p in left_out]} (preferences)" if left_out else ""
        return {
            "answer": answer,
            "usable_evidence": usable,
            "left_out": left_out,
            "trace": [
                f"stylist ({answer.stylist}): {len(answer.suggestions)} suggestion(s){note}"
            ],
        }

    def critic(state: AgentState) -> dict:
        report = review(state, config, style_graph)
        return {
            "critic": report,
            "critic_verdict": report.verdict,
            "trace": [
                f"critic: verdict={report.verdict} "
                f"supported_claim_rate={report.supported_claim_rate:.2f}; {report.feedback}"
            ],
        }

    def finish(state: AgentState) -> dict:
        answer = state["answer"]
        dropped = set(state["critic"].unsupported) if state.get("critic") else set()
        if dropped:
            kept = [s for s in answer.suggestions if s.text not in dropped]
            answer = replace(answer, suggestions=kept)
        final_state = {**state, "answer": answer, "dropped_claims": len(dropped)}
        return {
            "status": "answered",
            "draft_answer": state["answer"],
            "answer": answer,
            "final": build_answer_text(final_state, style_graph),
            "trace": [f"finish: answer returned ({len(dropped)} unsupported claim(s) removed)"],
        }

    def refuse(state: AgentState) -> dict:
        return {
            "status": "refused",
            "final": build_refusal_text(state, style_graph, config),
            "trace": ["refuse: explained why no answer is given"],
        }

    builder = StateGraph(AgentState)
    builder.add_node("intake", intake)
    builder.add_node("supervisor", supervisor)
    for name, node in {
        "vision": vision,
        "graph_retriever": graph_retriever,
        "vector_retriever": vector_retriever,
        "stylist": stylist,
        "critic": critic,
        "finish": finish,
        "refuse": refuse,
    }.items():
        builder.add_node(name, node)
    builder.add_edge(START, "intake")
    builder.add_node("remember", remember)
    builder.add_edge("intake", "remember")
    builder.add_edge("remember", "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        lambda state: state["next"],
        {name: name for name in (*WORKERS, "finish", "refuse")},
    )
    for name in WORKERS:
        builder.add_edge(name, "supervisor")
    builder.add_edge("finish", END)
    builder.add_edge("refuse", END)
    return builder.compile(checkpointer=checkpointer, store=store)


def review(state: AgentState, config: AgentConfig, style_graph: StyleGraph) -> CriticReport:
    """Check every claim against its cited rules, then the strength of the evidence."""
    answer = state["answer"]
    usable = state.get("usable_evidence", state.get("evidence", []))
    known = {path.rule_id: path for path in usable}
    problems, unsupported = [], []
    for suggestion in answer.suggestions:
        problem = claim_problem(suggestion, known, style_graph)
        if problem:
            problems.append(f"'{suggestion.text}' {problem}")
            unsupported.append(suggestion.text)
    total = len(answer.suggestions)
    rate = (total - len(problems)) / total if total else 0.0
    if not total or problems:
        return CriticReport(
            "revise",
            rate,
            unsupported,
            f"{len(problems)} of {total} suggestion(s) unsupported: {'; '.join(problems)}. "
            f"Cite only {sorted(known)} and keep each claim's meaning the same as its rule.",
        )
    strength = state.get("evidence_strength", 0.0)
    if strength < config.min_strength:
        return CriticReport(
            "more_evidence",
            rate,
            [],
            f"Evidence strength {strength:.2f} is below {config.min_strength:.2f}.",
        )
    return CriticReport("accept", rate, [], "Every suggestion cites retrieved evidence.")


def run_agent(agent, request: str, *, image_path: str | None = None, user_id: str = "default",
              thread_id: str | None = None) -> AgentState:
    config = {"configurable": {"thread_id": thread_id or user_id}, "recursion_limit": 60}
    return agent.invoke(
        {"request": request, "image_path": image_path, "user_id": user_id}, config=config
    )
