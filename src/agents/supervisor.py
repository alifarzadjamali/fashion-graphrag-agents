"""LangGraph supervisor that decides which worker runs next.

Every worker returns to the supervisor. The supervisor reads the state and
picks the next worker with ``route``, a plain function, so each routing
decision can be tested without running the workers.

    START -> intake -> supervisor -> {vision, graph_retriever, vector_retriever,
                                      stylist, critic, finish, refuse}
    every worker -> supervisor;  finish, refuse -> END
"""

from __future__ import annotations

from dataclasses import dataclass, field

from langgraph.graph import END, START, StateGraph

from src.agents.state import AgentState
from src.agents.stylist import Stylist
from src.agents.tools import GraphTool
from src.agents.visual_agent import VisualAgent
from src.generation.response_builder import build_answer_text, build_refusal_text
from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.hybrid import filter_by_context, merge
from src.knowledge_graph.linking import link_entities, split_context
from src.knowledge_graph.vector_index import RuleVectorIndex
from src.schemas import CriticReport
from src.utils.color_naming import simple_color_name
from src.utils.image_io import load_image

WORKERS = ("vision", "graph_retriever", "vector_retriever", "stylist", "critic")


@dataclass
class AgentConfig:
    top_k: int = 6
    hops: int = 1


@dataclass
class AgentDeps:
    style_graph: StyleGraph
    graph_tool: GraphTool
    vector_index: RuleVectorIndex
    stylist: Stylist
    visual_agent: VisualAgent = field(default_factory=VisualAgent)
    config: AgentConfig = field(default_factory=AgentConfig)


def route(state: AgentState) -> str:
    if state.get("image_path") and "image_colours" not in state:
        return "vision"
    if state.get("graph_evidence") is None:
        return "graph_retriever"
    if state.get("vector_evidence") is None:
        return "vector_retriever"
    if not state.get("evidence"):
        return "refuse"
    if state.get("answer") is None:
        return "stylist"
    if state.get("critic") is None:
        return "critic"
    if state["critic"].verdict != "accept":
        return "refuse"
    return "finish"


def build_agent(deps: AgentDeps, *, checkpointer=None, store=None):
    style_graph = deps.style_graph
    config = deps.config

    def intake(state: AgentState) -> dict:
        items, context = split_context(link_entities(state["request"], style_graph))
        return {
            "items": items,
            "context": context,
            "graph_evidence": None,
            "vector_evidence": None,
            "evidence": [],
            "answer": None,
            "critic": None,
            "step_count": 0,
            "status": "running",
            "trace": [f"intake: linked items={items} context={context}"],
        }

    def supervisor(state: AgentState) -> dict:
        decision = route(state)
        return {
            "next": decision,
            "step_count": state.get("step_count", 0) + 1,
            "trace": [f"supervisor: next={decision}"],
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
        paths = deps.graph_tool.query(
            state.get("items", []), state.get("context", []), config.hops, config.top_k
        )
        return {
            "graph_evidence": paths,
            "evidence": paths,
            "trace": [f"graph_retriever: hops={config.hops} paths={[p.rule_id for p in paths]}"],
        }

    def vector_retriever(state: AgentState) -> dict:
        query = " ".join([state["request"], *state.get("image_colours", [])])
        hits = filter_by_context(
            deps.vector_index.retrieve(query, top_k=config.top_k),
            style_graph,
            state.get("context", []),
        )
        evidence = merge(state.get("graph_evidence") or [], hits, top_k=config.top_k)
        return {
            "vector_evidence": hits,
            "evidence": evidence,
            "trace": [f"vector_retriever: hits={[p.rule_id for p in hits]}"],
        }

    def stylist(state: AgentState) -> dict:
        answer = deps.stylist.write(state["request"], state["evidence"])
        return {
            "answer": answer,
            "trace": [f"stylist ({answer.stylist}): {len(answer.suggestions)} suggestion(s)"],
        }

    def critic(state: AgentState) -> dict:
        report = review(state)
        return {
            "critic": report,
            "trace": [
                f"critic: verdict={report.verdict} "
                f"supported_claim_rate={report.supported_claim_rate:.2f}"
            ],
        }

    def finish(state: AgentState) -> dict:
        return {
            "status": "answered",
            "final": build_answer_text(state, style_graph),
            "trace": ["finish: answer returned"],
        }

    def refuse(state: AgentState) -> dict:
        return {
            "status": "refused",
            "final": build_refusal_text(state, style_graph),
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
    builder.add_edge("intake", "supervisor")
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


def review(state: AgentState) -> CriticReport:
    """Check that every suggestion cites at least one retrieved rule."""
    answer = state["answer"]
    known = {path.rule_id for path in state.get("evidence", [])}
    unsupported = [
        s.text for s in answer.suggestions if not s.rule_ids or not set(s.rule_ids) <= known
    ]
    total = len(answer.suggestions)
    rate = (total - len(unsupported)) / total if total else 0.0
    if total and not unsupported:
        return CriticReport("accept", rate, [], "Every suggestion cites retrieved evidence.")
    return CriticReport(
        "reject", rate, unsupported, "Some suggestions cite rules that were not retrieved."
    )


def run_agent(agent, request: str, *, image_path: str | None = None, user_id: str = "default",
              thread_id: str | None = None) -> AgentState:
    config = {"configurable": {"thread_id": thread_id or user_id}, "recursion_limit": 50}
    return agent.invoke(
        {"request": request, "image_path": image_path, "user_id": user_id}, config=config
    )
