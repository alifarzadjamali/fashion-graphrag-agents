import pytest

from src.agents.supervisor import (
    AgentConfig,
    blocking_conflicts,
    build_agent,
    evidence_strength,
    route,
    run_agent,
)
from src.knowledge_graph.retriever import Conflict, EvidencePath
from src.schemas import Answer, CriticReport

CONFIG = AgentConfig()


def evidence(rule_id="R01", score=0.9):
    return EvidencePath(rule_id, "COMPLEMENTS", "Colour:navy", "Colour:white",
                        ("Colour:navy", "Colour:white"), 1, score, "none", "text", "itten")


def ready(**overrides):
    """State after strong graph retrieval, before the stylist."""
    state = {
        "items": ["Colour:navy"],
        "context": [],
        "image_colours": [],
        "graph_evidence": [evidence()],
        "vector_evidence": None,
        "evidence": [evidence()] * 3,
        "evidence_strength": 0.9,
        "conflicts": [],
        "answer": None,
        "critic": None,
        "step_count": 2,
        "evidence_retries": 0,
        "revisions": 0,
    }
    return state | overrides


def test_route_runs_vision_first_only_when_an_image_is_given():
    assert route({"image_path": "x.jpg", "graph_evidence": None}, CONFIG) == "vision"
    assert route({"image_path": None, "graph_evidence": None}, CONFIG) == "graph_retriever"


def test_strong_graph_evidence_skips_the_vector_retriever():
    assert route(ready(), CONFIG) == "stylist"


def test_weak_graph_evidence_calls_the_vector_retriever():
    assert route(ready(evidence_strength=0.2), CONFIG) == "vector_retriever"


def test_no_linked_entities_calls_the_vector_retriever():
    assert route(ready(items=[]), CONFIG) == "vector_retriever"


def test_critic_verdicts_route_to_finish_stylist_or_retrieval():
    drafted = ready(answer=Answer("s", [], "template"))
    assert route(drafted, CONFIG) == "critic"
    assert route(drafted | {"critic": CriticReport("accept", 1.0)}, CONFIG) == "finish"
    assert route(drafted | {"critic": CriticReport("revise", 0.5)}, CONFIG) == "stylist"
    more = drafted | {"critic": CriticReport("more_evidence", 1.0)}
    assert route(more, CONFIG) == "graph_retriever"


def test_budgets_stop_the_loops():
    drafted = ready(answer=Answer("s", [], "template"))
    revise = drafted | {"critic": CriticReport("revise", 0.5), "revisions": 1}
    assert route(revise, CONFIG) == "finish"  # keeps the supported half
    nothing = drafted | {"critic": CriticReport("revise", 0.0), "revisions": 1}
    assert route(nothing, CONFIG) == "refuse"
    more = drafted | {"critic": CriticReport("more_evidence", 1.0), "evidence_retries": 2}
    assert route(more, CONFIG) == "finish"
    assert route(ready(step_count=CONFIG.max_steps), CONFIG) == "refuse"


def test_more_evidence_without_entities_refuses():
    drafted = ready(items=[], vector_evidence=[], answer=Answer("s", [], "template"))
    assert route(drafted | {"critic": CriticReport("more_evidence", 1.0)}, CONFIG) == "refuse"


def test_conflict_on_the_asked_pair_refuses():
    conflict = Conflict(("Colour:black", "Colour:navy"), "R05", "R04")
    assert blocking_conflicts([conflict], ["Colour:navy"]) == []
    state = ready(items=["Colour:navy", "Colour:black"], conflicts=[conflict])
    assert route(state, CONFIG) == "refuse"


def test_evidence_strength_is_the_mean_of_the_top_three():
    paths = [evidence(score=s) for s in (0.9, 0.6, 0.3, 0.1)]
    assert evidence_strength(paths) == pytest.approx(0.6)
    assert evidence_strength(paths[:1]) == pytest.approx(0.3)


def test_text_request_runs_through_the_supervisor(deps):
    state = run_agent(build_agent(deps), "Navy blazer with chinos for a smart casual lunch")

    assert state["status"] == "answered"
    assert {"Colour:navy", "Garment:blazer", "Garment:chinos"} <= set(state["items"])
    assert "R34" in {p.rule_id for p in state["evidence"]}
    assert "[R" in state["final"] and "Evidence:" in state["final"]


def test_image_request_adds_measured_colours(deps):
    state = run_agent(
        build_agent(deps), "What goes with this?", image_path="data/sample_images/test.jpg"
    )

    assert state["image_colours"]
    assert set(state["image_colours"]) <= set(state["items"])
    assert any(event.startswith("vision:") for event in state["trace"])


def test_request_colours_take_precedence_over_image_colours(deps):
    state = run_agent(
        build_agent(deps), "Something with olive", image_path="data/sample_images/test.jpg"
    )

    assert state["items"] == ["Colour:olive"]


def test_fixed_retrieval_modes():
    weak = ready(evidence_strength=0.1)
    assert route(weak, AgentConfig(retrieval="graph")) == "stylist"
    assert route(ready(), AgentConfig(retrieval="hybrid")) == "vector_retriever"
    more = ready(
        vector_evidence=[], answer=Answer("s", [], "t"), critic=CriticReport("more_evidence", 1)
    )
    assert route(more, AgentConfig(retrieval="vector")) == "finish"


def test_vector_mode_skips_the_graph(deps):
    deps.config = AgentConfig(retrieval="vector")
    state = run_agent(build_agent(deps), "Navy blazer with chinos for a smart casual lunch")

    assert "graph_retriever" not in " ".join(state["trace"])
    assert all(p.retriever == "vector" for p in state["evidence"])
