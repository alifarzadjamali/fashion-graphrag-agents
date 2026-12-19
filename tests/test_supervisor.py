from src.agents.supervisor import build_agent, route, run_agent
from src.knowledge_graph.retriever import EvidencePath
from src.schemas import Answer, CriticReport


def evidence(rule_id="R01"):
    return EvidencePath(rule_id, "COMPLEMENTS", "Colour:navy", "Colour:white",
                        ("Colour:navy", "Colour:white"), 1, 0.9, "none", "text", "itten")


def test_route_runs_vision_first_only_when_an_image_is_given():
    assert route({"image_path": "x.jpg", "graph_evidence": None}) == "vision"
    assert route({"image_path": None, "graph_evidence": None}) == "graph_retriever"


def test_route_order_after_retrieval():
    state = {"image_colours": [], "graph_evidence": [evidence()], "vector_evidence": None}
    assert route(state) == "vector_retriever"
    state |= {"vector_evidence": [], "evidence": [evidence()], "answer": None}
    assert route(state) == "stylist"
    state["answer"] = Answer("s", [], "template")
    state["critic"] = None
    assert route(state) == "critic"
    state["critic"] = CriticReport("accept", 1.0)
    assert route(state) == "finish"


def test_route_refuses_without_evidence():
    state = {"graph_evidence": [], "vector_evidence": [], "evidence": []}
    assert route(state) == "refuse"


def test_text_request_runs_every_worker_through_the_supervisor(deps):
    agent = build_agent(deps)
    state = run_agent(agent, "Navy blazer with chinos for a smart casual lunch")

    assert state["status"] == "answered"
    assert {"Colour:navy", "Garment:blazer", "Garment:chinos"} <= set(state["items"])
    assert "R34" in {p.rule_id for p in state["evidence"]}
    workers = [e.split("next=")[1] for e in state["trace"] if e.startswith("supervisor:")]
    assert workers == ["graph_retriever", "vector_retriever", "stylist", "critic", "finish"]
    assert "[R" in state["final"] and "Evidence:" in state["final"]


def test_image_request_adds_measured_colours(deps):
    agent = build_agent(deps)
    state = run_agent(agent, "What goes with this?", image_path="data/sample_images/test.jpg")

    assert state["image_colours"]
    assert set(state["image_colours"]) <= set(state["items"])
    assert state["trace"][2].startswith("vision:")


def test_request_colours_take_precedence_over_image_colours(deps):
    agent = build_agent(deps)
    state = run_agent(agent, "Something with olive", image_path="data/sample_images/test.jpg")

    assert state["items"] == ["Colour:olive"]
