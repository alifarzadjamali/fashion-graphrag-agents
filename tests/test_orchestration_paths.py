"""End-to-end paths through the supervisor graph, with fake language models."""

import json

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.store.memory import InMemoryStore

from src.agents.factory import create_deps
from src.agents.stylist import LLMStylist
from src.agents.supervisor import AgentConfig, build_agent, run_agent


def workers(state):
    return [e.split("next=")[1].split()[0] for e in state["trace"] if e.startswith("supervisor:")]


def test_enough_evidence_answers_without_extra_retrieval(deps):
    state = run_agent(build_agent(deps), "Navy blazer with chinos for a smart casual lunch")

    assert state["status"] == "answered"
    assert workers(state) == ["graph_retriever", "stylist", "critic", "finish"]
    assert state["evidence_strength"] >= deps.config.min_strength
    assert state["evidence_retries"] == 0


def test_weak_evidence_triggers_a_wider_retry(deps):
    state = run_agent(build_agent(deps), "I want to look good at a party with my yellow scarf")

    assert state["evidence_retries"] >= 1
    assert state["hops"] == 1 + state["evidence_retries"]
    assert any("(retry 1, hops=2)" in event for event in state["trace"])
    assert state["status"] == "answered"


def test_retries_stop_at_the_budget():
    deps = create_deps(embedder="hashing", config=AgentConfig(min_strength=0.99))
    state = run_agent(build_agent(deps), "What goes with olive?")

    assert state["evidence_retries"] == deps.config.max_evidence_retries
    assert state["status"] == "answered"
    assert "Caveat: evidence stayed weak" in state["final"]


def test_conflicting_rules_lead_to_an_explained_refusal(deps):
    state = run_agent(build_agent(deps), "Can I wear navy with black to a dinner?")

    assert state["status"] == "refused"
    assert "R05" in state["final"] and "R04" in state["final"]
    assert "disagree" in state["final"]
    assert "stylist" not in workers(state)


def test_the_same_pair_in_a_business_context_is_answered(deps):
    state = run_agent(build_agent(deps), "Can I wear navy with black to the office?")

    assert state["status"] == "answered"
    assert "Avoid navy with black" in state["final"]


def test_request_without_graph_entities_is_refused(deps):
    state = run_agent(build_agent(deps), "something nice please")

    assert state["status"] == "refused"
    assert "names no colour" in state["final"]


def test_memory_is_applied_in_a_later_session(deps):
    agent = build_agent(deps, store=InMemoryStore())
    run_agent(agent, "I avoid yellow.", user_id="ali", thread_id="monday")
    state = run_agent(agent, "Ideas for navy in summer?", user_id="ali", thread_id="tuesday")

    assert state["preferences"]["avoid"] == ["Colour:yellow"]
    assert "R20" in {p.rule_id for p in state["left_out"]}
    assert "R20" not in state["final"].split("Left out")[0]
    other = run_agent(agent, "Ideas for navy in summer?", user_id="sam", thread_id="tuesday")
    assert other["preferences"]["avoid"] == []


def llm_stylist(*replies):
    responses = [json.dumps({"summary": "s", "suggestions": rows}) for rows in replies]
    return LLMStylist(FakeListChatModel(responses=responses), "fake")


def test_unsupported_llm_claim_is_sent_back_and_fixed():
    stylist = llm_stylist(
        [{"text": "Pair navy with yellow.", "rule_ids": ["R20"]}],
        [{"text": "Pair navy with white.", "rule_ids": ["R01"]}],
    )
    deps = create_deps(embedder="hashing", stylist=stylist)
    state = run_agent(build_agent(deps), "Navy blazer with chinos for a smart casual lunch")

    assert state["revisions"] == 1
    assert state["status"] == "answered"
    assert "Pair navy with white. [R01]" in state["final"]


def test_unsupported_claims_are_removed_when_revisions_run_out():
    bad = {"text": "Avoid loafers with chinos.", "rule_ids": ["R39"]}
    good = {"text": "Pair navy with white.", "rule_ids": ["R01"]}
    deps = create_deps(embedder="hashing", stylist=llm_stylist([good, bad], [good, bad]))
    state = run_agent(build_agent(deps), "Navy blazer with chinos for a smart casual lunch")

    assert state["status"] == "answered"
    assert [s.text for s in state["answer"].suggestions] == ["Pair navy with white."]
    assert "Removed 1 suggestion" in state["final"]


def test_step_budget_stops_the_graph():
    deps = create_deps(embedder="hashing", config=AgentConfig(max_steps=2))
    state = run_agent(build_agent(deps), "Navy blazer with chinos for a smart casual lunch")

    assert state["status"] == "refused"
    assert "Stopped after 2 supervisor steps" in state["final"]
