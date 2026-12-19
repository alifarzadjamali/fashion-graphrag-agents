from src.generation.response_builder import build_answer_text, build_refusal_text
from src.knowledge_graph.builder import build_graph
from src.schemas import Answer, Suggestion


def test_answer_lists_citations_and_sources():
    style_graph = build_graph()
    state = {"answer": Answer("1 suggestion.", [Suggestion("Pair navy with white.", ["R01"])],
                              "template")}

    text = build_answer_text(state, style_graph)

    assert "1. Pair navy with white. [R01]" in text
    assert "R01: Navy and white" in text
    assert "Itten" in text


def test_refusal_without_evidence_asks_for_entities():
    text = build_refusal_text({"evidence": []}, build_graph())
    assert "No styling rule" in text
