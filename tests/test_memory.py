import pytest
from langgraph.store.memory import InMemoryStore

from src.agents.memory import (
    Preferences,
    apply_preferences,
    load_preferences,
    open_store,
    parse_preferences,
    save_preferences,
)
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.retriever import EvidencePath


@pytest.fixture(scope="module")
def style_graph():
    return build_graph()


@pytest.mark.parametrize(
    ("text", "avoid", "prefer"),
    [
        ("I avoid yellow and orange.", ["Colour:yellow", "Colour:orange"], []),
        ("I love navy but I never wear black", ["Colour:black"], ["Colour:navy"]),
        ("I do not wear shorts to the office", ["Garment:shorts"], []),
        ("I hate pink, I like wearing grey", ["Colour:pink"], ["Colour:grey"]),
        ("What suits a wedding?", [], []),
    ],
)
def test_parse_preferences(style_graph, text, avoid, prefer):
    preferences, _ = parse_preferences(text, style_graph)
    assert preferences.avoid == avoid
    assert preferences.prefer == prefer


def test_statement_is_removed_from_the_request(style_graph):
    _, remaining = parse_preferences("I avoid yellow. What goes with navy for work?", style_graph)
    assert "yellow" not in remaining
    assert "navy for work" in remaining


def test_newer_statement_wins():
    merged = Preferences(avoid=["Colour:navy"]).merge(Preferences(prefer=["Colour:navy"]))
    assert merged.avoid == [] and merged.prefer == ["Colour:navy"]


def path(rule_id, relation, subject, obj, score=0.5):
    return EvidencePath(rule_id, relation, subject, obj, (subject, obj), 1, score, "none", "t",
                        "itten")


def test_apply_preferences_drops_positive_advice_on_avoided_entities():
    paths = [
        path("R20", "COMPLEMENTS", "Colour:yellow", "Colour:navy", 0.9),
        path("R21", "CLASHES_WITH", "Colour:yellow", "Colour:orange", 0.8),
        path("R01", "COMPLEMENTS", "Colour:navy", "Colour:white", 0.7),
        path("R02", "COMPLEMENTS", "Colour:navy", "Colour:grey", 0.6),
    ]
    kept, removed = apply_preferences(
        paths, Preferences(avoid=["Colour:yellow"], prefer=["Colour:grey"])
    )
    assert [p.rule_id for p in removed] == ["R20"]
    assert [p.rule_id for p in kept] == ["R02", "R21", "R01"]


def test_store_round_trip_in_memory():
    store = InMemoryStore()
    save_preferences(store, "ali", Preferences(avoid=["Colour:yellow"]))
    assert load_preferences(store, "ali").avoid == ["Colour:yellow"]
    assert not load_preferences(store, "someone-else")
    assert not load_preferences(None, "ali")


def test_sqlite_store_survives_reopening(tmp_path):
    location = tmp_path / "prefs.sqlite"
    save_preferences(open_store(location), "ali", Preferences(prefer=["Colour:navy"]))
    assert load_preferences(open_store(location), "ali").prefer == ["Colour:navy"]
