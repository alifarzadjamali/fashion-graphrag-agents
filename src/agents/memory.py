"""Long-term user preferences kept in a LangGraph store across sessions.

Statements such as "I avoid yellow" or "I love navy" are linked to graph
entities and saved under the namespace ``("preferences", <user_id>)``. A later
request from the same user, in any thread, loads them again. The text of the
statement is removed from the request before entity linking, so "I avoid
yellow" does not make yellow an item of the outfit.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from langgraph.store.base import BaseStore

from src.knowledge_graph.builder import StyleGraph
from src.knowledge_graph.linking import link_entities
from src.knowledge_graph.retriever import EvidencePath

NAMESPACE = "preferences"
KEY = "profile"

AVOID = r"avoid|don'?t wear|do not wear|never wear|dislike|hate|can'?t stand|no more"
PREFER = r"love|prefer|like wearing|always wear|favourite colour is|favorite color is"
# The statement's object runs until punctuation or a word that starts a new clause.
CLAUSE_BREAK = r"\b(?:but|so|because|for|to|i|what|which|how)\b"
STATEMENT = re.compile(
    rf"\bi\s+(?:(?P<avoid>{AVOID})|(?P<prefer>{PREFER}))\b"
    rf"(?P<span>(?:(?!{CLAUSE_BREAK})[^.;!?,])*)"
)


@dataclass
class Preferences:
    avoid: list[str] = field(default_factory=list)
    prefer: list[str] = field(default_factory=list)

    def merge(self, other: Preferences) -> Preferences:
        avoid = list(dict.fromkeys([*self.avoid, *other.avoid]))
        prefer = list(dict.fromkeys([*self.prefer, *other.prefer]))
        # A new statement wins over an old one about the same entity.
        avoid = [e for e in avoid if e not in other.prefer]
        prefer = [e for e in prefer if e not in other.avoid]
        return Preferences(avoid, prefer)

    def to_dict(self) -> dict[str, list[str]]:
        return {"avoid": self.avoid, "prefer": self.prefer}

    def __bool__(self) -> bool:
        return bool(self.avoid or self.prefer)


def parse_preferences(text: str, style_graph: StyleGraph) -> tuple[Preferences, str]:
    """Return the preferences stated in ``text`` and the text without those statements."""
    found = Preferences()
    remaining = text
    for match in STATEMENT.finditer(text.lower()):
        span = match.group("span")
        entities = link_entities(span, style_graph)
        target = found.avoid if match.group("avoid") else found.prefer
        target.extend(e for e in entities if e not in target)
        start, stop = match.start(), match.end()
        remaining = remaining[:start] + " " * (stop - start) + remaining[stop:]
    return found, " ".join(remaining.split())


def load_preferences(store: BaseStore | None, user_id: str) -> Preferences:
    if store is None:
        return Preferences()
    item = store.get((NAMESPACE, user_id), KEY)
    if item is None:
        return Preferences()
    return Preferences(list(item.value.get("avoid", [])), list(item.value.get("prefer", [])))


def save_preferences(store: BaseStore | None, user_id: str, preferences: Preferences) -> None:
    if store is not None:
        store.put((NAMESPACE, user_id), KEY, preferences.to_dict())


def apply_preferences(
    paths: list[EvidencePath], preferences: Preferences
) -> tuple[list[EvidencePath], list[EvidencePath]]:
    """Drop positive advice that involves an avoided entity; rank preferred ones first.

    "Avoid X with Y" advice is kept even when X is avoided: it still holds.
    """
    avoided = set(preferences.avoid)
    kept, removed = [], []
    for path in paths:
        touches_avoided = bool({path.subject, path.object} & avoided)
        if touches_avoided and path.relation != "CLASHES_WITH":
            removed.append(path)
        else:
            kept.append(path)
    preferred = set(preferences.prefer)
    kept.sort(key=lambda p: (not ({p.subject, p.object} & preferred), -p.score, p.rule_id))
    return kept, removed


def open_store(path: str | Path):
    """A SQLite-backed store that keeps preferences between processes."""
    from langgraph.store.sqlite import SqliteStore

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(connection)
    store.setup()
    return store
