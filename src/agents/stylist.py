"""Stylists turn evidence paths into suggestions that cite rule ids."""

from __future__ import annotations

from typing import Protocol

from src.knowledge_graph.retriever import EvidencePath
from src.knowledge_graph.schema import CONTEXT_TYPES, split_node_id
from src.schemas import Answer, Suggestion

MAX_SUGGESTIONS = 4


class Stylist(Protocol):
    name: str

    def write(
        self,
        request: str,
        evidence: list[EvidencePath],
        feedback: str | None = None,
    ) -> Answer: ...


def label(node: str) -> str:
    return split_node_id(node)[1].replace("_", " ")


class TemplateStylist:
    """Deterministic stylist: one sentence per evidence path, no language model."""

    name = "template"

    def write(
        self,
        request: str,
        evidence: list[EvidencePath],
        feedback: str | None = None,
    ) -> Answer:
        suggestions = [self._sentence(path) for path in evidence[:MAX_SUGGESTIONS]]
        summary = f"{len(suggestions)} suggestion(s) from the styling graph."
        return Answer(summary=summary, suggestions=suggestions, stylist=self.name)

    @staticmethod
    def _sentence(path: EvidencePath) -> Suggestion:
        subject, obj = label(path.subject), label(path.object)
        if path.relation == "COMPLEMENTS":
            text = f"Pair {subject} with {obj}. {path.text}"
        elif path.relation == "CLASHES_WITH" and split_node_id(path.object)[0] in CONTEXT_TYPES:
            text = f"Avoid {subject} for {obj}. {path.text}"
        elif path.relation == "CLASHES_WITH":
            text = f"Avoid {subject} with {obj}. {path.text}"
        else:
            text = f"{subject.capitalize()}: suited to {obj}. {path.text}"
        return Suggestion(text=text, rule_ids=[path.rule_id])


SYSTEM_PROMPT = """You are a stylist. Answer the request using ONLY the numbered styling rules.
Return JSON: {"summary": "<one sentence>", "suggestions": [{"text": "<advice>", \
"rule_ids": ["R.."]}]}
- At most 4 suggestions. Every suggestion cites the rule ids it is based on.
- Never cite a rule id that is not listed. Never add advice that no rule supports.
- "clashes with" rules are advice about what to avoid."""

RELATION_WORDS = {"COMPLEMENTS": "goes with", "CLASHES_WITH": "clashes with", "SUITS": "suits"}


def format_evidence(evidence: list[EvidencePath]) -> str:
    return "\n".join(
        f"{p.rule_id}: {label(p.subject)} {RELATION_WORDS[p.relation]} {label(p.object)}. {p.text}"
        for p in evidence
    )


def parse_answer(content: str, stylist: str) -> Answer:
    """Read the model's JSON; anything unreadable becomes an empty answer for the critic."""
    import json
    import re

    match = re.search(r"\{.*\}", content, re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    suggestions = []
    for row in data.get("suggestions", [])[:MAX_SUGGESTIONS]:
        if isinstance(row, dict) and row.get("text"):
            ids = row.get("rule_ids") or []
            suggestions.append(Suggestion(str(row["text"]), [str(i) for i in ids]))
    summary = str(data.get("summary", "")) or f"{len(suggestions)} suggestion(s)."
    return Answer(summary=summary, suggestions=suggestions, stylist=stylist)


class LLMStylist:
    """Stylist backed by a chat model (Ollama by default) that must cite rule ids."""

    def __init__(self, llm, name: str):
        self.llm = llm
        self.name = name

    def write(
        self,
        request: str,
        evidence: list[EvidencePath],
        feedback: str | None = None,
    ) -> Answer:
        user = f"Request: {request}\n\nRules:\n{format_evidence(evidence)}"
        if feedback:
            user += f"\n\nYour previous answer was rejected: {feedback}"
        reply = self.llm.invoke([("system", SYSTEM_PROMPT), ("human", user)])
        return parse_answer(str(reply.content), self.name)


DEFAULT_OLLAMA_MODEL = "llama3.1:8b-instruct-q8_0"
MAX_OUTPUT_TOKENS = 600
REQUEST_TIMEOUT_SECONDS = 120


def ollama_stylist(model: str = DEFAULT_OLLAMA_MODEL, base_url: str | None = None) -> LLMStylist:
    from langchain_ollama import ChatOllama

    # JSON mode can pad its output with whitespace until the token limit, so cap the
    # tokens and the request time.
    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        format="json",
        num_predict=MAX_OUTPUT_TOKENS,
        client_kwargs={"timeout": REQUEST_TIMEOUT_SECONDS},
    )
    return LLMStylist(llm, f"ollama:{model}")
