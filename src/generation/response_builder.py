"""Turn the final agent state into text that shows its evidence."""

from __future__ import annotations

from src.knowledge_graph.builder import StyleGraph


def build_answer_text(state, style_graph: StyleGraph) -> str:
    answer = state["answer"]
    lines = [answer.summary, ""]
    for index, suggestion in enumerate(answer.suggestions, start=1):
        cited = ", ".join(suggestion.rule_ids)
        lines.append(f"{index}. {suggestion.text} [{cited}]")
    cited_ids = sorted({r for s in answer.suggestions for r in s.rule_ids})
    if cited_ids:
        lines += ["", "Evidence:"]
        for rule_id in cited_ids:
            rule = style_graph.rules[rule_id]
            source = style_graph.sources[rule.source].title
            lines.append(f"  {rule_id}: {rule.text} (source: {source})")
    return "\n".join(lines)


def build_refusal_text(state, style_graph: StyleGraph) -> str:
    if not state.get("evidence"):
        return (
            "No styling rule in the graph matches this request, so no suggestion is given. "
            "Name a colour, garment, pattern, occasion or season."
        )
    critic = state.get("critic")
    if critic is not None and critic.verdict != "accept":
        return "The draft answer cited rules that were not retrieved, so it was withheld."
    return "No answer could be grounded in the styling graph."
