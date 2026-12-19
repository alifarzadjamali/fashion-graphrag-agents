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
    left_out = state.get("left_out") or []
    if left_out:
        avoided = ", ".join(
            name.split(":", 1)[1].replace("_", " ")
            for name in state.get("preferences", {}).get("avoid", [])
        )
        ids = ", ".join(p.rule_id for p in left_out)
        lines += ["", f"Left out because you avoid {avoided}: {ids}."]
    dropped = state.get("dropped_claims", 0)
    if dropped:
        lines += ["", f"Removed {dropped} suggestion(s) the critic could not match to a rule."]
    caveat = build_answer_caveat(state, None)
    if caveat:
        lines += ["", caveat]
    return "\n".join(lines)


def build_answer_caveat(state, config) -> str | None:
    critic = state.get("critic")
    if critic is not None and critic.verdict == "more_evidence":
        return (
            f"Caveat: evidence stayed weak (strength {state.get('evidence_strength', 0.0):.2f}) "
            f"after {state.get('evidence_retries', 0)} retries; treat these as tentative."
        )
    return None


def build_refusal_text(state, style_graph: StyleGraph, config=None) -> str:
    if config is not None and state.get("step_count", 0) >= config.max_steps:
        return f"Stopped after {config.max_steps} supervisor steps without a grounded answer."
    conflicts = state.get("conflicts") or []
    if conflicts:
        lines = ["The styling rules disagree about the combination you asked for:"]
        lines += [f"  - {conflict.describe(style_graph)}" for conflict in conflicts]
        lines.append(
            "Both sources are kept in the graph, so no single answer is given. "
            "Adding an occasion (for example business or evening) may settle it."
        )
        return "\n".join(lines)
    critic = state.get("critic")
    if critic is not None and critic.verdict == "more_evidence":
        return (
            "The request names no colour, garment, pattern, occasion or season from the graph, "
            "and text similarity alone found only weak matches, so no suggestion is given."
        )
    if not state.get("evidence"):
        return (
            "No styling rule in the graph matches this request, so no suggestion is given. "
            "Name a colour, garment, pattern, occasion or season."
        )
    if critic is not None and critic.verdict == "revise":
        return (
            "The draft answer still cited rules that were not retrieved after revision, "
            "so it was withheld."
        )
    return "No answer could be grounded in the styling graph."
