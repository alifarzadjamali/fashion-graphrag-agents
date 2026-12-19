"""Compare graph-only, vector-only and hybrid retrieval on labelled outfit cases.

Gold labels
-----------
Each case in ``data/eval_cases.json`` is labelled by hand with the items
(colours, garments, patterns) and context (occasion, season) it is about. The
gold rule set is then derived from the rule file alone:

* if the case has items: every rule with an item at either end;
* if it has none: every rule with a context entity at either end;
* minus rules whose occasion/season condition the labelled context violates.

Retrievers never see the labels; they read the request text. So the graph
retriever is tested on its entity linking as well as its expansion, and the
vector retriever on whether text similarity respects conditions.

Metrics
-------
precision@k      retrieved rules in the gold set / retrieved rules (0 if none)
recall@k         retrieved gold rules / min(|gold|, k)
violated rate    retrieved rules whose condition the labelled context violates
supported-claim  stylist claims that pass the critic's checks against the agent's
rate             evidence AND cite only gold rules / all claims
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import date
from pathlib import Path
from statistics import mean

from src.agents.claims import claim_problem
from src.agents.factory import create_deps, create_embedder
from src.agents.stylist import DEFAULT_OLLAMA_MODEL, TemplateStylist, ollama_stylist
from src.agents.supervisor import AgentConfig, build_agent, run_agent
from src.config import DATA_DIR, PROJECT_ROOT
from src.knowledge_graph.builder import StyleGraph, build_graph
from src.knowledge_graph.hybrid import HybridRetriever
from src.knowledge_graph.linking import link_entities, split_context
from src.knowledge_graph.retriever import GraphRetriever, condition_status
from src.knowledge_graph.vector_index import RuleVectorIndex

CASES_PATH = DATA_DIR / "eval_cases.json"
RESULTS_DIR = PROJECT_ROOT / "results"
RETRIEVERS = ("graph", "vector", "hybrid")
AGENT_MODES = ("graph", "vector", "hybrid", "adaptive")


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)["cases"]


def resolve(names: list[str], style_graph: StyleGraph) -> list[str]:
    by_name = {e.name: e.id for e in style_graph.entities.values()}
    return [by_name[name] for name in names]


def gold_rules(case: dict, style_graph: StyleGraph) -> set[str]:
    items = set(resolve(case["items"], style_graph))
    context = resolve(case["context"], style_graph)
    anchors = items or set(context)
    return {
        rule.id
        for rule in style_graph.rules.values()
        if anchors & set(rule.entities) and condition_status(rule, context) != "violated"
    }


def violated(rule_ids: list[str], case: dict, style_graph: StyleGraph) -> int:
    context = resolve(case["context"], style_graph)
    return sum(condition_status(style_graph.rules[r], context) == "violated" for r in rule_ids)


def score_retrieval(retrieved: list[str], gold: set[str], k: int) -> dict[str, float]:
    hits = len(set(retrieved) & gold)
    return {
        "precision": hits / len(retrieved) if retrieved else 0.0,
        "recall": hits / min(len(gold), k) if gold else 0.0,
    }


def evaluate_retrieval(style_graph: StyleGraph, index: RuleVectorIndex, cases: list[dict],
                       k: int = 5) -> dict:
    graph = GraphRetriever(style_graph)
    hybrid = HybridRetriever(graph, index)
    rows = []
    for case in cases:
        items, context = split_context(link_entities(case["request"], style_graph))
        retrieved = {
            "graph": graph.retrieve(items, context, hops=1, top_k=k),
            "vector": index.retrieve(case["request"], top_k=k),
            "hybrid": hybrid.retrieve(case["request"], items, context, hops=1, top_k=k),
        }
        gold = gold_rules(case, style_graph)
        row = {"id": case["id"], "linked": items + context, "gold": sorted(gold)}
        for name, paths in retrieved.items():
            ids = [p.rule_id for p in paths]
            row[name] = {
                "retrieved": ids,
                **score_retrieval(ids, gold, k),
                "violated": violated(ids, case, style_graph),
            }
        rows.append(row)

    summary = {}
    for name in RETRIEVERS:
        retrieved_total = sum(len(r[name]["retrieved"]) for r in rows)
        summary[name] = {
            "precision_at_k": round(mean(r[name]["precision"] for r in rows), 3),
            "recall_at_k": round(mean(r[name]["recall"] for r in rows), 3),
            "violated_rate": round(
                sum(r[name]["violated"] for r in rows) / retrieved_total, 3
            ) if retrieved_total else 0.0,
            "empty_results": sum(not r[name]["retrieved"] for r in rows),
        }
    return {"k": k, "summary": summary, "cases": rows}


def evaluate_agent(style_graph: StyleGraph, cases: list[dict], stylist, embedder: str,
                   modes=AGENT_MODES) -> dict:
    rows = []
    summary = {}
    for mode in modes:
        deps = create_deps(embedder=embedder, stylist=stylist,
                           config=AgentConfig(retrieval=mode))
        agent = build_agent(deps)
        mode_rows = []
        started = time.perf_counter()
        for case in cases:
            gold = gold_rules(case, style_graph)
            try:
                state = run_agent(agent, case["request"], thread_id=f"{mode}-{case['id']}")
            except Exception as error:  # a failed model call counts as no answer
                state = {"status": f"error: {type(error).__name__}"}
            usable = {p.rule_id: p for p in state.get("usable_evidence", [])}
            # Score the stylist's last draft, before the finish step removed anything.
            draft = state.get("draft_answer") or state.get("answer")
            drafts = draft.suggestions if draft else []
            grounded = [s for s in drafts if claim_problem(s, usable, style_graph) is None]
            supported = [s for s in grounded if set(s.rule_ids) <= gold]
            evidence_ids = [p.rule_id for p in state.get("evidence", [])]
            mode_rows.append({
                "id": case["id"],
                "mode": mode,
                "status": state["status"],
                "claims": len(drafts),
                "grounded": len(grounded),
                "supported": len(supported),
                "evidence": evidence_ids,
                "evidence_precision": score_retrieval(evidence_ids, gold, len(evidence_ids) or 1)[
                    "precision"
                ],
                "revisions": state.get("revisions", 0),
                "evidence_retries": state.get("evidence_retries", 0),
                "steps": state.get("step_count", 0),
            })
        claims = sum(r["claims"] for r in mode_rows)
        summary[mode] = {
            "answer_rate": round(mean(r["status"] == "answered" for r in mode_rows), 3),
            "claims": claims,
            "grounded_claim_rate": round(sum(r["grounded"] for r in mode_rows) / claims, 3)
            if claims else 0.0,
            "supported_claim_rate": round(sum(r["supported"] for r in mode_rows) / claims, 3)
            if claims else 0.0,
            "evidence_precision": round(mean(r["evidence_precision"] for r in mode_rows), 3),
            "mean_revisions": round(mean(r["revisions"] for r in mode_rows), 2),
            "mean_steps": round(mean(r["steps"] for r in mode_rows), 2),
            "seconds": round(time.perf_counter() - started, 1),
        }
        rows += mode_rows
    return {"summary": summary, "cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and the agent.")
    parser.add_argument("--part", choices=["retrieval", "agent", "all"], default="all")
    parser.add_argument("--embedder", choices=["hf", "hashing"], default="hf")
    parser.add_argument("--stylist", choices=["ollama", "template"], default="ollama")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR)
    parser.add_argument(
        "--min-graph-precision",
        type=float,
        help="Exit with an error if graph precision@k falls below this value.",
    )
    args = parser.parse_args()

    style_graph = build_graph()
    cases = load_cases()
    embedder = create_embedder(args.embedder)
    meta = {
        "date": date.today().isoformat(),
        "cases": len(cases),
        "rules": len(style_graph.rules),
        "embedder": embedder.name,
        "python": platform.python_version(),
    }
    args.out.mkdir(parents=True, exist_ok=True)

    if args.part in ("retrieval", "all"):
        index = RuleVectorIndex(style_graph, embedder)
        result = {"meta": meta, **evaluate_retrieval(style_graph, index, cases, args.k)}
        (args.out / "retrieval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))
        precision = result["summary"]["graph"]["precision_at_k"]
        if args.min_graph_precision is not None and precision < args.min_graph_precision:
            raise SystemExit(
                f"Graph precision@{args.k} {precision} is below {args.min_graph_precision}"
            )

    if args.part in ("agent", "all"):
        stylist = ollama_stylist(args.model) if args.stylist == "ollama" else TemplateStylist()
        result = {
            "meta": {**meta, "stylist": stylist.name},
            **evaluate_agent(style_graph, cases, stylist, args.embedder),
        }
        name = "agent.json" if args.stylist == "ollama" else "agent-template.json"
        (args.out / name).write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
