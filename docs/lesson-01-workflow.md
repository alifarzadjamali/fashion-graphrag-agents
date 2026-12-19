# Lesson 1: Inspect and extend the graph agents

**Goal:** see why a supervisor over a knowledge graph behaves differently from a
fixed pipeline, and change one decision safely.

## 1. Run it with a trace

```bash
uv run fashion-assistant --no-image --request "Navy blazer with chinos for a smart casual lunch" --show-trace
```

Every `supervisor:` line shows the decision variables it read
(`strength`, `conflicts`, `verdict`, `step`) and the worker it chose. Find the
branch in `route()` (`src/agents/supervisor.py`) that made each choice.

Now ask about a pair the rules disagree on:

```bash
uv run fashion-assistant --no-image --request "Can I wear navy with black to a dinner?" --show-trace
```

The supervisor never calls the stylist. Open `data/style_graph.json` and read
rules R04 and R05 to see why.

## 2. Follow one evidence path

```python
from src.knowledge_graph.builder import build_graph
from src.knowledge_graph.retriever import GraphRetriever

graph = build_graph()
for path in GraphRetriever(graph).retrieve(["Colour:olive"], hops=2):
    print(path.score, path.condition, path.describe())
```

A second-hop path keeps half of its rule weight, so a strong rule two hops away
(R01, 0.475) can outrank a conditioned rule one hop away (R15, 0.336). Check the
numbers against the scoring rule at the top of `src/knowledge_graph/retriever.py`.

## 3. Make a safe change

Add a rule to `data/style_graph.json`, for example camel with white for spring.
Then run:

```bash
uv run pytest tests/test_graph_integrity.py
```

The integrity tests fail if the rule names an unknown entity or source.

## 4. Experiment with a decision variable

Change `min_strength` in `AgentConfig` from 0.45 to 0.6 and run the retrieval
gate and the template evaluation:

```bash
uv run fashion-eval --part agent --stylist template --out /tmp/eval
```

Compare `mean_steps` and `supported_claim_rate` with `results/agent-template.json`.
Write down the trade-off: more retries buy more evidence but cost steps.

## Challenge

The entity linker reads "does it work?" as the business occasion. Fix this
without breaking the cases where "work" does mean the office, add a test for both,
and re-run `fashion-eval --part retrieval` to see whether graph precision moves.
