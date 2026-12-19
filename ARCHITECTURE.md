# Architecture

A LangGraph supervisor runs five workers over a styling knowledge graph. Every
worker returns to the supervisor, and the supervisor picks the next worker from
the decision variables in the shared state.

```mermaid
flowchart TD
    START([request + optional image]) --> intake[intake: link entities, read preference statements]
    intake --> remember[remember: load and save preferences in the LangGraph store]
    remember --> sup{supervisor}
    sup -->|image not analysed| vision[vision: k-means palette, CIELAB colour names]
    sup -->|no graph evidence| graph[graph_retriever: MCP client, k-hop GraphRAG]
    sup -->|graph evidence weak| vector[vector_retriever: Qdrant + MiniLM, merged with graph]
    sup -->|evidence ready| stylist[stylist: template or Ollama LLM, cites rule ids]
    sup -->|draft ready| critic[critic: claim checks, evidence strength]
    vision --> sup
    graph --> sup
    vector --> sup
    stylist --> sup
    critic --> sup
    sup -->|accept, or budget used| finish([finish: answer with evidence])
    sup -->|conflict, no evidence, step budget| refuse([refuse: explained])
    graph -. MCP .- server[(fashion-graph MCP server)]
```

## Decision variables

| Variable | Set by | Used for |
| --- | --- | --- |
| `evidence_strength` | retrievers | mean of the top three evidence scores; below `min_strength` (0.45) the supervisor calls the vector retriever |
| `conflicts` | retrievers | a pair the user asked about has a "complements" and a "clashes" rule: refuse and show both |
| `critic_verdict` | critic | `accept` → finish; `revise` → stylist again; `more_evidence` → graph retriever with one more hop |
| `revisions` | supervisor | at most `max_revisions` (1); afterwards unsupported claims are removed |
| `evidence_retries` | supervisor | at most `max_evidence_retries` (2); afterwards the answer carries a caveat |
| `step_count` | supervisor | hard stop at `max_steps` (16) whatever the other variables say |

`route()` in `src/agents/supervisor.py` is a plain function of the state and the
config, so every rule in this table has a unit test that does not run a worker.

## Knowledge graph

`data/style_graph.json` holds entities with aliases, five sources and 52 rules.
The builder reifies each rule as a node:

```text
Colour:navy -[COMPLEMENTS {rule: R01}]-> Colour:white
Rule:R01    -[ABOUT]->        Colour:navy, Colour:white
Rule:R02    -[APPLIES_WHEN]-> Occasion:business
Rule:R01    -[SUPPORTED_BY]-> Source:itten
```

Retrieval walks the fact edges (`COMPLEMENTS`, `CLASHES_WITH`, `SUITS`) from the
linked entities and reads the condition and source from the rule node. Scoring:

```text
score = weight × 0.5^(hop − 1) × anchor × condition
anchor    = 1.0 if both ends were mentioned, 0.6 if one was (first hop only)
condition = 1.0 met or none, 0.7 unknown, dropped when violated
```

The hybrid retriever adds Qdrant hits:
`0.6 × graph_score + 0.4 × vector_score / best_vector_score`, and drops vector
hits whose condition the request violates.

## Memory

| Kind | Where | Lifetime |
| --- | --- | --- |
| Working state | `AgentState` (LangGraph state) | one request |
| Long-term preferences | LangGraph `BaseStore`, namespace `("preferences", user_id)`; SQLite file in the CLI | across threads and processes |

## MCP

`src/mcp_server.py` exposes `link_text`, `query_graph`, `explain_rule` and
`list_entities`. The graph retriever worker is an MCP client of that server,
over an in-process transport by default or stdio (`--graph-tool mcp-stdio`).
Any other MCP host can start the same server with `uv run fashion-graph-mcp`.
