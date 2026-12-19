# Fashion graph agents

[![Checks](https://github.com/alifarzadjamali/agentic-fashion-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/alifarzadjamali/agentic-fashion-assistant/actions/workflows/ci.yml)

A LangGraph supervisor runs five worker agents over a styling **knowledge graph**.
It retrieves evidence with **GraphRAG** (k-hop paths with conditions and sources),
falls back to **Qdrant** vector search when graph evidence is weak, writes advice
with a local **Ollama** model, checks every claim against the rules it cites, and
remembers user preferences across sessions. The graph is served to the agent as
an **MCP** tool.

The code and documentation are MIT-licensed. The sample outfit photos in
`data/sample_images/` have no documented reuse licence and are excluded from the
MIT grant.

```mermaid
flowchart LR
    Q[request + image] --> I[intake + memory]
    I --> S{supervisor}
    S --> V[vision]
    S --> G[graph retriever<br/>MCP client]
    S --> Q2[vector retriever<br/>Qdrant]
    S --> ST[stylist<br/>Ollama]
    S --> C[critic]
    V & G & Q2 & ST & C --> S
    S --> F([answer with evidence])
    S --> R([explained refusal])
    G -.-> M[(MCP server:<br/>style graph)]
```

## What it shows

| Concept | Where |
| --- | --- |
| Knowledge graph: typed nodes and edges, reified rules with conditions and sources | `data/style_graph.json`, `src/knowledge_graph/builder.py` |
| GraphRAG: entity linking, k-hop expansion, path scoring | `src/knowledge_graph/retriever.py` |
| Vector store: Qdrant local mode, Hugging Face `all-MiniLM-L6-v2` | `src/knowledge_graph/vector_index.py` |
| Hybrid retrieval with a documented scoring rule | `src/knowledge_graph/hybrid.py` |
| Supervisor pattern in LangGraph, decision variables, budgets | `src/agents/supervisor.py` |
| Critic that checks claims, not prose | `src/agents/claims.py` |
| Long-term memory in a LangGraph store (SQLite) | `src/agents/memory.py` |
| MCP server and an MCP client inside an agent | `src/mcp_server.py`, `src/agents/mcp_client.py` |
| Local LLM with JSON output and citations | `src/agents/stylist.py` |
| Evaluation of graph vs vector vs hybrid | `src/evaluation.py`, `results/` |

Architecture details, the decision table and the scoring formulas are in
[ARCHITECTURE.md](ARCHITECTURE.md). The graph schema and the neighbourhood of one
colour are drawn in [docs/knowledge-graph.md](docs/knowledge-graph.md).

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The LLM stylist needs
[Ollama](https://ollama.com) with `llama3.1:8b-instruct-q8_0`; without it, use the
template stylist (the default).

```bash
uv sync --all-groups
uv run fashion-assistant --no-image --request "Navy blazer with chinos for a smart casual lunch" --show-trace
uv run fashion-assistant --request "What goes with this outfit for a smart casual dinner?"   # uses data/sample_images/test.jpg
uv run fashion-assistant --no-image --stylist ollama --request "I avoid black. Ideas for a grey suit at an interview?"
```

Two requests that show the supervisor deciding:

```bash
# Rules R04 and R05 disagree; the agent refuses and names both sources.
uv run fashion-assistant --no-image --request "Can I wear navy with black to a dinner?"

# Weak evidence: the critic sends the work back for a 2-hop search.
uv run fashion-assistant --no-image --request "I want to look good at a party with my yellow scarf" --show-trace
```

Preferences are stored per `--user` in `.memory/preferences.sqlite`, so
"I avoid yellow" said once applies to later runs.

Use the graph from any MCP host:

```json
{
  "mcpServers": {
    "fashion-graph": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/agentic-fashion-assistant", "fashion-graph-mcp"]
    }
  }
}
```

Tools: `link_text`, `query_graph`, `explain_rule`, `list_entities`.

## How a request is handled

1. **intake** links words to graph entities through aliases ("dark blue" → `Colour:navy`,
   "office" → `Occasion:business`) and removes preference statements from the request.
2. **remember** loads the user's stored preferences and saves new ones.
3. **supervisor** reads the decision variables and calls one worker at a time:
   - **vision**: k-means palette of the photo, named in CIELAB against the graph colours;
   - **graph_retriever**: `query_graph` over MCP, k-hop paths scored by rule weight,
     distance, how many ends were mentioned, and whether the rule's condition holds;
   - **vector_retriever**: only when graph evidence is weak or nothing was linked;
   - **stylist**: writes up to four suggestions, each citing rule ids, without advice
     that involves an avoided colour or garment;
   - **critic**: a claim must cite retrieved rules, mention their entities and keep
     their polarity ("avoid" only from a clash rule). Unsupported → revise once;
     weak evidence → widen the graph search, at most twice.
4. **finish** prints the suggestions with the rule text and source of every citation,
   or **refuse** explains why not (conflicting sources, nothing in the graph, budget).

## Evaluation

Run on 19 December 2026. Raw outputs: [`results/retrieval.json`](results/retrieval.json),
[`results/agent.json`](results/agent.json) and
[`results/agent-template.json`](results/agent-template.json).

**Cases.** 30 outfit requests in [`data/eval_cases.json`](data/eval_cases.json), each
labelled by hand with the items and occasion/season it is about. About half use
words that are not graph aliases ("dark-blue jacket", "boardroom", "freezing
outside"). Gold rules are derived from the labels and the rule conditions (every
rule touching a labelled item, minus rules whose condition the labelled context
violates), never from a retriever's output. Retrievers only see the request text.

**Retrieval, top 5** (embeddings: `all-MiniLM-L6-v2`)

| Retriever | Precision@5 | Recall@5 | Retrieved rules whose condition is violated |
| --- | --- | --- | --- |
| Graph (k=1 hop) | **0.737** | **0.832** | **7.8%** |
| Vector (Qdrant) | 0.407 | 0.621 | 20.7% |
| Hybrid (α = 0.6) | 0.493 | 0.734 | 10.7% |

**Agent, end to end** (stylist: Ollama `llama3.1:8b-instruct-q8_0`, temperature 0;
same 30 cases per retrieval mode)

| Retrieval mode | Answer rate | Claims | Grounded claims | Supported claims | Evidence precision | Mean supervisor steps |
| --- | --- | --- | --- | --- | --- | --- |
| Graph only | 0.867 | 103 | 0.913 | **0.534** | **0.608** | 6.00 |
| Vector only | 0.833 | 104 | 0.885 | 0.346 | 0.356 | 4.93 |
| Hybrid | 0.900 | 108 | 0.917 | 0.472 | 0.453 | 6.60 |
| Adaptive (default) | 0.867 | 103 | 0.922 | 0.447 | 0.497 | 5.97 |

*Grounded*: the claim passes the critic's checks against the evidence the agent
retrieved. *Supported*: grounded **and** every cited rule is in the gold set. Rates
are over the last draft, before the finish step removes unsupported claims.
Refusals include the deliberate conflict case (navy with black for the evening).

**What the numbers say**

- The graph wins on precision because conditions act as a filter: an evening-only
  rule is not returned for an office request. Vector search returned 2.7× as many
  rules whose condition the request violated.
- Hybrid did **not** beat graph-only. With a fixed α, a vector-only hit can still
  score up to 0.4 and push a correct graph path out of the top 5. Hybrid helps only
  when entity linking fails (C11 "dark-blue jacket", C12 "freezing outside"). α was
  not tuned on these 30 cases, because that would be fitting the test set.
- Most graph errors are linking errors: "does it work?" links to the business
  occasion (C02, C25, C29), and "dark-blue" links to blue rather than navy (C11).
- The critic sent about half the LLM drafts back once (mean 0.57–0.6 revisions).
  The template stylist, which cannot misquote a rule, scores 1.0 grounded and
  0.562 supported with graph retrieval (`results/agent-template.json`).

## Relation to the MPhil project

This repo is a companion to
[evidence-based-fashion-recommender](https://github.com/alifarzadjamali/evidence-based-fashion-recommender),
the MPhil system that recommends outfits from evidence-linked rules. This project
does not share its code or rule base: it has its own small, curated rule file and
asks a different question, namely how a multi-agent system should retrieve and
check rule evidence when the rules are stored as a graph.

## Project layout

```text
src/
├── agents/            supervisor, workers' helpers, memory, MCP client, stylists, critic checks
├── knowledge_graph/   schema, builder, linking, GraphRAG, Qdrant index, hybrid, Mermaid export
├── generation/        answer and refusal text
├── utils/             colour extraction and naming, optional Florence-2 captioning
├── mcp_server.py      MCP server over the graph
├── evaluation.py      retrieval and agent evaluation
└── main.py            CLI
data/                  style_graph.json, eval_cases.json, sample images
results/               evaluation outputs used in this README
docs/                  graph figure, lesson
```

## Checks

```bash
uv run ruff check .
uv run pytest            # language models faked; hashing embedder, no downloads
uv run fashion-eval --part retrieval --embedder hashing --min-graph-precision 0.70
```

CI runs all three and an agent smoke run through the MCP stdio server.

## Limitations

- The 52 rules are curated conventions with named sources, not empirical findings.
- Entity linking is alias matching. Words outside the alias lists are missed, and
  some aliases are ambiguous ("does it work?" links to the business occasion).
- The evaluation has 30 cases labelled by one person; the numbers compare the
  retrievers on this set and do not estimate real-world accuracy.
- The critic's polarity check is a keyword rule. It catches "avoid X" cited to a
  "complements" rule, not subtler misreadings.
- Vision names the three dominant colours of the whole photo, background included.
