"""Command-line entry point."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.agents.factory import create_agent
from src.agents.memory import open_store
from src.agents.stylist import DEFAULT_OLLAMA_MODEL, TemplateStylist, ollama_stylist
from src.agents.supervisor import run_agent
from src.config import DEFAULT_IMAGE_PATH, DEFAULT_MEMORY_PATH, DEFAULT_REQUEST


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the fashion graph agents for advice.")
    parser.add_argument("--request", default=DEFAULT_REQUEST)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE_PATH)
    parser.add_argument("--no-image", action="store_true", help="Answer from text only.")
    parser.add_argument("--embedder", choices=["hf", "hashing"], default="hf")
    parser.add_argument(
        "--graph-tool",
        choices=["mcp", "mcp-stdio", "local"],
        default="mcp",
        help="How the graph retriever reaches the graph (default: MCP, in-process server).",
    )
    parser.add_argument(
        "--stylist",
        choices=["template", "ollama"],
        default="template",
        help="template: deterministic sentences; ollama: local LLM that cites rule ids.",
    )
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name.")
    parser.add_argument("--user", default="default", help="User id for long-term preferences.")
    parser.add_argument(
        "--memory", type=Path, default=DEFAULT_MEMORY_PATH, help="SQLite file for preferences."
    )
    parser.add_argument("--show-trace", action="store_true", help="Print each agent decision.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stylist = ollama_stylist(args.model) if args.stylist == "ollama" else TemplateStylist()
    agent = create_agent(
        embedder=args.embedder,
        graph_tool=args.graph_tool,
        stylist=stylist,
        store=open_store(args.memory),
    )
    image_path = None if args.no_image else str(args.image)
    state = run_agent(agent, args.request, image_path=image_path, user_id=args.user)

    print(state["final"])
    if args.show_trace:
        print("\nTrace")
        for index, event in enumerate(state["trace"], start=1):
            print(f"{index:2}. {event}")


if __name__ == "__main__":
    main()
