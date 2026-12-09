#!/usr/bin/env python3
"""
MY AI — 100% Offline Local Mac, Blender 5.3 & On-Demand Document Terminal CLI
"""

import argparse
import os
import sys

from rich.console import Console
from rich.panel import Panel

from agent_engine import DocAIAgent
from ollama_client import OllamaClient
from rag_engine import RAGEngine
from vector_store import LocalVectorStore

console = Console()


def build_agent(db_path: str = "./chroma_db") -> DocAIAgent:
    ollama = OllamaClient()
    ollama.ensure_running()
    store = LocalVectorStore(db_path=db_path)
    rag = RAGEngine(vector_store=store, ollama_client=ollama)
    return DocAIAgent(vector_store=store, rag_engine=rag, ollama_client=ollama)


def main() -> None:
    parser = argparse.ArgumentParser(description="MY AI — 100% Offline Mac, Blender & On-Demand File CLI")
    parser.add_argument("--model", default="myai:latest", help="Local Ollama model (default: myai:latest)")
    parser.add_argument("--mode", default="auto", choices=["auto", "computer", "blender", "chat", "edit"])
    parser.add_argument("--effort", default="thorough", choices=["fast", "thorough", "deep"], help="Thinking & verification effort (default: thorough)")
    parser.add_argument("--train", action="store_true", help="Train custom myai model, seed skills, and run offline verification benchmark")
    parser.add_argument("--ask", help="Run a single non-interactive prompt and exit")
    args = parser.parse_args()

    if args.train:
        import train_and_eval
        sys.exit(0 if train_and_eval.run_all() else 1)

    agent = build_agent()
    console.print(Panel.fit(f"[bold cyan]MY AI[/bold cyan] — 100% Offline Local Assistant ([white]{args.effort}[/white])", border_style="cyan"))

    def run_turn(prompt: str, active_file: str = None) -> None:
        final_evt = None
        for evt in agent.process_message(
            prompt,
            active_file_path=active_file,
            mode=args.mode,
            auto_apply=True,
            model=args.model,
            effort=args.effort,
        ):
            if evt.get("event") == "status":
                console.print(f"[dim]• {evt.get('message', '')}[/dim]")
            elif evt.get("event") == "token":
                sys.stdout.write(evt.get("text", ""))
                sys.stdout.flush()
            elif evt.get("event") == "done":
                final_evt = evt
        if final_evt:
            if final_evt.get("kind") != "chat":
                out = final_evt.get("summary") or final_evt.get("output") or final_evt.get("explanation") or final_evt.get("error") or ""
                console.print(f"\n[cyan]{out}[/cyan]")
            else:
                console.print()

    if args.ask:
        run_turn(args.ask)
        return

    while True:
        try:
            prompt = console.input("[bold cyan]MY AI>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", "/quit"}:
            break
        run_turn(prompt)


if __name__ == "__main__":
    main()
