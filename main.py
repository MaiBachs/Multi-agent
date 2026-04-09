"""
Main Entry Point — Agentverse Local Multi-Agent System
=======================================================
Demonstrates the full pipeline:

  1. Config + logging setup
  2. LLM provider instantiation via factory
  3. Memory systems (short-term + long-term + RAG knowledge base)
  4. Specialized agent creation (Familiars)
  5. Plugin system (Cooldown + Logging + Retry)
  6. Summoner orchestrator wiring
  7. Demo: "Summarize article + extract action items" (Parallel workflow)
  8. Demo: Loop workflow — iterative refinement

Usage:
  python main.py                            # full demo
  python main.py --task "Your task here"    # custom task
  python main.py --workflow sequential      # force workflow type
  python main.py --skip-planning            # bypass planner, use default plan
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


async def main() -> None:
    # ── Parse CLI args ────────────────────────────────────────────────────
    parser = argparse.ArgumentParser(description="Agentverse Local Multi-Agent System")
    parser.add_argument("--task", type=str, default=None, help="Custom task for the system")
    parser.add_argument("--workflow", choices=["sequential", "parallel", "loop", "auto"], default="auto")
    parser.add_argument("--skip-planning", action="store_true", help="Skip PlannerAgent, use default plan")
    parser.add_argument("--session", type=str, default="demo-session", help="Session ID for memory continuity")
    parser.add_argument("--log-format", choices=["json", "text"], default="text")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    args = parser.parse_args()

    # ── Logging ───────────────────────────────────────────────────────────
    from core.observability import setup_logging
    setup_logging(level=args.log_level, format_type=args.log_format)

    import logging
    logger = logging.getLogger("main")

    # ── Config ────────────────────────────────────────────────────────────
    from config.loader import load_config, get_llm_config, get_memory_config, get_logging_config
    cfg = load_config()
    llm_cfg = get_llm_config(cfg)
    mem_cfg = get_memory_config(cfg)

    # ── LLM Provider ──────────────────────────────────────────────────────
    from llm.factory import create_provider
    llm = create_provider(llm_cfg)
    logger.info(f"LLM Provider: {llm}")

    # ── Memory Systems ────────────────────────────────────────────────────
    from memory.short_term import ShortTermMemory
    from memory.long_term import LongTermMemory, VectorKnowledgeBase
    from memory.embeddings import EmbeddingProvider

    stm = ShortTermMemory(max_messages=mem_cfg.get("short_term", {}).get("max_messages", 20))
    ltm_cfg = mem_cfg.get("long_term", {})
    ltm = LongTermMemory(
        storage_path=ltm_cfg.get("storage_path", "./workspace/memory_store.json"),
        max_entries=ltm_cfg.get("max_entries", 1000),
    )
    embedder = EmbeddingProvider(provider=llm_cfg.get("provider", "gemini"))
    kb = VectorKnowledgeBase(storage_path="./workspace/knowledge_base.json")

    # ── Plugins ───────────────────────────────────────────────────────────
    from core.plugin import CooldownPlugin, LoggingPlugin, RetryPlugin

    plugin_cfg = cfg.get("plugins", {})
    plugins = []

    if plugin_cfg.get("logging", {}).get("enabled", True):
        plugins.append(LoggingPlugin())
    if plugin_cfg.get("cooldown", {}).get("enabled", True):
        cooldown_secs = plugin_cfg.get("cooldown", {}).get("default_cooldown_seconds", 30)
        plugins.append(CooldownPlugin(default_cooldown_seconds=cooldown_secs))
    if plugin_cfg.get("retry", {}).get("enabled", True):
        max_retries = plugin_cfg.get("retry", {}).get("max_retries", 3)
        plugins.append(RetryPlugin(max_retries=max_retries))

    # ── Agents (Familiars) ────────────────────────────────────────────────
    from agents.familiars import (
        PlannerAgent, SummarizerAgent, ExtractorAgent,
        MemoryAgent, MergerAgent
    )

    agent_kwargs = {"llm": llm, "knowledge_base": kb, "embedder": embedder}

    planner    = PlannerAgent(**agent_kwargs)
    summarizer = SummarizerAgent(**agent_kwargs)
    extractor  = ExtractorAgent(**agent_kwargs)
    memory_ag  = MemoryAgent(llm=llm, short_term_memory=stm, long_term_memory=ltm,
                              knowledge_base=kb, embedder=embedder)
    merger     = MergerAgent(**agent_kwargs)

    agents = {
        "planner_agent":    planner,
        "summarizer_agent": summarizer,
        "extractor_agent":  extractor,
        "memory_agent":     memory_ag,
        "merger_agent":     merger,
    }

    # ── Summoner ──────────────────────────────────────────────────────────
    from agents.summoner import Summoner
    summoner = Summoner(agents=agents, plugins=plugins)

    # ── Demo or Custom Task ───────────────────────────────────────────────
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown

    console = Console()

    DEMO_TEXT = """
    The quarterly engineering review revealed several critical insights.
    First, the team exceeded velocity targets by 23% this quarter due to
    improved sprint planning. However, technical debt in the authentication
    module has grown significantly, causing 3 production incidents. The
    infrastructure costs increased by 40% — primarily from unoptimized
    database queries. Action items from the meeting include: refactor auth
    module by end of Q3, implement query optimization sprint in July, establish
    weekly cost review meetings, hire two senior backend engineers, and
    migrate legacy services to the new k8s cluster. The team morale is
    reported as high, and the new onboarding process has reduced ramp-up
    time by 50%.
    """

    task = args.task or f"Summarize this text and extract all action items:\n{DEMO_TEXT}"

    console.print(Panel.fit(
        f"[bold cyan]Agentverse Multi-Agent System[/bold cyan]\n"
        f"Provider: [green]{llm.provider_name}[/green] | "
        f"Model: [green]{llm.model}[/green] | "
        f"Session: [yellow]{args.session}[/yellow]",
        border_style="cyan",
    ))
    console.print(f"\n[bold]Task:[/bold] {task[:200]}{'…' if len(task) > 200 else ''}\n")

    # ── Dispatch ──────────────────────────────────────────────────────────
    result = await summoner.dispatch(
        task=task,
        session_id=args.session,
        skip_planning=args.skip_planning,
    )

    # ── Display Result ────────────────────────────────────────────────────
    status_color = "green" if result.success else "red"
    console.print(Panel(
        Markdown(result.output),
        title=f"[{status_color}]Result — {result.agent_name}[/{status_color}]",
        title_align="left",
        border_style=status_color,
    ))

    console.print(
        f"\n[dim]Duration: {result.duration_ms:.0f}ms | "
        f"Status: {result.status.value} | "
        f"Trace: {result.metadata.get('trace_id', 'N/A')[:8]}[/dim]"
    )

    if not result.success:
        console.print(f"[red]Error:[/red] {result.error}")
        sys.exit(1)

    # ── Store result in long-term memory for next session ─────────────────
    ltm.store(
        key=f"last_result_{args.session}",
        value=result.output[:500],
        category="results",
    )
    logger.info("Result stored in long-term memory.")


if __name__ == "__main__":
    asyncio.run(main())
