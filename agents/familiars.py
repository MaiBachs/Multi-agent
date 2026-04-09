"""
Specialized Familiar Agents
=============================
All production-grade agent implementations.

Agents:
  PlannerAgent    — decomposes complex tasks into subtasks
  SummarizerAgent — produces concise summaries
  ExtractorAgent  — extracts structured data (action items, entities)
  MemoryAgent     — manages session context and long-term recall
  MergerAgent     — synthesizes parallel outputs into one result
"""

from __future__ import annotations

import json
import logging
from typing import Any

from agents.base import BaseAgent
from core.message import Message, Plan, SubTask, WorkflowType
from llm.base import LLMProvider

logger = logging.getLogger(__name__)


# ── Planner Agent ─────────────────────────────────────────────────────────────

class PlannerAgent(BaseAgent):
    """
    Decomposes a high-level task into a structured Plan.
    Uses generate_structured to produce JSON output reliably.
    Does NOT execute anything — pure decomposition.
    """

    @property
    def name(self) -> str:
        return "planner_agent"

    @property
    def description(self) -> str:
        return "Analyzes complex tasks and decomposes them into concrete, executable subtasks."

    @property
    def capabilities(self) -> list[str]:
        return ["planning", "task decomposition", "subtask generation", "strategy"]

    @property
    def workflow_type(self) -> WorkflowType:
        return WorkflowType.SEQUENTIAL

    async def _run_logic(self, message: Message, context: dict[str, Any]) -> str:
        rag_ctx = context.get("rag_context", "")
        rag_section = f"\n\nRelevant background context:\n{rag_ctx}" if rag_ctx else ""

        schema = {
            "type": "object",
            "properties": {
                "workflow_type": {"type": "string", "enum": ["sequential", "parallel", "loop"]},
                "subtasks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "description": {"type": "string"},
                            "required_capability": {"type": "string"},
                            "input_data": {"type": "string"}
                        }
                    }
                },
                "rationale": {"type": "string"}
            }
        }

        prompt = (
            f"You are a task planning expert. Decompose the following task into clear, "
            f"executable subtasks assigned to specialist agents.\n\n"
            f"Available agent capabilities: summarization, extraction, memory management, "
            f"file operations, web search, data analysis\n\n"
            f"Task:\n{message.content}{rag_section}"
        )

        try:
            structured = await self.llm.generate_structured(prompt, schema, context)
            return json.dumps(structured, indent=2)
        except Exception:
            # Fallback to unstructured if JSON parsing fails
            result = await self.llm.generate(prompt, context)
            return result.text


# ── Summarizer Agent ──────────────────────────────────────────────────────────

class SummarizerAgent(BaseAgent):
    """
    Produces concise, high-quality summaries of text content.
    RAG-enhanced: can inject background knowledge for better summaries.
    """

    @property
    def name(self) -> str:
        return "summarizer_agent"

    @property
    def description(self) -> str:
        return "Creates concise, accurate summaries of long texts, articles, or reports."

    @property
    def capabilities(self) -> list[str]:
        return ["summarization", "text compression", "tldr", "abstract generation"]

    @property
    def workflow_type(self) -> WorkflowType:
        return WorkflowType.PARALLEL

    async def _run_logic(self, message: Message, context: dict[str, Any]) -> str:
        rag_ctx = context.get("rag_context", "")
        rag_section = f"\n\nBackground knowledge:\n{rag_ctx}" if rag_ctx else ""

        prompt = (
            f"Create a clear, concise summary of the following content. "
            f"Focus on key points, main arguments, and important findings. "
            f"Keep it under 150 words.\n\n"
            f"Content:\n{message.content}{rag_section}"
        )

        prompt = await self.before_generate(message, prompt)
        result = await self.llm.generate(prompt, context)
        return result.text


# ── Extractor Agent ───────────────────────────────────────────────────────────

class ExtractorAgent(BaseAgent):
    """
    Extracts structured information from unstructured text.
    Outputs JSON with action items, entities, dates, or key facts.

    Scholar/Data Engineer pattern: structured knowledge extraction.
    """

    @property
    def name(self) -> str:
        return "extractor_agent"

    @property
    def description(self) -> str:
        return "Extracts structured data — action items, entities, key facts — from unstructured text."

    @property
    def capabilities(self) -> list[str]:
        return ["extraction", "action items", "entity extraction", "structured data", "key facts"]

    @property
    def workflow_type(self) -> WorkflowType:
        return WorkflowType.PARALLEL

    async def _run_logic(self, message: Message, context: dict[str, Any]) -> str:
        schema = {
            "type": "object",
            "properties": {
                "action_items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of actionable tasks or follow-ups"
                },
                "key_entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Important people, organizations, or systems mentioned"
                },
                "key_facts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Important facts or findings from the text"
                },
                "sentiment": {
                    "type": "string",
                    "enum": ["positive", "neutral", "negative", "mixed"]
                }
            }
        }

        prompt = (
            f"Extract key information from the following text. "
            f"Be thorough but concise. For action items, use imperative verbs.\n\n"
            f"Text:\n{message.content}"
        )

        try:
            structured = await self.llm.generate_structured(prompt, schema, context)
            return json.dumps(structured, indent=2)
        except Exception:
            result = await self.llm.generate(
                f"List the action items and key facts from:\n{message.content}", context
            )
            return result.text


# ── Memory Agent ──────────────────────────────────────────────────────────────

class MemoryAgent(BaseAgent):
    """
    Manages short-term context and long-term knowledge storage.
    Accepts commands: STORE, RECALL, SUMMARIZE_HISTORY.

    Input format examples:
      "STORE:user_language=Python"
      "RECALL:user_language"
      "STORE_DOC:doc_id|document text..."
    """

    def __init__(self, llm: LLMProvider, short_term_memory=None, long_term_memory=None, **kwargs) -> None:
        super().__init__(llm, **kwargs)
        self.stm = short_term_memory
        self.ltm = long_term_memory

    @property
    def name(self) -> str:
        return "memory_agent"

    @property
    def description(self) -> str:
        return "Manages agent memory: stores facts, recalls context, summarizes conversation history."

    @property
    def capabilities(self) -> list[str]:
        return ["memory", "context management", "recall", "knowledge storage", "session history"]

    @property
    def workflow_type(self) -> WorkflowType:
        return WorkflowType.SEQUENTIAL

    async def _run_logic(self, message: Message, context: dict[str, Any]) -> str:
        content = message.content.strip()

        if content.startswith("STORE:"):
            kv = content[6:].split("=", 1)
            if len(kv) == 2 and self.ltm:
                key, value = kv[0].strip(), kv[1].strip()
                self.ltm.store(key, value)
                return f"Stored: '{key}' = '{value}'"
            return "Invalid STORE format. Use: STORE:key=value"

        elif content.startswith("RECALL:"):
            key = content[7:].strip()
            if self.ltm:
                val = self.ltm.recall(key)
                return val if val else f"No memory found for key: '{key}'"
            return "Long-term memory not configured."

        elif content.startswith("SUMMARIZE_HISTORY"):
            session_id = context.get("session_id", "default")
            if self.stm:
                history = self.stm.get_history(session_id)
                if not history:
                    return "No conversation history for this session."
                hist_text = "\n".join(
                    f"[{e.agent_name}]: {e.content[:100]}" for e in history
                )
                result = await self.llm.generate(
                    f"Summarize this conversation history:\n{hist_text}", context
                )
                return result.text
            return "Short-term memory not configured."

        else:
            # General memory query
            result = await self.llm.generate(
                f"Based on your role as a memory manager, respond to: {content}", context
            )
            return result.text


# ── Merger Agent ──────────────────────────────────────────────────────────────

class MergerAgent(BaseAgent):
    """
    Synthesizes multiple parallel agent outputs into a single coherent result.
    Used as the final step in a Parallel workflow (fan-in).

    The input format is:
      [Agent1 Output]:
      <text>
      [Agent2 Output]:
      <text>
    """

    @property
    def name(self) -> str:
        return "merger_agent"

    @property
    def description(self) -> str:
        return "Combines multiple parallel agent outputs into a single coherent response."

    @property
    def capabilities(self) -> list[str]:
        return ["merging", "synthesis", "combination", "aggregation", "fan-in"]

    @property
    def workflow_type(self) -> WorkflowType:
        return WorkflowType.SEQUENTIAL

    async def _run_logic(self, message: Message, context: dict[str, Any]) -> str:
        prompt = (
            f"You received outputs from multiple specialist agents that worked in parallel. "
            f"Synthesize them into a single, coherent, comprehensive response. "
            f"Eliminate redundancy, resolve any conflicts by keeping the most specific information, "
            f"and present the result in clean markdown format.\n\n"
            f"Agent Outputs:\n{message.content}"
        )

        prompt = await self.before_generate(message, prompt)
        result = await self.llm.generate(prompt, context)
        return result.text
