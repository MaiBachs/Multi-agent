"""
Base Agent — All Familiars Inherit This
=========================================
Provides:
  - Self-registration on init (A2A AgentCard)
  - before_generate / after_generate hooks (Developer/Shadowblade pattern)
  - RAG context injection (Scholar/Data Engineer pattern)
  - Structured output support
  - Trace ID propagation (SRE/Guardian pattern)
"""

from __future__ import annotations

import logging
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any

from core.message import AgentCard, AgentResult, Message, MessageStatus, WorkflowType
from core.registry import registry
from llm.base import LLMProvider

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Base class for all Familiar agents.

    Subclasses must implement:
      - name           : str property
      - capabilities   : list[str] property
      - workflow_type  : WorkflowType property
      - description    : str property
      - _run_logic()   : the actual agent logic
    """

    def __init__(
        self,
        llm: LLMProvider,
        knowledge_base: Any | None = None,   # VectorKnowledgeBase or None
        embedder: Any | None = None,          # EmbeddingProvider or None
    ) -> None:
        self.llm = llm
        self.kb = knowledge_base
        self.embedder = embedder
        self._register()

    def _register(self) -> None:
        """Auto-register agent card in global registry on instantiation."""
        card = AgentCard(
            name=self.name,
            description=self.description,
            capabilities=self.capabilities,
            workflow_type=self.workflow_type,
            endpoint=f"local://{self.name}",
        )
        registry.register(card)

    # ── Abstract Interface ─────────────────────────────────────────────────

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @property
    @abstractmethod
    def capabilities(self) -> list[str]: ...

    @property
    @abstractmethod
    def workflow_type(self) -> WorkflowType: ...

    @abstractmethod
    async def _run_logic(self, message: Message, context: dict[str, Any]) -> str:
        """
        Core agent logic. Return the text output.
        context contains: history, rag_context, trace_id, metadata.
        """
        ...

    # ── Hooks (Developer/Shadowblade pattern) ──────────────────────────────

    async def before_generate(self, message: Message, prompt: str) -> str:
        """
        Hook called before LLM generation.
        Override to modify the prompt, add safety filters, etc.
        Returns the (possibly modified) prompt.
        """
        return prompt

    async def after_generate(self, message: Message, output: str) -> str:
        """
        Hook called after LLM generation.
        Override to validate, format, or transform output.
        Returns the (possibly modified) output.
        """
        return output

    # ── RAG Context Building (Scholar pattern) ─────────────────────────────

    async def _build_rag_context(self, query: str) -> str:
        """
        If a knowledge base is configured, retrieve relevant context.
        Returns empty string if no KB or no relevant results found.
        """
        if not self.kb or not self.embedder:
            return ""
        try:
            results = await self.kb.search(query, self.embedder.embed, top_k=3)
            return self.kb.build_rag_context(results, min_score=0.3)
        except Exception as e:
            logger.warning(f"[{self.name}] RAG retrieval failed: {e}")
            return ""

    # ── Main Entry Point ───────────────────────────────────────────────────

    async def run(self, message: Message) -> AgentResult:
        """
        Full agent execution pipeline:
          1. Extract trace_id for observability
          2. Retrieve RAG context if KB available
          3. Build execution context dict
          4. Run agent-specific logic
          5. Apply after_generate hook
          6. Return AgentResult
        """
        trace_id = message.metadata.get("trace_id", str(uuid.uuid4()))
        start_time = time.perf_counter()

        logger.info(
            f"[{self.name}] Processing message {message.id[:8]}… "
            f"trace_id={trace_id[:8]}"
        )

        try:
            rag_context = await self._build_rag_context(message.content)

            context = {
                "history": message.metadata.get("history", []),
                "rag_context": rag_context,
                "trace_id": trace_id,
                "session_id": message.metadata.get("session_id", "default"),
                "metadata": message.metadata,
            }

            output = await self._run_logic(message, context)
            output = await self.after_generate(message, output)
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

            return AgentResult(
                agent_name=self.name,
                output=output,
                status=MessageStatus.COMPLETED,
                duration_ms=duration_ms,
                message_id=message.id,
                metadata={"trace_id": trace_id},
            )

        except Exception as e:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.error(f"[{self.name}] Failed: {e}", exc_info=True)
            return AgentResult(
                agent_name=self.name,
                output=f"Agent {self.name} failed: {e}",
                status=MessageStatus.FAILED,
                duration_ms=duration_ms,
                message_id=message.id,
                error=str(e),
                metadata={"trace_id": trace_id},
            )
