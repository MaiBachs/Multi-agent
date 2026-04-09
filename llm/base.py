"""
LLM Abstraction Layer — Base Interface
=======================================
All LLM providers implement this interface.
The system is NEVER coupled to a specific LLM.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerationConfig:
    """Shared configuration across all providers."""
    temperature: float = 0.7
    max_tokens: int = 2048
    stop_sequences: list[str] = field(default_factory=list)


@dataclass
class GenerationResult:
    """Standardized result from any LLM provider."""
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """
    Universal interface for all LLM backends.

    Design goal: swapping Gemini → Claude → Ollama requires
    only a config change, ZERO code changes to agents or orchestrator.
    """

    def __init__(self, model: str, config: GenerationConfig | None = None) -> None:
        self.model = model
        self.config = config or GenerationConfig()

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider name (e.g. 'gemini', 'claude', 'ollama')."""
        ...

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        """
        Generate text from a prompt.

        Args:
            prompt: The full instruction/question string.
            context: Optional metadata (session_id, history, etc.).

        Returns:
            GenerationResult with .text as the main output.
        """
        ...

    @abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Generate a JSON-structured response conforming to schema.

        Args:
            prompt: Instruction plus schema description.
            schema: JSON Schema dict describing expected output shape.
            context: Optional metadata.

        Returns:
            Parsed dict conforming to schema.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r})"
