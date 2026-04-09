"""
Ollama LLM Provider (Fully Local)
===================================
Uses Ollama's REST API for completely offline inference.
No API key required — just run: ollama serve
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llm.base import GenerationConfig, GenerationResult, LLMProvider

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """
    Ollama local inference provider.

    Prerequisite: Install Ollama from https://ollama.ai
    Then run:  ollama pull llama3.2
               ollama serve
    """

    def __init__(
        self,
        model: str = "llama3.2",
        config: GenerationConfig | None = None,
        base_url: str = "http://localhost:11434",
    ) -> None:
        super().__init__(model, config)
        self.base_url = base_url

    @property
    def provider_name(self) -> str:
        return "ollama"

    @retry(
        retry=retry_if_exception_type(httpx.ConnectError),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def generate(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        logger.debug(f"[Ollama] Generating with model={self.model} @ {self.base_url}")

        # Build conversation messages
        messages = []
        if context and "history" in context:
            for msg in context["history"]:
                messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        text = data["message"]["content"]
        return GenerationResult(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
            metadata={"total_duration_ns": data.get("total_duration", 0)},
        )

    async def generate_structured(
        self,
        prompt: str,
        schema: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        schema_hint = json.dumps(schema, indent=2)
        full_prompt = (
            f"{prompt}\n\n"
            f"Respond with ONLY valid JSON conforming to this schema:\n{schema_hint}\n"
            "Do not include markdown, explanations, or extra text. Output raw JSON only."
        )
        result = await self.generate(full_prompt, context)
        text = result.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text.strip())
