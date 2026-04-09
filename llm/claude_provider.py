"""
Claude LLM Provider (Anthropic)
================================
Pluggable drop-in for GeminiProvider.
Switch by setting llm.provider: claude in config.yaml.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from llm.base import GenerationConfig, GenerationResult, LLMProvider

logger = logging.getLogger(__name__)


class ClaudeProvider(LLMProvider):
    """Anthropic Claude via the official anthropic SDK."""

    def __init__(
        self,
        model: str = "claude-3-5-sonnet-20241022",
        config: GenerationConfig | None = None,
    ) -> None:
        super().__init__(model, config)
        self._client = None

    def _get_client(self):
        if self._client is None:
            import os
            import anthropic  # type: ignore
            api_key = os.getenv("ANTHROPIC_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "ANTHROPIC_API_KEY not set. Add it to your .env file."
                )
            self._client = anthropic.AsyncAnthropic(api_key=api_key)
        return self._client

    @property
    def provider_name(self) -> str:
        return "claude"

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    async def generate(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
    ) -> GenerationResult:
        client = self._get_client()
        logger.debug(f"[Claude] Generating with model={self.model}")

        # Build message history from context
        messages = []
        if context and "history" in context:
            for msg in context["history"]:
                role = "user" if msg["role"] == "user" else "assistant"
                messages.append({"role": role, "content": msg["content"]})

        messages.append({"role": "user", "content": prompt})

        response = await client.messages.create(
            model=self.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            messages=messages,
        )

        text = response.content[0].text
        return GenerationResult(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    @retry(
        retry=retry_if_exception_type(Exception),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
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
            "Do not include markdown, explanations, or extra text."
        )
        result = await self.generate(full_prompt, context)
        text = result.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text.strip())
