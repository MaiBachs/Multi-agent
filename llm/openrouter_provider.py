"""
OpenRouter LLM Provider
========================
Uses the openai Python SDK with the OpenRouter base URL.
Handles rate-limit retries with exponential backoff via tenacity.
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


class OpenRouterProvider(LLMProvider):
    """OpenRouter via the OpenAI python SDK."""

    def __init__(self, model: str = "google/gemini-2.0-flash-lite-preview-02-05:free", config: GenerationConfig | None = None) -> None:
        super().__init__(model, config)
        self._client = None
        self._async_client = None

    def _get_client(self):
        """Lazy-init the OpenRouter client."""
        if self._async_client is None:
            import os
            from openai import AsyncOpenAI
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise EnvironmentError("OPENROUTER_API_KEY not set. Add it to your .env file.")
            
            self._async_client = AsyncOpenAI(
                base_url="https://openrouter.ai/api/v1",
                api_key=api_key
            )
        return self._async_client

    @property
    def provider_name(self) -> str:
        return "openrouter"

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
        logger.debug(f"[OpenRouter] Generating with model={self.model}")

        messages = []
        if context and "history" in context:
            for msg in context["history"]:
                messages.append({"role": msg["role"] if msg["role"] in ["user", "assistant", "system"] else "user", "content": msg["content"]})
        
        messages.append({"role": "user", "content": prompt})

        response = await client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        text = response.choices[0].message.content or ""
        usage = response.usage

        return GenerationResult(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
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
        # Strip markdown code fences if present
        text = result.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text.strip())
