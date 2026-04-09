"""
Gemini LLM Provider
====================
Uses google-generativeai SDK.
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


class GeminiProvider(LLMProvider):
    """Google Gemini via the google-genai SDK."""

    def __init__(self, model: str = "gemini-2.0-flash", config: GenerationConfig | None = None) -> None:
        super().__init__(model, config)
        self._client = None

    def _get_client(self):
        """Lazy-init the Gemini client."""
        if self._client is None:
            import os
            from google import genai
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY not set. Add it to your .env file.")
            self._client = genai.Client(api_key=api_key)
        return self._client

    @property
    def provider_name(self) -> str:
        return "gemini"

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
        logger.debug(f"[Gemini] Generating with model={self.model}")

        # Build history from context if provided
        chat_history = []
        if context and "history" in context:
            for msg in context["history"]:
                chat_history.append({
                    "role": msg["role"] if msg["role"] in ["user", "model"] else "user",
                    "parts": [{"text": msg["content"]}]
                })

        config = {
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_tokens,
        }

        import asyncio
        loop = asyncio.get_event_loop()
        
        if chat_history:
            # Simple fallback for history using generate_content directly
            contents = chat_history + [{"role": "user", "parts": [{"text": prompt}]}]
            response = await loop.run_in_executor(
                None,
                lambda: client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config
                )
            )
        else:
            response = await loop.run_in_executor(
                None,
                lambda: client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config
                )
            )

        text = response.text
        usage = getattr(response, "usage_metadata", None)

        return GenerationResult(
            text=text,
            provider=self.provider_name,
            model=self.model,
            input_tokens=getattr(usage, "prompt_token_count", 0) if usage else 0,
            output_tokens=getattr(usage, "candidates_token_count", 0) if usage else 0,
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
        client = self._get_client()
        config = {
            "temperature": self.config.temperature,
            "max_output_tokens": self.config.max_tokens,
            "response_mime_type": "application/json",
            "response_schema": schema,
        }
        
        import asyncio
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )
        )
        # Using exact JSON schema via the new SDK!
        text = response.text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return json.loads(text.strip())
