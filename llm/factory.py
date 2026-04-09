"""
LLM Factory — Config-Driven Provider Selection
================================================
The entire system uses this factory to instantiate providers.
Switching LLMs = editing config.yaml only.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm.base import LLMProvider

logger = logging.getLogger(__name__)


def create_provider(config: dict) -> "LLMProvider":
    """
    Instantiate the correct LLMProvider from config dict.

    Expected config shape (from config.yaml):
        llm:
          provider: gemini   # gemini | claude | ollama
          gemini:
            model: gemini-2.0-flash
          claude:
            model: claude-3-5-sonnet-20241022
          ollama:
            model: llama3.2
            base_url: http://localhost:11434
    """
    from llm.base import GenerationConfig

    provider_name = config.get("provider", "gemini").lower()
    provider_cfg = config.get(provider_name, {})

    gen_config = GenerationConfig(
        temperature=provider_cfg.get("temperature", 0.7),
        max_tokens=provider_cfg.get("max_tokens", provider_cfg.get("max_output_tokens", 2048)),
    )

    if provider_name == "gemini":
        from llm.gemini_provider import GeminiProvider
        model = provider_cfg.get("model", "gemini-2.0-flash")
        logger.info(f"[LLMFactory] Using Gemini → model={model}")
        return GeminiProvider(model=model, config=gen_config)

    elif provider_name == "claude":
        from llm.claude_provider import ClaudeProvider
        model = provider_cfg.get("model", "claude-3-5-sonnet-20241022")
        logger.info(f"[LLMFactory] Using Claude → model={model}")
        return ClaudeProvider(model=model, config=gen_config)

    elif provider_name == "ollama":
        from llm.ollama_provider import OllamaProvider
        model = provider_cfg.get("model", "llama3.2")
        base_url = provider_cfg.get("base_url", "http://localhost:11434")
        logger.info(f"[LLMFactory] Using Ollama → model={model} @ {base_url}")
        return OllamaProvider(model=model, config=gen_config, base_url=base_url)

    elif provider_name == "openrouter":
        from llm.openrouter_provider import OpenRouterProvider
        model = provider_cfg.get("model", "openrouter/free")
        logger.info(f"[LLMFactory] Using OpenRouter → model={model}")
        return OpenRouterProvider(model=model, config=gen_config)

    else:
        raise ValueError(
            f"Unknown LLM provider: {provider_name!r}. "
            "Valid options: gemini, claude, ollama"
        )
