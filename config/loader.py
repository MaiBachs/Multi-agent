"""
Config Loader
==============
Reads config/config.yaml and .env, provides typed access throughout the system.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env first (so env vars override config.yaml)
load_dotenv(override=False)


@lru_cache(maxsize=1)
def load_config(config_path: str = "config/config.yaml") -> dict[str, Any]:
    """Load and cache config from YAML file."""
    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Config file not found: {config_path}. Using defaults.")
        return _default_config()

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger.info(f"[Config] Loaded from {config_path}")
    return cfg


def _default_config() -> dict[str, Any]:
    return {
        "llm": {"provider": "gemini", "gemini": {"model": "gemini-2.0-flash", "temperature": 0.7, "max_output_tokens": 2048}},
        "orchestrator": {"name": "summoner_agent", "max_retries": 3, "timeout_seconds": 60},
        "agents": {
            "planner":    {"name": "planner_agent",    "cooldown_seconds": 0},
            "summarizer": {"name": "summarizer_agent", "cooldown_seconds": 30},
            "extractor":  {"name": "extractor_agent",  "cooldown_seconds": 30},
            "memory":     {"name": "memory_agent",     "cooldown_seconds": 0},
            "merger":     {"name": "merger_agent",     "cooldown_seconds": 0},
        },
        "memory": {"short_term": {"max_messages": 20}, "long_term": {"storage_path": "./workspace/memory_store.json", "max_entries": 1000}},
        "logging": {"level": "INFO", "format": "text"},
        "plugins": {"cooldown": {"enabled": True, "default_cooldown_seconds": 30}, "retry": {"enabled": True, "max_retries": 3}},
    }


def get_llm_config(cfg: dict) -> dict:
    return cfg.get("llm", {})


def get_plugin_config(cfg: dict) -> dict:
    return cfg.get("plugins", {})


def get_memory_config(cfg: dict) -> dict:
    return cfg.get("memory", {})


def get_logging_config(cfg: dict) -> dict:
    return cfg.get("logging", {})
