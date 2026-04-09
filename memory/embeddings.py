"""
Embedding Provider
===================
Wraps LLM providers to produce text embedding vectors.
Used by the VectorKnowledgeBase for the RAG pipeline.

For providers without native embedding APIs (Claude, Ollama),
we fall back to a hash-based pseudo-embedding suitable for testing.

For Gemini, uses text-embedding-004 model.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768  # Standard embedding dimension


def _hash_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
    """
    Deterministic pseudo-embedding via hashing.
    NOT semantically meaningful — for testing/dev only.
    """
    h = hashlib.sha256(text.encode()).digest()
    values = []
    for i in range(dim):
        byte_val = h[i % len(h)]
        values.append((byte_val / 255.0) * 2 - 1.0)
    # Normalize to unit vector
    mag = math.sqrt(sum(v * v for v in values)) or 1.0
    return [v / mag for v in values]


class EmbeddingProvider:
    """
    Produces embedding vectors from text.

    Gemini: Uses text-embedding-004 for real semantic vectors.
    Others: Falls back to hash-based pseudo-embeddings for dev/test.
    """

    def __init__(self, provider: str = "gemini") -> None:
        self.provider = provider.lower()
        self._client = None

    def _get_gemini_client(self):
        if self._client is None:
            import google.generativeai as genai  # type: ignore
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError("GEMINI_API_KEY not set.")
            genai.configure(api_key=api_key)
            self._client = genai
        return self._client

    async def embed(self, text: str) -> list[float]:
        """
        Embed text and return a float vector.

        For production RAG, configure provider='gemini'.
        For fast local testing, use any provider (falls back to hash).
        """
        if self.provider == "gemini":
            return await self._embed_gemini(text)
        else:
            # Fallback for Claude/Ollama (no native embedding API)
            logger.debug(f"[Embedder] Using hash pseudo-embedding for provider={self.provider!r}")
            return _hash_embedding(text)

    async def _embed_gemini(self, text: str) -> list[float]:
        """Use Gemini text-embedding-004 for real semantic vectors."""
        try:
            client = self._get_gemini_client()
            # Use asyncio run_in_executor since Gemini SDK embed_content is sync
            import asyncio
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: client.embed_content(
                    model="models/text-embedding-004",
                    content=text,
                    task_type="RETRIEVAL_DOCUMENT",
                )
            )
            return result["embedding"]
        except Exception as e:
            logger.warning(f"[Embedder] Gemini embedding failed: {e}. Using hash fallback.")
            return _hash_embedding(text)

    async def embed_query(self, query: str) -> list[float]:
        """Embed a search query (uses RETRIEVAL_QUERY task type for Gemini)."""
        if self.provider == "gemini":
            try:
                client = self._get_gemini_client()
                import asyncio
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    lambda: client.embed_content(
                        model="models/text-embedding-004",
                        content=query,
                        task_type="RETRIEVAL_QUERY",
                    )
                )
                return result["embedding"]
            except Exception as e:
                logger.warning(f"[Embedder] Query embedding failed: {e}. Using hash fallback.")
                return _hash_embedding(query)
        return _hash_embedding(query)

    def __repr__(self) -> str:
        return f"EmbeddingProvider(provider={self.provider!r})"
