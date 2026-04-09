"""
Long-Term Memory Store + RAG Pipeline
=======================================
From the Agentverse Scholar/Data Engineer codelab:
  - Chunking raw documents into focused passages
  - Embedding chunks into semantic vectors
  - Vector search (cosine similarity) to retrieve relevant context

This is a fully LOCAL implementation:
  - No BigQuery, No Cloud SQL
  - Uses numpy for cosine similarity (no external vector DB required)
  - Embeddings from the configured LLM provider's embedding endpoint
  - Storage: JSON file on disk

Two classes:
  LongTermMemory  — persistent text-based knowledge store (JSON)
  VectorKnowledgeBase — chunking + embedding + semantic search (RAG)
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# ── Long-Term Memory ─────────────────────────────────────────────────────────

@dataclass
class LongTermEntry:
    key: str
    value: str
    category: str = "general"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: dict[str, Any] = field(default_factory=dict)


class LongTermMemory:
    """
    Persistent key-value knowledge store.
    Backed by a JSON file — survives restarts.

    Usage:
        ltm = LongTermMemory("./workspace/memory_store.json")
        ltm.store("user_preference_lang", "Python", category="preferences")
        val = ltm.recall("user_preference_lang")
    """

    def __init__(self, storage_path: str = "./workspace/memory_store.json", max_entries: int = 1000) -> None:
        self._path = Path(storage_path)
        self._max = max_entries
        self._store: dict[str, LongTermEntry] = {}
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                self._store = {k: LongTermEntry(**v) for k, v in raw.items()}
                logger.info(f"[LTM] Loaded {len(self._store)} entries from {self._path}")
            except Exception as e:
                logger.warning(f"[LTM] Failed to load memory store: {e}. Starting fresh.")
                self._store = {}

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: asdict(v) for k, v in self._store.items()}
        self._path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def store(self, key: str, value: str, category: str = "general", **metadata) -> None:
        """Store or update a key-value pair."""
        now = datetime.now(timezone.utc).isoformat()
        if key in self._store:
            self._store[key].value = value
            self._store[key].updated_at = now
        else:
            if len(self._store) >= self._max:
                # Evict oldest
                oldest_key = min(self._store, key=lambda k: self._store[k].created_at)
                del self._store[oldest_key]
                logger.debug(f"[LTM] Evicted oldest entry: {oldest_key}")
            self._store[key] = LongTermEntry(
                key=key, value=value, category=category, metadata=metadata
            )
        self._save()
        logger.debug(f"[LTM] Stored: {key!r} (category={category})")

    def recall(self, key: str) -> str | None:
        """Retrieve a value by key."""
        entry = self._store.get(key)
        return entry.value if entry else None

    def search_by_category(self, category: str) -> list[LongTermEntry]:
        return [e for e in self._store.values() if e.category == category]

    def all_entries(self) -> list[LongTermEntry]:
        return list(self._store.values())

    def __len__(self) -> int:
        return len(self._store)


# ── RAG Pipeline: Chunker, Embedder, Vector Store ───────────────────────────

@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    text: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Pure-Python cosine similarity. Falls back gracefully without numpy."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


class TextChunker:
    """
    Splits documents into smaller passages.
    Supports sentence-level and fixed-size chunking.

    From Scholar codelab: "chunking is the process of breaking down
    long documents into smaller, more focused, self-contained passages."
    """

    @staticmethod
    def by_sentence(text: str, min_length: int = 20) -> list[str]:
        """Split by sentence boundaries. Filters very short fragments."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if len(s.strip()) >= min_length]

    @staticmethod
    def by_fixed_size(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
        """Fixed-size chunking with overlap to preserve context at boundaries."""
        words = text.split()
        chunks = []
        step = max(1, chunk_size - overlap)
        for start in range(0, len(words), step):
            chunk = " ".join(words[start : start + chunk_size])
            if chunk:
                chunks.append(chunk)
        return chunks

    @staticmethod
    def by_paragraph(text: str, min_length: int = 30) -> list[str]:
        """Split by blank lines (paragraph-level chunking)."""
        paragraphs = re.split(r'\n\s*\n', text.strip())
        return [p.strip() for p in paragraphs if len(p.strip()) >= min_length]


class VectorKnowledgeBase:
    """
    Local RAG knowledge base.

    Implements the Scholar's complete pipeline:
      1. Chunk — break text into focused passages
      2. Embed — convert each chunk to a semantic vector
      3. Search — find the most relevant chunks for a query

    Storage: JSON on disk (chunks + embeddings).
    Similarity: Cosine (exact nearest neighbor — suitable for < 100k chunks).

    Usage:
        kb = VectorKnowledgeBase("./workspace/kb.json")
        await kb.add_document("doc-1", "Long article text...", embedder_fn)
        results = await kb.search("What are the tactics against paralysis?", embedder_fn, top_k=3)
    """

    def __init__(self, storage_path: str = "./workspace/knowledge_base.json") -> None:
        self._path = Path(storage_path)
        self._chunks: list[Chunk] = []
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                self._chunks = [Chunk(**c) for c in raw]
                logger.info(f"[VectorKB] Loaded {len(self._chunks)} chunks from {self._path}")
            except Exception as e:
                logger.warning(f"[VectorKB] Load failed: {e}. Starting fresh.")
                self._chunks = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        data = [asdict(c) for c in self._chunks]
        self._path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    async def add_document(
        self,
        document_id: str,
        text: str,
        embedder_fn: Any,  # async callable: text -> list[float]
        strategy: str = "sentence",
        metadata: dict | None = None,
    ) -> int:
        """
        Chunk a document, embed each chunk, and store to disk.

        Args:
            document_id : Unique identifier for this document.
            text        : Raw document text.
            embedder_fn : Async callable that takes a string and returns a vector.
            strategy    : "sentence" | "paragraph" | "fixed"
            metadata    : Optional metadata attached to all chunks.

        Returns:
            Number of chunks added.
        """
        # Remove existing chunks for this document_id (refresh)
        self._chunks = [c for c in self._chunks if c.document_id != document_id]

        if strategy == "sentence":
            passages = TextChunker.by_sentence(text)
        elif strategy == "paragraph":
            passages = TextChunker.by_paragraph(text)
        else:
            passages = TextChunker.by_fixed_size(text)

        logger.info(f"[VectorKB] Chunked doc={document_id!r} → {len(passages)} chunks via {strategy}")

        for i, passage in enumerate(passages):
            chunk_id = hashlib.md5(f"{document_id}:{i}:{passage}".encode()).hexdigest()[:16]
            embedding = await embedder_fn(passage)
            self._chunks.append(Chunk(
                chunk_id=chunk_id,
                document_id=document_id,
                text=passage,
                embedding=embedding,
                metadata=metadata or {},
            ))

        self._save()
        logger.info(f"[VectorKB] Stored {len(passages)} chunks for doc={document_id!r}")
        return len(passages)

    async def search(
        self,
        query: str,
        embedder_fn: Any,
        top_k: int = 3,
    ) -> list[tuple[Chunk, float]]:
        """
        Semantic search: embed query and return top-k most similar chunks.

        Returns:
            List of (Chunk, similarity_score) sorted by descending score.
        """
        if not self._chunks:
            logger.warning("[VectorKB] Knowledge base is empty. No results.")
            return []

        query_embedding = await embedder_fn(query)

        scored = []
        for chunk in self._chunks:
            if chunk.embedding:
                score = _cosine_similarity(query_embedding, chunk.embedding)
                scored.append((chunk, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = scored[:top_k]

        logger.debug(
            f"[VectorKB] Query={query[:60]!r} → top-{top_k} scores: "
            f"{[round(s, 3) for _, s in results]}"
        )
        return results

    def build_rag_context(
        self,
        results: list[tuple[Chunk, float]],
        min_score: float = 0.3,
    ) -> str:
        """
        Format search results into a context string for LLM injection.
        Only includes chunks above min_score threshold.
        """
        relevant = [(c, s) for c, s in results if s >= min_score]
        if not relevant:
            return ""

        parts = ["Relevant context from knowledge base:"]
        for i, (chunk, score) in enumerate(relevant, 1):
            parts.append(f"\n[Context {i} (relevance={score:.2f})]:\n{chunk.text}")

        return "\n".join(parts)

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @property
    def document_ids(self) -> set[str]:
        return {c.document_id for c in self._chunks}
