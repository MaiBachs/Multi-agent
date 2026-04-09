"""
Short-Term Memory Store
========================
In-process sliding-window conversation buffer.
Each session gets its own window. Thread-safe.

From Agentverse (Scholar/Data Engineer role):
  - Agents need context-aware answers based on recent interactions
  - Short-term = current session, sliding window of last N messages
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Iterator


@dataclass
class MemoryEntry:
    role: str          # "user" | "agent" | "system"
    content: str
    agent_name: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "agent_name": self.agent_name,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class ShortTermMemory:
    """
    Per-session sliding-window memory store.

    Usage:
        mem = ShortTermMemory(max_messages=20)
        mem.add("session-1", MemoryEntry(role="user", content="...", agent_name="planner"))
        history = mem.get_history("session-1")
        context = mem.build_context("session-1")  # ready for LLM
    """

    def __init__(self, max_messages: int = 20) -> None:
        self._max = max_messages
        self._sessions: dict[str, deque[MemoryEntry]] = {}
        self._lock = threading.Lock()

    def add(self, session_id: str, entry: MemoryEntry) -> None:
        """Add an entry to a session's memory, evicting oldest if full."""
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = deque(maxlen=self._max)
            self._sessions[session_id].append(entry)

    def get_history(self, session_id: str) -> list[MemoryEntry]:
        """Return all entries for a session (oldest first)."""
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def build_context(self, session_id: str) -> list[dict]:
        """
        Build an LLM-ready context list from session history.
        Returns [{"role": "user"|"assistant", "content": "..."}, ...]
        """
        entries = self.get_history(session_id)
        context = []
        for entry in entries:
            role = "user" if entry.role == "user" else "assistant"
            context.append({"role": role, "content": entry.content})
        return context

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def session_count(self) -> int:
        return len(self._sessions)

    def __iter__(self) -> Iterator[tuple[str, list[MemoryEntry]]]:
        with self._lock:
            return iter(
                {sid: list(buf) for sid, buf in self._sessions.items()}.items()
            )
