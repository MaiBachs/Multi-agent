"""
Agent Registry — Service Discovery Layer
==========================================
Agents register their AgentCard on startup.
The Orchestrator queries the registry to discover which agent
can handle a given capability — just like A2A service discovery
without HTTP overhead for local deployments.
"""

from __future__ import annotations

import logging
from threading import Lock
from typing import Iterator

from core.message import AgentCard

logger = logging.getLogger(__name__)


class AgentRegistry:
    """
    In-process agent registry.

    In the Agentverse pattern this mirrors the Agent Card discovery
    mechanism:  agent.well-known/agent.json  — but locally, agents
    register directly into this singleton on import/startup.
    """

    def __init__(self) -> None:
        self._cards: dict[str, AgentCard] = {}
        self._lock = Lock()

    # ── Registration ──────────────────────────────────────────────

    def register(self, card: AgentCard) -> None:
        """Register an agent's card. Overwrites if name already exists."""
        with self._lock:
            self._cards[card.name] = card
            logger.info(f"[Registry] Registered agent: {card.name!r} | caps={card.capabilities}")

    def unregister(self, name: str) -> None:
        with self._lock:
            removed = self._cards.pop(name, None)
            if removed:
                logger.info(f"[Registry] Unregistered agent: {name!r}")

    # ── Discovery ─────────────────────────────────────────────────

    def get(self, name: str) -> AgentCard | None:
        """Fetch a card by exact agent name."""
        return self._cards.get(name)

    def discover(self, capability: str) -> list[AgentCard]:
        """
        Find all agents that advertise the given capability.
        This is the core of A2A-style service discovery.
        """
        matches = [
            card for card in self._cards.values()
            if card.matches_capability(capability)
        ]
        logger.debug(
            f"[Registry] Discovered {len(matches)} agent(s) for capability={capability!r}: "
            f"{[c.name for c in matches]}"
        )
        return matches

    def discover_first(self, capability: str) -> AgentCard | None:
        """Return the first matching agent card, or None."""
        results = self.discover(capability)
        return results[0] if results else None

    def all_cards(self) -> list[AgentCard]:
        """Return all registered agent cards."""
        with self._lock:
            return list(self._cards.values())

    def __iter__(self) -> Iterator[AgentCard]:
        return iter(self._cards.values())

    def __len__(self) -> int:
        return len(self._cards)

    def __repr__(self) -> str:
        names = list(self._cards.keys())
        return f"AgentRegistry(agents={names})"


# Global singleton — import and use directly
registry = AgentRegistry()
