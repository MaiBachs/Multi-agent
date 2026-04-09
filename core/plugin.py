"""
Plugin System — Interceptor Pattern
=====================================
Plugins intercept agent execution without modifying agent code.
Inspired by Google ADK's Plugin/Callback system from the Agentverse codelab.

Registered plugins receive before_agent / after_agent hooks for EVERY agent.
This is the cleanest way to implement cross-cutting concerns:
  - Cooldown enforcement
  - Structured audit logging
  - Automatic retry
  - Rate limiting

Usage:
    runtime = Runtime(plugins=[CooldownPlugin(), LoggingPlugin()])
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

from core.message import AgentResult, Message, MessageStatus

logger = logging.getLogger(__name__)


# ── Base Plugin ──────────────────────────────────────────────────────────────

class BasePlugin(ABC):
    """
    All plugins inherit from this.
    Returning a non-None AgentResult from before_agent STOPS execution
    and returns that result directly (the Agentverse "intercept & block" pattern).
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    async def before_agent(
        self,
        agent_name: str,
        message: Message,
    ) -> AgentResult | None:
        """
        Called before agent execution.
        Return an AgentResult to block execution and use it as the response.
        Return None to allow execution to proceed.
        """
        return None

    async def after_agent(
        self,
        agent_name: str,
        message: Message,
        result: AgentResult,
    ) -> AgentResult:
        """
        Called after agent execution.
        May transform or annotate the result.
        Must return an AgentResult (modified or original).
        """
        return result


# ── Cooldown Plugin ──────────────────────────────────────────────────────────

class CooldownPlugin(BasePlugin):
    """
    Enforces a per-agent cooldown period.

    If an agent was invoked within the cooldown window, execution is
    BLOCKED and a descriptive message is returned — exactly as in the
    Agentverse earth_elemental cooldown callback pattern.

    Agents can opt out by being listed in `exempt_agents`.
    """

    def __init__(
        self,
        default_cooldown_seconds: float = 30.0,
        per_agent_cooldowns: dict[str, float] | None = None,
        exempt_agents: list[str] | None = None,
    ) -> None:
        self._default_cooldown = timedelta(seconds=default_cooldown_seconds)
        self._per_agent = {
            name: timedelta(seconds=secs)
            for name, secs in (per_agent_cooldowns or {}).items()
        }
        self._exempt = set(exempt_agents or ["planner_agent", "memory_agent", "merger_agent"])
        self._last_used: dict[str, dict] = {}   # {"time": datetime, "trace_id": str}
        self._lock = asyncio.Lock()

    @property
    def name(self) -> str:
        return "cooldown"

    def _cooldown_for(self, agent_name: str) -> timedelta:
        return self._per_agent.get(agent_name, self._default_cooldown)

    async def before_agent(
        self,
        agent_name: str,
        message: Message,
    ) -> AgentResult | None:
        if agent_name in self._exempt:
            return None

        # Extract trace_id from message for per-request cooldown tracking.
        # Agents within the SAME orchestration run (same trace_id) are never
        # blocked — cooldown only applies across DIFFERENT external requests.
        trace_id = message.metadata.get("trace_id", "")

        async with self._lock:
            last_record = self._last_used.get(agent_name)
            now = datetime.now(timezone.utc)
            cooldown = self._cooldown_for(agent_name)

            if last_record is not None:
                last_time: datetime = last_record["time"]
                last_trace: str = last_record["trace_id"]
                elapsed = now - last_time

                # Same trace = same orchestration run → always allow
                if trace_id and trace_id == last_trace:
                    logger.debug(
                        f"[CooldownPlugin] {agent_name} — same trace {trace_id[:8]}, skipping cooldown."
                    )
                    return None

                # Different trace → enforce cooldown
                if elapsed < cooldown:
                    remaining = int((cooldown - elapsed).total_seconds())
                    msg = (
                        f"Agent '{agent_name}' is on cooldown. "
                        f"Cannot invoke for another {remaining}s."
                    )
                    logger.warning(f"[CooldownPlugin] BLOCKED {agent_name} — {remaining}s remaining")
                    return AgentResult(
                        agent_name=agent_name,
                        output=msg,
                        status=MessageStatus.BLOCKED,
                        error=msg,
                    )

            # Stamp with current time AND trace_id
            self._last_used[agent_name] = {"time": now, "trace_id": trace_id}
            logger.debug(f"[CooldownPlugin] {agent_name} — stamped (trace={trace_id[:8]}), proceeds.")
            return None

    def reset(self, agent_name: str) -> None:
        """Manually clear cooldown for an agent (useful in tests)."""
        self._last_used.pop(agent_name, None)


# ── Logging Plugin ───────────────────────────────────────────────────────────

class LoggingPlugin(BasePlugin):
    """
    Structured JSON audit log for every agent invocation.
    Records: agent_name, input preview, output preview, duration_ms, status.
    """

    def __init__(self, log_level: int = logging.INFO) -> None:
        self._log_level = log_level
        self._start_times: dict[str, float] = {}

    @property
    def name(self) -> str:
        return "logging"

    async def before_agent(
        self,
        agent_name: str,
        message: Message,
    ) -> AgentResult | None:
        self._start_times[message.id] = time.perf_counter()
        log_entry = {
            "event": "agent_start",
            "agent": agent_name,
            "message_id": message.id,
            "sender": message.sender,
            "input_preview": message.content[:120],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.log(self._log_level, json.dumps(log_entry))
        return None

    async def after_agent(
        self,
        agent_name: str,
        message: Message,
        result: AgentResult,
    ) -> AgentResult:
        start = self._start_times.pop(message.id, time.perf_counter())
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        result.duration_ms = duration_ms

        log_entry = {
            "event": "agent_end",
            "agent": agent_name,
            "message_id": message.id,
            "status": result.status.value,
            "duration_ms": duration_ms,
            "output_preview": result.output[:120],
            "error": result.error,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.log(self._log_level, json.dumps(log_entry))
        return result


# ── Retry Plugin ─────────────────────────────────────────────────────────────

class RetryPlugin(BasePlugin):
    """
    Automatically retries failed agent invocations with exponential backoff.
    Does NOT retry BLOCKED (cooldown) results — only FAILED ones.
    """

    def __init__(self, max_retries: int = 3, backoff_factor: float = 2.0) -> None:
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self._retry_counts: dict[str, int] = defaultdict(int)

    @property
    def name(self) -> str:
        return "retry"

    async def after_agent(
        self,
        agent_name: str,
        message: Message,
        result: AgentResult,
    ) -> AgentResult:
        if result.status == MessageStatus.FAILED:
            count = self._retry_counts[message.id]
            if count < self.max_retries:
                wait = self.backoff_factor ** count
                logger.warning(
                    f"[RetryPlugin] {agent_name} FAILED (attempt {count+1}/{self.max_retries}). "
                    f"Retrying in {wait}s…"
                )
                await asyncio.sleep(wait)
                self._retry_counts[message.id] += 1
                # Signal to runtime to re-run (runtime checks this flag)
                result.metadata["_retry_requested"] = True
        else:
            self._retry_counts.pop(message.id, None)
        return result
