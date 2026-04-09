"""
Observability Module — SRE/Guardian Pattern
=============================================
Implements deep observability as required by the DevOps/SRE codelab:

  - Trace ID propagation across agent calls
  - Prometheus-compatible metrics (counters, histograms, gauges)
  - Structured JSON logging with trace context
  - Health check interface

These are the same patterns the Guardian codelab describes:
  "Establish deep observability into services by scraping custom
   Prometheus metrics with a sidecar container."
   "View the entire lifecycle of a request using Cloud Trace."

Usage:
    from core.observability import metrics, Tracer, setup_logging

    setup_logging(level="INFO")
    tracer = Tracer()
    with tracer.span("my_operation") as span:
        span.add_event("started processing")
        # ... do work ...
"""

from __future__ import annotations

import json
import logging
import time
import threading
import uuid
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator


# ── Metrics Registry ─────────────────────────────────────────────────────────

class Counter:
    """Thread-safe counter metric."""
    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description
        self._value = 0.0
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    @property
    def value(self) -> float:
        return self._value

    def to_prometheus(self) -> str:
        return (
            f"# HELP {self.name} {self.description}\n"
            f"# TYPE {self.name} counter\n"
            f"{self.name} {self._value}\n"
        )


class Gauge:
    """Thread-safe gauge metric (can go up and down)."""
    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description
        self._value = 0.0
        self._lock = threading.Lock()

    def set(self, value: float) -> None:
        with self._lock:
            self._value = value

    def inc(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value += amount

    def dec(self, amount: float = 1.0) -> None:
        with self._lock:
            self._value -= amount

    @property
    def value(self) -> float:
        return self._value

    def to_prometheus(self) -> str:
        return (
            f"# HELP {self.name} {self.description}\n"
            f"# TYPE {self.name} gauge\n"
            f"{self.name} {self._value}\n"
        )


class Histogram:
    """Simple histogram — tracks count, sum, and bucket distribution."""

    BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]

    def __init__(self, name: str, description: str) -> None:
        self.name = name
        self.description = description
        self._count = 0
        self._sum = 0.0
        self._buckets: dict[float, int] = {b: 0 for b in self.BUCKETS}
        self._lock = threading.Lock()

    def observe(self, value: float) -> None:
        with self._lock:
            self._count += 1
            self._sum += value
            for b in self.BUCKETS:
                if value <= b:
                    self._buckets[b] += 1

    def to_prometheus(self) -> str:
        lines = [
            f"# HELP {self.name} {self.description}",
            f"# TYPE {self.name} histogram",
        ]
        for b, count in self._buckets.items():
            lines.append(f'{self.name}_bucket{{le="{b}"}} {count}')
        lines.append(f'{self.name}_bucket{{le="+Inf"}} {self._count}')
        lines.append(f"{self.name}_sum {self._sum}")
        lines.append(f"{self.name}_count {self._count}")
        return "\n".join(lines) + "\n"


class MetricsRegistry:
    """Central registry for all metrics. Produces /metrics output."""

    def __init__(self) -> None:
        self._counters: dict[str, Counter] = {}
        self._gauges: dict[str, Gauge] = {}
        self._histograms: dict[str, Histogram] = {}

    def counter(self, name: str, description: str = "") -> Counter:
        if name not in self._counters:
            self._counters[name] = Counter(name, description)
        return self._counters[name]

    def gauge(self, name: str, description: str = "") -> Gauge:
        if name not in self._gauges:
            self._gauges[name] = Gauge(name, description)
        return self._gauges[name]

    def histogram(self, name: str, description: str = "") -> Histogram:
        if name not in self._histograms:
            self._histograms[name] = Histogram(name, description)
        return self._histograms[name]

    def generate_prometheus(self) -> str:
        """Render all metrics in Prometheus text format."""
        parts = []
        for c in self._counters.values():
            parts.append(c.to_prometheus())
        for g in self._gauges.values():
            parts.append(g.to_prometheus())
        for h in self._histograms.values():
            parts.append(h.to_prometheus())
        return "\n".join(parts)


# ── Global Metrics ─────────────────────────────────────────────────────────

metrics = MetricsRegistry()

# Pre-register system-wide metrics
agent_requests_total = metrics.counter(
    "agent_requests_total",
    "Total number of agent invocations"
)
agent_errors_total = metrics.counter(
    "agent_errors_total",
    "Total number of failed agent invocations"
)
agent_blocked_total = metrics.counter(
    "agent_blocked_total",
    "Total number of cooldown-blocked agent invocations"
)
agent_duration_seconds = metrics.histogram(
    "agent_duration_seconds",
    "Agent invocation duration in seconds"
)
active_sessions = metrics.gauge(
    "active_sessions_total",
    "Currently active user sessions"
)
system_uptime = metrics.gauge(
    "system_uptime_seconds",
    "System uptime in seconds"
)

_start_time = time.time()


def update_uptime() -> None:
    system_uptime.set(time.time() - _start_time)


# ── Distributed Tracing ───────────────────────────────────────────────────────

@dataclass
class Span:
    """
    A single traced operation.
    Mirrors Cloud Trace's span model from the SRE codelab.
    """
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    trace_id: str = ""
    name: str = ""
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None
    events: list[dict[str, Any]] = field(default_factory=list)
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "OK"

    def add_event(self, name: str, **attrs) -> None:
        self.events.append({
            "name": name,
            "time": datetime.now(timezone.utc).isoformat(),
            **attrs,
        })

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def end(self, status: str = "OK") -> None:
        self.end_time = time.perf_counter()
        self.status = status

    @property
    def duration_ms(self) -> float:
        end = self.end_time or time.perf_counter()
        return round((end - self.start_time) * 1000, 2)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "name": self.name,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "events": self.events,
            "attributes": self.attributes,
        }


class Tracer:
    """
    Lightweight distributed tracer.
    Propagates trace_id across agent hops.
    Stores completed spans for inspection/export.
    """

    def __init__(self) -> None:
        self._traces: dict[str, list[Span]] = defaultdict(list)
        self._lock = threading.Lock()

    @contextmanager
    def span(self, name: str, trace_id: str | None = None) -> Iterator[Span]:
        """Context manager for tracing an operation."""
        active_trace_id = trace_id or str(uuid.uuid4())
        s = Span(name=name, trace_id=active_trace_id)
        try:
            yield s
        except Exception as exc:
            s.status = "ERROR"
            s.add_event("exception", error=str(exc))
            raise
        finally:
            s.end()
            with self._lock:
                self._traces[active_trace_id].append(s)
            logger = logging.getLogger("tracer")
            logger.debug(json.dumps(s.to_dict()))

    def get_trace(self, trace_id: str) -> list[Span]:
        return self._traces.get(trace_id, [])

    def all_traces(self) -> dict[str, list[Span]]:
        with self._lock:
            return dict(self._traces)


# Global tracer instance
tracer = Tracer()


# ── Structured Logging Setup ──────────────────────────────────────────────────

class StructuredFormatter(logging.Formatter):
    """
    Emits log records as JSON — matches Cloud Logging / structlog format
    as described in the SRE codelab for deep observability.
    """

    def format(self, record: logging.LogRecord) -> str:
        # Try to parse the message as JSON (from our plugin.py)
        try:
            msg = json.loads(record.getMessage())
        except (json.JSONDecodeError, TypeError):
            msg = record.getMessage()

        entry = {
            "severity": record.levelname,
            "logger": record.name,
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "message": msg,
        }
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def setup_logging(level: str = "INFO", format_type: str = "json") -> None:
    """
    Configure global logging.

    Args:
        level      : Logging level (DEBUG/INFO/WARNING/ERROR)
        format_type: "json" for structured, "text" for human-readable
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    if format_type == "json":
        formatter: logging.Formatter = StructuredFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
            datefmt="%H:%M:%S",
        )

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(log_level)

    # Quiet noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
