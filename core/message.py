"""
A2A-Style Message Contracts
=============================
Defines the communication protocol between agents.
Inspired by Google's Agent-to-Agent (A2A) protocol from Agentverse.

Key concepts:
  - AgentCard   : Machine-readable "Spirit Sigil" — describes an agent's capabilities
  - Message     : A task/communication envelope passed between agents
  - AgentResult : Standardized output from any agent invocation
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class MessageStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"
    BLOCKED   = "blocked"    # e.g. cooldown-blocked


class WorkflowType(str, Enum):
    SEQUENTIAL = "sequential"
    PARALLEL   = "parallel"
    LOOP       = "loop"
    DIRECT     = "direct"    # single-agent, no workflow wrapper


@dataclass
class AgentCard:
    """
    Public contract describing what an agent can do.
    Equivalent to an OpenAPI spec for an agent microservice.
    Fetched by the Orchestrator at runtime for service discovery.
    """
    name: str
    description: str
    capabilities: list[str]
    workflow_type: WorkflowType
    endpoint: str                           # e.g. "local://summarizer_agent"
    version: str = "1.0.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def matches_capability(self, capability: str) -> bool:
        """Check if this agent can handle a given capability string."""
        capability_lower = capability.lower()
        return any(
            capability_lower in cap.lower()
            for cap in self.capabilities
        )


@dataclass
class Message:
    """
    A2A-style envelope passed from orchestrator → agent (or agent → agent).
    Contains the task, sender context, and routing metadata.
    """
    content: str
    sender: str
    recipient: str
    id: str                  = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime      = field(default_factory=lambda: datetime.now(timezone.utc))
    status: MessageStatus    = MessageStatus.PENDING
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_id: str | None    = None          # for tracing delegation chains

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "sender": self.sender,
            "recipient": self.recipient,
            "content": self.content,
            "status": self.status.value,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "parent_id": self.parent_id,
        }


@dataclass
class AgentResult:
    """
    Standardized output from any agent invocation.
    The orchestrator always receives this, regardless of which agent ran.
    """
    agent_name: str
    output: str
    structured_output: dict[str, Any] | None = None
    status: MessageStatus    = MessageStatus.COMPLETED
    message_id: str          = field(default_factory=lambda: str(uuid.uuid4()))
    duration_ms: float       = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None        = None

    @property
    def success(self) -> bool:
        return self.status == MessageStatus.COMPLETED

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "output": self.output,
            "structured_output": self.structured_output,
            "status": self.status.value,
            "message_id": self.message_id,
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
        }


@dataclass
class Plan:
    """
    Output of the Planner Agent — describes how to decompose and execute a task.
    """
    task_id: str
    original_input: str
    subtasks: list[SubTask]
    workflow_type: WorkflowType
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def subtask_names(self) -> list[str]:
        return [s.name for s in self.subtasks]


@dataclass
class SubTask:
    """A single unit of work within a Plan."""
    name: str
    description: str
    required_capability: str
    input_data: str
    dependencies: list[str] = field(default_factory=list)   # names of prior subtasks
    metadata: dict[str, Any] = field(default_factory=dict)
