"""
Summoner — The Orchestrator Agent
===================================
Central strategist of the Agentverse system.

Key principles (from Architect codelab):
  - NEVER executes business logic itself
  - Discovers agents via the registry (AgentCard capability matching)
  - Delegates via A2A-style Messages
  - Chooses the right workflow (Sequential/Parallel/Loop) based on Plan
  - Applies plugins via the Runtime on all delegations

Flow:
  1. User input → PlannerAgent decomposes into SubTasks
  2. Summoner reads Plan, selects workflow type
  3. Dispatches SubTasks to appropriate Familiars
  4. Collects results → MergerAgent synthesizes
  5. Returns final AgentResult

"""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from core.message import (
    AgentCard, AgentResult, Message, MessageStatus,
    Plan, SubTask, WorkflowType
)
from core.plugin import BasePlugin, CooldownPlugin, LoggingPlugin
from core.registry import AgentRegistry, registry as global_registry
from core.runtime import Runtime
from workflows.engines import AgentTask, LoopWorkflow, ParallelWorkflow, SequentialWorkflow

logger = logging.getLogger(__name__)


class Summoner:
    """
    The Summoner Orchestrator.

    Responsibilities:
      - Accept a high-level task from the user
      - Delegate planning to PlannerAgent
      - Route subtasks through the appropriate workflow
      - Aggregate results through MergerAgent
      - Never execute business logic

    Usage:
        summoner = Summoner(agents, plugins=[LoggingPlugin(), CooldownPlugin()])
        result = await summoner.dispatch("Summarize and extract action items from: <text>")
    """

    def __init__(
        self,
        agents: dict[str, Any],      # {"planner": PlannerAgent, ...}
        plugins: list[BasePlugin] | None = None,
        agent_registry: AgentRegistry | None = None,
        name: str = "summoner",
    ) -> None:
        self.name = name
        self._agents = agents
        self._registry = agent_registry or global_registry
        self._runtime = Runtime(plugins=plugins or [LoggingPlugin(), CooldownPlugin()])

        # Wire up workflows (all share the same invoke function)
        self._sequential = SequentialWorkflow(invoke_fn=self._invoke_agent)
        self._parallel   = ParallelWorkflow(invoke_fn=self._invoke_agent)
        self._loop       = LoopWorkflow(invoke_fn=self._invoke_agent)

        logger.info(
            f"[Summoner] Initialized with {len(agents)} agents: {list(agents.keys())}"
        )

    # ── Internal: Agent Resolution & Invocation ────────────────────────────

    def _resolve_agent(self, agent_name: str) -> Any | None:
        """Resolve agent by exact name first, then by capability match."""
        # Direct lookup
        if agent_name in self._agents:
            return self._agents[agent_name]

        # Capability-based discovery (A2A pattern)
        card = self._registry.discover_first(agent_name)
        if card:
            return self._agents.get(card.name)

        logger.warning(f"[Summoner] No agent found for: {agent_name!r}")
        return None

    async def _invoke_agent(self, agent_name: str, message: Message) -> AgentResult:
        """
        Invoke an agent through the Runtime (plugin pipeline applied).
        This is the single invocation point — all agent calls go here.
        """
        agent = self._resolve_agent(agent_name)
        if agent is None:
            return AgentResult(
                agent_name=agent_name,
                output=f"No agent available for: {agent_name}",
                status=MessageStatus.FAILED,
                error=f"Agent not found: {agent_name}",
            )

        return await self._runtime.invoke(
            agent_fn=agent.run,
            message=message,
            agent_name=agent_name,
        )

    # ── Planning ───────────────────────────────────────────────────────────

    async def _plan(self, task: str, session_id: str, trace_id: str) -> Plan | None:
        """Delegate task decomposition to the PlannerAgent."""
        planner = self._agents.get("planner_agent") or self._agents.get("planner")
        if not planner:
            logger.warning("[Summoner] No PlannerAgent registered, using direct dispatch.")
            return None

        message = Message(
            content=task,
            sender=self.name,
            recipient="planner_agent",
            metadata={"session_id": session_id, "trace_id": trace_id},
        )

        result = await self._invoke_agent("planner_agent", message)

        if not result.success:
            logger.error(f"[Summoner] Planning failed: {result.error}")
            return None

        # Parse the plan JSON returned by PlannerAgent
        try:
            plan_data = json.loads(result.output)
            workflow_str = plan_data.get("workflow_type", "sequential")
            workflow_type = WorkflowType(workflow_str)
            subtasks = [
                SubTask(
                    name=st.get("name", f"task_{i}"),
                    description=st.get("description", ""),
                    required_capability=st.get("required_capability", ""),
                    input_data=st.get("input_data", task),
                )
                for i, st in enumerate(plan_data.get("subtasks", []))
            ]
            return Plan(
                task_id=str(uuid.uuid4()),
                original_input=task,
                subtasks=subtasks,
                workflow_type=workflow_type,
                metadata={"trace_id": trace_id},
            )
        except Exception as e:
            logger.warning(f"[Summoner] Could not parse plan JSON: {e}. Using default plan.")
            return None

    def _build_default_plan(self, task: str) -> Plan:
        """Fallback plan when PlannerAgent output cannot be parsed."""
        return Plan(
            task_id=str(uuid.uuid4()),
            original_input=task,
            subtasks=[
                SubTask(
                    name="summarize",
                    description="Summarize the input",
                    required_capability="summarization",
                    input_data=task,
                ),
                SubTask(
                    name="extract",
                    description="Extract action items",
                    required_capability="extraction",
                    input_data=task,
                ),
            ],
            workflow_type=WorkflowType.PARALLEL,
        )

    # ── Subtask → AgentTask resolution ────────────────────────────────────

    def _resolve_subtask_agent(self, subtask: SubTask) -> str:
        """
        Map a SubTask's required_capability to a registered agent name.
        Uses A2A capability-based discovery from the registry.
        """
        # Try exact name match first
        if subtask.name in self._agents:
            return subtask.name

        # Capability-based discovery
        card = self._registry.discover_first(subtask.required_capability)
        if card and card.name in self._agents:
            return card.name

        # Fallback: try by capability keywords
        capability_map = {
            "summariz": "summarizer_agent",
            "extract": "extractor_agent",
            "memory": "memory_agent",
            "plan": "planner_agent",
            "merg": "merger_agent",
        }
        cap_lower = subtask.required_capability.lower()
        for keyword, agent_name in capability_map.items():
            if keyword in cap_lower and agent_name in self._agents:
                return agent_name

        logger.warning(
            f"[Summoner] No agent matched capability={subtask.required_capability!r}. "
            f"Falling back to summarizer."
        )
        return list(self._agents.keys())[0]

    # ── Main Dispatch ──────────────────────────────────────────────────────

    async def dispatch(
        self,
        task: str,
        session_id: str = "default",
        max_loop_iterations: int = 3,
        skip_planning: bool = False,
    ) -> AgentResult:
        """
        Main entry point. Accepts a user-level task string and returns
        the final synthesized AgentResult.

        Args:
            task                : High-level task description.
            session_id          : Session identifier for memory continuity.
            max_loop_iterations : Hard cap for Loop workflow.
            skip_planning       : If True, use default parallel plan.
        """
        trace_id = str(uuid.uuid4())
        logger.info(
            f"[Summoner] dispatch() — task={task[:80]!r} "
            f"session={session_id} trace={trace_id[:8]}"
        )

        # ── Step 1: Plan ──────────────────────────────────────────────────
        if skip_planning:
            plan = self._build_default_plan(task)
        else:
            plan = await self._plan(task, session_id, trace_id)
            if not plan or not plan.subtasks:
                plan = self._build_default_plan(task)

        logger.info(
            f"[Summoner] Plan: workflow={plan.workflow_type.value}, "
            f"subtasks={plan.subtask_names}"
        )

        # ── Step 2: Build AgentTasks from Plan ────────────────────────────
        agent_tasks = [
            AgentTask(
                agent_name=self._resolve_subtask_agent(st),
                input_data=st.input_data or task,
                session_id=session_id,
                metadata={"trace_id": trace_id, "subtask": st.name},
            )
            for st in plan.subtasks
        ]

        # ── Step 3: Execute via appropriate workflow ───────────────────────
        if plan.workflow_type == WorkflowType.SEQUENTIAL:
            results = await self._sequential.run(agent_tasks, orchestrator_name=self.name)

        elif plan.workflow_type == WorkflowType.PARALLEL:
            results = await self._parallel.run(agent_tasks, orchestrator_name=self.name)

        elif plan.workflow_type == WorkflowType.LOOP:
            # Loop uses only the first subtask
            first_task = agent_tasks[0] if agent_tasks else AgentTask(
                agent_name="summarizer_agent", input_data=task
            )
            results = await self._loop.run(
                first_task,
                max_iterations=max_loop_iterations,
                orchestrator_name=self.name,
            )

        else:
            # DIRECT: single agent, no workflow wrapper
            first_task = agent_tasks[0]
            message = Message(
                content=first_task.input_data,
                sender=self.name,
                recipient=first_task.agent_name,
                metadata={"trace_id": trace_id, "session_id": session_id},
            )
            result = await self._invoke_agent(first_task.agent_name, message)
            return result

        # ── Step 4: Merge results ──────────────────────────────────────────
        return await self._merge_results(results, trace_id, session_id)

    async def _merge_results(
        self,
        results: list[AgentResult],
        trace_id: str,
        session_id: str,
    ) -> AgentResult:
        """
        Merge all agent outputs via MergerAgent.
        If no merger available or only one result, return directly.
        """
        successful = [r for r in results if r.success]
        failed = [r for r in results if not r.success]

        if failed:
            logger.warning(
                f"[Summoner] {len(failed)}/{len(results)} agents failed: "
                f"{[r.agent_name for r in failed]}"
            )

        if not successful:
            return AgentResult(
                agent_name=self.name,
                output="All agents failed. No output to merge.",
                status=MessageStatus.FAILED,
                error="Total failure across all agents",
                metadata={"trace_id": trace_id},
            )

        if len(successful) == 1:
            return successful[0]

        # Combine outputs for merger
        combined = "\n\n".join(
            f"[{r.agent_name}]:\n{r.output}" for r in successful
        )

        merger = self._agents.get("merger_agent")
        if not merger:
            # No merger — return concatenated output
            return AgentResult(
                agent_name=self.name,
                output=combined,
                status=MessageStatus.COMPLETED,
                metadata={"trace_id": trace_id, "merged": True, "agent_count": len(successful)},
            )

        merge_message = Message(
            content=combined,
            sender=self.name,
            recipient="merger_agent",
            metadata={"trace_id": trace_id, "session_id": session_id},
        )

        return await self._invoke_agent("merger_agent", merge_message)
