"""
Workflow Engines
=================
Implements Sequential, Parallel, and Loop workflow patterns
as described in the Agentverse Summoner codelab.

Each workflow takes a list of AgentTask specs and returns results.
Agents are resolved from the registry and invoked via the Runtime.

When to use each:
  Sequential : Tasks have data dependencies (step N needs step N-1's output)
  Parallel   : Tasks are independent, run concurrently for speed (fan-out/fan-in)
  Loop       : Iterative refinement until a condition is met or max iterations
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

from core.message import AgentResult, Message, MessageStatus

logger = logging.getLogger(__name__)


@dataclass
class AgentTask:
    """A unit of work delegated to a specific agent."""
    agent_name: str
    input_data: str
    session_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# Type alias for agent invoke function
InvokeFn = Callable[[str, Message], Awaitable[AgentResult]]


# ── Sequential Workflow ─────────────────────────────────────────────────────

class SequentialWorkflow:
    """
    Runs tasks one after another.
    The output of step N is appended to the input of step N+1.

    Agentverse pattern: Fire Elemental — precise two-part combo.
    Real-world: Invoice processing → validate → pay → log
    """

    def __init__(self, invoke_fn: InvokeFn) -> None:
        self._invoke = invoke_fn

    async def run(
        self,
        tasks: list[AgentTask],
        orchestrator_name: str = "orchestrator",
    ) -> list[AgentResult]:
        """
        Execute tasks sequentially, threading output forward.

        Args:
            tasks           : Ordered list of tasks to execute.
            orchestrator_name: Name used as message sender.

        Returns:
            List of AgentResult in execution order.
        """
        results: list[AgentResult] = []
        accumulated_context = ""

        logger.info(f"[Sequential] Starting {len(tasks)}-step workflow")

        for i, task in enumerate(tasks):
            combined_input = task.input_data
            if accumulated_context:
                combined_input = (
                    f"Context from previous steps:\n{accumulated_context}\n\n"
                    f"Current task:\n{task.input_data}"
                )

            message = Message(
                content=combined_input,
                sender=orchestrator_name,
                recipient=task.agent_name,
                metadata={**task.metadata, "step": i, "workflow": "sequential"},
            )

            logger.info(f"[Sequential] Step {i+1}/{len(tasks)} → {task.agent_name}")
            result = await self._invoke(task.agent_name, message)
            results.append(result)

            if result.success:
                accumulated_context += f"\n[{task.agent_name}]: {result.output}"
            else:
                logger.warning(
                    f"[Sequential] Step {i+1} FAILED ({task.agent_name}): {result.error}. "
                    "Continuing with empty context."
                )

        logger.info(f"[Sequential] Completed. {sum(r.success for r in results)}/{len(results)} succeeded.")
        return results


# ── Parallel Workflow ────────────────────────────────────────────────────────

class ParallelWorkflow:
    """
    Runs all tasks concurrently via asyncio.gather (fan-out).
    Results are returned in the original task order.

    Agentverse pattern: Water Elemental — simultaneous multi-pronged assault.
    Real-world: Customer onboarding — credit check + ID verify + CRM lookup simultaneously.
    """

    def __init__(self, invoke_fn: InvokeFn, max_concurrent: int = 5) -> None:
        self._invoke = invoke_fn
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def _invoke_with_limit(self, task: AgentTask, msg: Message, idx: int) -> AgentResult:
        async with self._semaphore:
            logger.info(f"[Parallel] Launching task {idx+1} → {task.agent_name}")
            return await self._invoke(task.agent_name, msg)

    async def run(
        self,
        tasks: list[AgentTask],
        orchestrator_name: str = "orchestrator",
    ) -> list[AgentResult]:
        """
        Execute all tasks concurrently and return results in order.
        """
        logger.info(f"[Parallel] Fanning out {len(tasks)} tasks concurrently")

        messages = [
            Message(
                content=task.input_data,
                sender=orchestrator_name,
                recipient=task.agent_name,
                metadata={**task.metadata, "step": i, "workflow": "parallel"},
            )
            for i, task in enumerate(tasks)
        ]

        coroutines = [
            self._invoke_with_limit(task, msg, i)
            for i, (task, msg) in enumerate(zip(tasks, messages))
        ]

        results = await asyncio.gather(*coroutines, return_exceptions=False)

        succeeded = sum(1 for r in results if r.success)
        logger.info(f"[Parallel] All done. {succeeded}/{len(results)} succeeded.")
        return list(results)


# ── Loop Workflow ────────────────────────────────────────────────────────────

class LoopWorkflow:
    """
    Iteratively runs a task until a stop condition or max iterations.
    State is carried forward between iterations.

    Agentverse pattern: Earth Elemental — siege engine building pressure.
    Real-world: Campaign optimization loop, quality refinement, retry-until-pass.
    """

    def __init__(self, invoke_fn: InvokeFn) -> None:
        self._invoke = invoke_fn

    async def run(
        self,
        task: AgentTask,
        max_iterations: int = 5,
        stop_condition: Callable[[AgentResult], bool] | None = None,
        orchestrator_name: str = "orchestrator",
    ) -> list[AgentResult]:
        """
        Run a task repeatedly, accumulating state.

        Args:
            task           : The task to repeat.
            max_iterations : Hard limit on iterations.
            stop_condition : Optional function(result) → bool. If True, stop early.
            orchestrator_name: Sender name.

        Returns:
            List of AgentResult — one per iteration.
        """
        results: list[AgentResult] = []
        accumulated_state = ""

        logger.info(f"[Loop] Starting loop for {task.agent_name}, max={max_iterations}")

        for iteration in range(max_iterations):
            loop_input = task.input_data
            if accumulated_state:
                loop_input = (
                    f"Iteration {iteration}. Accumulated state:\n{accumulated_state}\n\n"
                    f"Task:\n{task.input_data}"
                )

            message = Message(
                content=loop_input,
                sender=orchestrator_name,
                recipient=task.agent_name,
                metadata={
                    **task.metadata,
                    "iteration": iteration,
                    "max_iterations": max_iterations,
                    "workflow": "loop",
                },
            )

            logger.info(f"[Loop] Iteration {iteration+1}/{max_iterations} → {task.agent_name}")
            result = await self._invoke(task.agent_name, message)
            results.append(result)

            if result.success:
                accumulated_state += f"\n[Iter {iteration+1}]: {result.output}"

            # Check stop condition
            if stop_condition and stop_condition(result):
                logger.info(f"[Loop] Stop condition met at iteration {iteration+1}. Halting.")
                break

        logger.info(f"[Loop] Completed {len(results)} iterations for {task.agent_name}")
        return results
