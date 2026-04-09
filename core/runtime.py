"""
Runtime Engine
===============
The Runtime wraps agent execution and applies all registered plugins.
Agents never interact with plugins directly — the runtime is the enforcement layer.

This mirrors Google ADK's runtime plugin attachment:
    a2a_app = to_a2a(root_agent, plugins=[CoolDownPlugin()])
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Awaitable

from core.message import AgentResult, Message, MessageStatus
from core.plugin import BasePlugin

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Type alias: an agent callable takes a Message and returns AgentResult
AgentCallable = Callable[[Message], Awaitable[AgentResult]]


class Runtime:
    """
    Execution engine that:
      1. Pipes a Message through all before_agent plugin hooks.
      2. Calls the agent function.
      3. Pipes the result through all after_agent plugin hooks (in reverse).
      4. Handles retry signals from RetryPlugin.

    Usage:
        runtime = Runtime(plugins=[LoggingPlugin(), CooldownPlugin()])
        result = await runtime.invoke(agent_fn, message)
    """

    def __init__(self, plugins: list[BasePlugin] | None = None) -> None:
        self.plugins: list[BasePlugin] = plugins or []
        logger.info(
            f"[Runtime] Initialized with plugins: {[p.name for p in self.plugins]}"
        )

    def add_plugin(self, plugin: BasePlugin) -> None:
        self.plugins.append(plugin)
        logger.info(f"[Runtime] Plugin added: {plugin.name}")

    async def invoke(
        self,
        agent_fn: AgentCallable,
        message: Message,
        *,
        agent_name: str,
        max_retries: int = 3,
    ) -> AgentResult:
        """
        Run agent_fn with full plugin pipeline applied.

        Args:
            agent_fn     : The async callable that runs the agent logic.
            message      : The A2A Message to process.
            agent_name   : Name used for plugin hooks and logging.
            max_retries  : Maximum retry attempts on failure.
        """
        attempts = 0

        while True:
            # ── Before hooks ──────────────────────────────────────
            for plugin in self.plugins:
                intercept = await plugin.before_agent(agent_name, message)
                if intercept is not None:
                    # Plugin blocked execution — return immediately
                    logger.debug(
                        f"[Runtime] Plugin '{plugin.name}' intercepted {agent_name}, "
                        f"status={intercept.status.value}"
                    )
                    return intercept

            # ── Agent execution ───────────────────────────────────
            try:
                result = await agent_fn(message)
            except Exception as exc:
                logger.error(f"[Runtime] Agent '{agent_name}' raised exception: {exc}", exc_info=True)
                result = AgentResult(
                    agent_name=agent_name,
                    output=f"Agent failed: {exc}",
                    status=MessageStatus.FAILED,
                    error=str(exc),
                )

            # ── After hooks (reverse order) ───────────────────────
            for plugin in reversed(self.plugins):
                result = await plugin.after_agent(agent_name, message, result)

            # ── Retry logic ───────────────────────────────────────
            if (
                result.status == MessageStatus.FAILED
                and result.metadata.get("_retry_requested")
                and attempts < max_retries
            ):
                attempts += 1
                result.metadata.pop("_retry_requested", None)
                logger.warning(
                    f"[Runtime] Retrying '{agent_name}' — attempt {attempts}/{max_retries}"
                )
                continue

            return result
