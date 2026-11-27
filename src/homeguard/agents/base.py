"""
BaseAgent — shared lifecycle, logging, and bus integration for all agents.

Design rationale:
- Every agent (camera or coordinator) needs the same boilerplate:
  an agent_id for log context, a Clock for timestamps, a MessageBus
  for communication, and a clean start/stop lifecycle.
- Agents run as asyncio Tasks so they don't block each other. The
  _run_wrapper catches exceptions so one crashed agent never kills
  the event loop.
- Agents hold no references to each other — all inter-agent
  communication happens exclusively through the MessageBus.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod

from homeguard.core.bus import MessageBus
from homeguard.core.clock import Clock


class BaseAgent(ABC):
    """Abstract base for all HomeGuard agents.

    Subclasses implement _run(), which is awaited inside an asyncio Task.
    Call start() to launch the task, stop() to cancel it gracefully.

    Args:
        agent_id: Unique identifier used in logs and as the bus sender.
        bus:      Shared message bus (injected; not a singleton).
        clock:    Injected clock — never call time.time() inside agents.
    """

    def __init__(self, agent_id: str, bus: MessageBus, clock: Clock) -> None:
        self.agent_id = agent_id
        self._bus = bus
        self._clock = clock
        self._running: bool = False
        self._task: asyncio.Task[None] | None = None
        # Logger name includes agent_id so structured log parsing is easy.
        self._log = logging.getLogger(f"homeguard.agent.{agent_id}")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Launch the agent as a background asyncio Task.

        Idempotent: calling start() on an already-running agent logs a
        warning and returns without spawning a second task.
        """
        if self._running:
            self._log.warning("start() called but agent is already running — ignoring")
            return
        self._running = True
        self._task = asyncio.create_task(self._run_wrapper(), name=self.agent_id)
        self._log.info("started agent_id=%r", self.agent_id)

    async def stop(self) -> None:
        """Signal the agent to stop and await its task.

        Sets _running=False first so _run() can exit its own loop cleanly,
        then cancels the task to handle agents blocked on I/O or sleep.
        """
        self._log.info("stopping agent_id=%r", self.agent_id)
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._task = None
        self._log.info("stopped agent_id=%r", self.agent_id)

    @property
    def is_running(self) -> bool:
        """True if the agent task is active and not yet stopped."""
        return self._running and self._task is not None and not self._task.done()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _run_wrapper(self) -> None:
        """Wraps _run() to log exceptions without crashing the event loop."""
        try:
            await self._run()
        except asyncio.CancelledError:
            self._log.debug("agent task cancelled cleanly")
            raise  # must re-raise so asyncio marks the Task as cancelled
        except Exception:
            self._log.exception(
                "unhandled exception in agent agent_id=%r — task exiting", self.agent_id
            )

    @abstractmethod
    async def _run(self) -> None:
        """Main agent loop — implement in subclasses.

        Loop on `while self._running:` and exit cleanly when it goes False.
        The loop will also be cancelled by stop() if it blocks on I/O.
        """
        ...
