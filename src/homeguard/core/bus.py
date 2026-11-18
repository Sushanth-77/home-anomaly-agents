"""
MessageBus abstraction for HomeGuard.

Design rationale:
- Agents communicate exclusively through the bus — they never hold references
  to each other. This makes the system topology flexible (add/remove cameras
  at runtime) and testable (swap the bus for a recording/replaying stub).
- The abstract MessageBus interface means the asyncio implementation can be
  replaced by an MQTT or Redis Pub/Sub backend later without touching agents.
- Topic matching uses fnmatch patterns, so:
    "events/*"  → matches "events/cam_01", "events/cam_back"
    "events/cam_01" → exact match only
    "*"         → matches every topic (useful for a sniffer/logger)
- Handlers are async callables. publish() gathers all matching handlers
  concurrently (asyncio.gather). An exception in one handler is logged and
  does NOT cancel others — the bus is resilient to bad subscribers.
- The bus is injected into agents (not a singleton) so tests can create
  an isolated bus per test without teardown concerns.

Usage:
    bus = AsyncMessageBus()
    await bus.subscribe("events/*", my_handler)
    await bus.publish("events/cam_01", envelope)
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import TypeAlias

from homeguard.core.schemas import Envelope

logger = logging.getLogger(__name__)

# A handler is any async callable that accepts an Envelope and returns None.
Handler: TypeAlias = Callable[[Envelope], Awaitable[None]]


class MessageBus(ABC):
    """Abstract publish/subscribe message bus.

    All HomeGuard agents depend on this interface.
    Swap AsyncMessageBus for any other backend without touching agent code.
    """

    @abstractmethod
    async def publish(self, topic: str, envelope: Envelope) -> None:
        """Publish an envelope to a topic.

        All subscribers whose pattern matches 'topic' are called concurrently.
        Returns after all matching handlers have been awaited.
        """
        ...

    @abstractmethod
    async def subscribe(self, topic: str, handler: Handler) -> None:
        """Register 'handler' to receive envelopes published to 'topic'.

        'topic' may contain fnmatch wildcards:
            "events/*"  → all per-camera event topics
            "*"         → every topic
        Registering the same handler for the same topic twice is a no-op.
        """
        ...

    @abstractmethod
    async def unsubscribe(self, topic: str, handler: Handler) -> None:
        """Remove a previously registered handler.

        Silently ignores requests to unsubscribe a handler that was never
        registered (safe to call in cleanup code).
        """
        ...


class AsyncMessageBus(MessageBus):
    """In-process asyncio publish/subscribe bus.

    All publishing and subscribing happens in a single event loop.
    Thread-safe for the common case of agents running as asyncio tasks
    (all calls are from the same thread / event loop).

    If true multi-threading is needed later, replace with an MQTT or
    Redis backend that implements the same MessageBus interface.
    """

    def __init__(self) -> None:
        # pattern → list of handlers; defaultdict avoids key-existence checks.
        self._subscribers: defaultdict[str, list[Handler]] = defaultdict(list)

    async def publish(self, topic: str, envelope: Envelope) -> None:
        """Dispatch envelope to all handlers whose pattern matches topic.

        Matching is done with fnmatch so wildcard subscriptions work.
        All matching handlers are awaited concurrently via asyncio.gather.
        Exceptions from individual handlers are caught, logged, and do NOT
        propagate — the bus remains healthy even if a subscriber crashes.
        """
        handlers = self._matching_handlers(topic)
        if not handlers:
            logger.debug("bus: no subscribers for topic=%r", topic)
            return

        logger.debug("bus: publish topic=%r → %d handler(s)", topic, len(handlers))

        async def _safe_call(h: Handler) -> None:
            try:
                await h(envelope)
            except Exception:
                logger.exception(
                    "bus: handler %r raised an exception on topic=%r — continuing",
                    getattr(h, "__qualname__", repr(h)),
                    topic,
                )

        await asyncio.gather(*(_safe_call(h) for h in handlers))

    async def subscribe(self, topic: str, handler: Handler) -> None:
        """Register handler for topic pattern. Idempotent."""
        if handler not in self._subscribers[topic]:
            self._subscribers[topic].append(handler)
            logger.debug(
                "bus: subscribed %r to pattern=%r",
                getattr(handler, "__qualname__", repr(handler)),
                topic,
            )

    async def unsubscribe(self, topic: str, handler: Handler) -> None:
        """Remove handler from topic. Silent no-op if not found."""
        try:
            self._subscribers[topic].remove(handler)
            logger.debug(
                "bus: unsubscribed %r from pattern=%r",
                getattr(handler, "__qualname__", repr(handler)),
                topic,
            )
        except ValueError:
            pass  # handler was never registered — not an error

    def _matching_handlers(self, topic: str) -> list[Handler]:
        """Return all handlers whose subscription pattern matches topic.

        Uses fnmatch for pattern matching:
            pattern "events/*" matches "events/cam_01"
            pattern "*"        matches everything
            pattern "incidents" matches only "incidents"
        """
        matched: list[Handler] = []
        for pattern, handlers in self._subscribers.items():
            if fnmatch.fnmatch(topic, pattern):
                matched.extend(handlers)
        return matched

    def subscriber_count(self, topic: str) -> int:
        """Return the number of subscribers for an exact topic pattern.

        Useful in tests to assert that subscriptions were registered.
        """
        return len(self._subscribers.get(topic, []))
