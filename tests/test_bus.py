"""
Tests for the MessageBus abstraction: AsyncMessageBus.

Covers:
- Basic publish → handler delivery
- Multiple subscribers on same pattern
- fnmatch wildcard matching ("events/*", "*")
- Exact-topic match only (no cross-contamination)
- Idempotent subscribe (duplicate registration is a no-op)
- Unsubscribe removes handler; re-publish does not reach it
- Error in one handler does not cancel other handlers
- Concurrent publishers (asyncio.gather) all deliver correctly
- Handler receives the exact Envelope that was published (identity check)
"""

from __future__ import annotations

from datetime import UTC, datetime

from homeguard.core.bus import AsyncMessageBus, Handler
from homeguard.core.schemas import Envelope, Event, EventType

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(tz=UTC)


def _make_envelope(camera_id: str = "cam_01", topic: str | None = None) -> Envelope:
    ev = Event(
        camera_id=camera_id,
        event_type=EventType.LOITERING,
        score=0.5,
        timestamp=_utcnow(),
    )
    return Envelope.from_event(ev, sender="test", sent_at=_utcnow())


def _collector() -> tuple[list[Envelope], Handler]:
    """Return (received list, async handler) that appends every envelope."""
    received: list[Envelope] = []

    async def handler(env: Envelope) -> None:
        received.append(env)

    return received, handler


# ---------------------------------------------------------------------------
# Basic subscribe / publish
# ---------------------------------------------------------------------------


class TestBasicPubSub:
    async def test_subscribed_handler_receives_message(self) -> None:
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/cam_01", handler)
        env = _make_envelope()
        await bus.publish("events/cam_01", env)
        assert len(received) == 1
        assert received[0] is env  # same object — no copying

    async def test_unsubscribed_topic_delivers_nothing(self) -> None:
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/cam_01", handler)
        await bus.publish("incidents", _make_envelope())
        assert received == []

    async def test_multiple_handlers_same_topic_all_called(self) -> None:
        bus = AsyncMessageBus()
        r1, h1 = _collector()
        r2, h2 = _collector()
        await bus.subscribe("events/cam_01", h1)
        await bus.subscribe("events/cam_01", h2)
        await bus.publish("events/cam_01", _make_envelope())
        assert len(r1) == 1
        assert len(r2) == 1

    async def test_multiple_publishes_accumulate(self) -> None:
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/cam_01", handler)
        for _ in range(5):
            await bus.publish("events/cam_01", _make_envelope())
        assert len(received) == 5


# ---------------------------------------------------------------------------
# Topic matching (fnmatch wildcards)
# ---------------------------------------------------------------------------


class TestTopicMatching:
    async def test_wildcard_star_matches_subtopic(self) -> None:
        """'events/*' must match 'events/cam_01' and 'events/cam_back'."""
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/*", handler)
        await bus.publish("events/cam_01", _make_envelope("cam_01"))
        await bus.publish("events/cam_back", _make_envelope("cam_back"))
        assert len(received) == 2

    async def test_wildcard_star_does_not_match_root(self) -> None:
        """'events/*' must NOT match bare 'events'."""
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/*", handler)
        await bus.publish("events", _make_envelope())
        assert received == []

    async def test_global_wildcard_matches_everything(self) -> None:
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("*", handler)
        await bus.publish("events/cam_01", _make_envelope())
        await bus.publish("incidents", _make_envelope())
        await bus.publish("health/cam_01", _make_envelope())
        assert len(received) == 3

    async def test_exact_match_does_not_receive_other_cameras(self) -> None:
        """Subscriber on 'events/cam_01' must not receive 'events/cam_02'."""
        bus = AsyncMessageBus()
        r1, h1 = _collector()
        r2, h2 = _collector()
        await bus.subscribe("events/cam_01", h1)
        await bus.subscribe("events/cam_02", h2)
        await bus.publish("events/cam_01", _make_envelope("cam_01"))
        assert len(r1) == 1
        assert r2 == []

    async def test_overlapping_subscriptions_handler_called_once_per_match(self) -> None:
        """If a handler is registered for two patterns that both match,
        it is called once per matching pattern (expected behaviour)."""
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/*", handler)
        await bus.subscribe("*", handler)
        await bus.publish("events/cam_01", _make_envelope())
        # Both patterns match → handler called twice
        assert len(received) == 2


# ---------------------------------------------------------------------------
# Idempotent subscribe / unsubscribe
# ---------------------------------------------------------------------------


class TestSubscriptionManagement:
    async def test_duplicate_subscribe_is_no_op(self) -> None:
        """Registering the same handler for the same topic twice must not
        result in the handler being called twice."""
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/cam_01", handler)
        await bus.subscribe("events/cam_01", handler)  # duplicate
        await bus.publish("events/cam_01", _make_envelope())
        assert len(received) == 1

    async def test_unsubscribe_stops_delivery(self) -> None:
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/cam_01", handler)
        await bus.publish("events/cam_01", _make_envelope())
        assert len(received) == 1

        await bus.unsubscribe("events/cam_01", handler)
        await bus.publish("events/cam_01", _make_envelope())
        assert len(received) == 1  # still 1 — second publish not received

    async def test_unsubscribe_nonexistent_handler_is_silent(self) -> None:
        """Unsubscribing a handler that was never registered must not raise."""
        bus = AsyncMessageBus()
        _, handler = _collector()
        await bus.unsubscribe("events/cam_01", handler)  # should not raise

    async def test_unsubscribe_one_of_two_handlers(self) -> None:
        """Only the unsubscribed handler should stop receiving."""
        bus = AsyncMessageBus()
        r1, h1 = _collector()
        r2, h2 = _collector()
        await bus.subscribe("events/cam_01", h1)
        await bus.subscribe("events/cam_01", h2)

        await bus.unsubscribe("events/cam_01", h1)
        await bus.publish("events/cam_01", _make_envelope())
        assert r1 == []
        assert len(r2) == 1

    async def test_subscriber_count(self) -> None:
        bus = AsyncMessageBus()
        _, h1 = _collector()
        _, h2 = _collector()
        assert bus.subscriber_count("events/cam_01") == 0
        await bus.subscribe("events/cam_01", h1)
        assert bus.subscriber_count("events/cam_01") == 1
        await bus.subscribe("events/cam_01", h2)
        assert bus.subscriber_count("events/cam_01") == 2
        await bus.unsubscribe("events/cam_01", h1)
        assert bus.subscriber_count("events/cam_01") == 1


# ---------------------------------------------------------------------------
# Error resilience
# ---------------------------------------------------------------------------


class TestErrorResilience:
    async def test_failing_handler_does_not_block_other_handlers(self) -> None:
        """An exception in one handler must not prevent other handlers from running."""
        bus = AsyncMessageBus()
        received, good_handler = _collector()

        async def bad_handler(env: Envelope) -> None:
            raise RuntimeError("simulated crash")

        await bus.subscribe("events/cam_01", bad_handler)
        await bus.subscribe("events/cam_01", good_handler)
        # Must not raise — bad_handler exception is caught and logged
        await bus.publish("events/cam_01", _make_envelope())
        assert len(received) == 1  # good_handler still ran

    async def test_multiple_failing_handlers_bus_survives(self) -> None:
        """Even if all handlers fail, the bus must remain usable."""
        bus = AsyncMessageBus()

        async def boom(_: Envelope) -> None:
            raise ValueError("boom")

        await bus.subscribe("events/cam_01", boom)
        # Three publishes — none should raise
        for _ in range(3):
            await bus.publish("events/cam_01", _make_envelope())


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


class TestConcurrency:
    async def test_concurrent_publishers_all_deliver(self) -> None:
        """N concurrent publish() calls on different topics must all deliver."""
        import asyncio

        bus = AsyncMessageBus()
        received: dict[str, list[Envelope]] = {"cam_01": [], "cam_02": [], "cam_03": []}

        for cam_id in received:

            async def make_handler(cid: str) -> None:
                async def _h(env: Envelope) -> None:
                    received[cid].append(env)

                await bus.subscribe(f"events/{cid}", _h)

            await make_handler(cam_id)

        envs = [_make_envelope(cam_id) for cam_id in received]
        publishes = [
            bus.publish(f"events/{cam_id}", env) for cam_id, env in zip(received, envs, strict=True)
        ]
        await asyncio.gather(*publishes)

        for cam_id, msgs in received.items():
            assert len(msgs) == 1, f"{cam_id} expected 1 message, got {len(msgs)}"

    async def test_wildcard_subscriber_receives_all_concurrent_publishes(self) -> None:
        """A '*' subscriber must receive every message from concurrent publishers."""
        import asyncio

        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("*", handler)

        n_cameras = 10
        publishes = [
            bus.publish(f"events/cam_{i:02d}", _make_envelope(f"cam_{i:02d}"))
            for i in range(n_cameras)
        ]
        await asyncio.gather(*publishes)
        assert len(received) == n_cameras


# ---------------------------------------------------------------------------
# Envelope identity
# ---------------------------------------------------------------------------


class TestEnvelopeIdentity:
    async def test_handler_receives_exact_envelope_object(self) -> None:
        """The bus must not copy or transform the envelope."""
        bus = AsyncMessageBus()
        received, handler = _collector()
        await bus.subscribe("events/cam_01", handler)
        env = _make_envelope()
        await bus.publish("events/cam_01", env)
        assert received[0] is env

    async def test_two_subscribers_receive_same_envelope_object(self) -> None:
        """Both subscribers must receive the same envelope object (not copies)."""
        bus = AsyncMessageBus()
        r1, h1 = _collector()
        r2, h2 = _collector()
        await bus.subscribe("events/cam_01", h1)
        await bus.subscribe("events/cam_01", h2)
        env = _make_envelope()
        await bus.publish("events/cam_01", env)
        assert r1[0] is env
        assert r2[0] is env
