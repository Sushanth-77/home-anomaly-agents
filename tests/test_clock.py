"""
Tests for the Clock abstraction: RealClock and SimulatedClock.

Key properties tested:
- RealClock returns UTC-aware datetimes close to wall time.
- SimulatedClock starts at the given time and only moves when advance() / set_time() called.
- advance() accepts seconds and timedelta kwargs.
- Determinism: two SimulatedClocks with the same start produce the same sequence.
- Thread-safety: concurrent advance() calls don't corrupt the internal state.
- Naive datetime rejection on construction and set_time().
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

import pytest

from homeguard.core.clock import Clock, RealClock, SimulatedClock

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

START = datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Clock interface / RealClock
# ---------------------------------------------------------------------------


class TestRealClock:
    def test_isinstance_clock(self) -> None:
        assert isinstance(RealClock(), Clock)

    def test_returns_utc_aware(self) -> None:
        t = RealClock().now()
        assert t.tzinfo is not None

    def test_monotonically_increasing(self) -> None:
        """Two successive calls should return non-decreasing times."""
        clock = RealClock()
        t1 = clock.now()
        t2 = clock.now()
        assert t2 >= t1

    def test_close_to_wall_time(self) -> None:
        """RealClock should be within 1 second of actual wall time."""
        import datetime as dt

        clock = RealClock()
        wall = dt.datetime.now(tz=UTC)
        diff = abs((clock.now() - wall).total_seconds())
        assert diff < 1.0


# ---------------------------------------------------------------------------
# SimulatedClock
# ---------------------------------------------------------------------------


class TestSimulatedClock:
    def test_isinstance_clock(self) -> None:
        assert isinstance(SimulatedClock(), Clock)

    def test_default_start(self) -> None:
        """Default start is 2024-01-01T00:00:00Z."""
        clock = SimulatedClock()
        assert clock.now() == datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)

    def test_custom_start(self) -> None:
        clock = SimulatedClock(start=START)
        assert clock.now() == START

    def test_naive_start_raises(self) -> None:
        with pytest.raises(ValueError, match="UTC-aware"):
            SimulatedClock(start=datetime(2024, 1, 1))  # naive

    def test_now_does_not_advance_automatically(self) -> None:
        """Calling now() twice must return the same value."""
        clock = SimulatedClock(start=START)
        t1 = clock.now()
        t2 = clock.now()
        assert t1 == t2

    # -- advance() -----------------------------------------------------------

    def test_advance_seconds(self) -> None:
        clock = SimulatedClock(start=START)
        clock.advance(seconds=30)
        assert clock.now() == START + timedelta(seconds=30)

    def test_advance_minutes(self) -> None:
        clock = SimulatedClock(start=START)
        clock.advance(minutes=5)
        assert clock.now() == START + timedelta(minutes=5)

    def test_advance_hours(self) -> None:
        clock = SimulatedClock(start=START)
        clock.advance(hours=2)
        assert clock.now() == START + timedelta(hours=2)

    def test_advance_combined(self) -> None:
        clock = SimulatedClock(start=START)
        clock.advance(hours=1, minutes=30, seconds=15)
        expected = START + timedelta(hours=1, minutes=30, seconds=15)
        assert clock.now() == expected

    def test_advance_accumulates(self) -> None:
        """Multiple advance() calls must stack correctly."""
        clock = SimulatedClock(start=START)
        clock.advance(seconds=10)
        clock.advance(seconds=20)
        assert clock.now() == START + timedelta(seconds=30)

    def test_advance_zero_is_no_op(self) -> None:
        clock = SimulatedClock(start=START)
        clock.advance(seconds=0)
        assert clock.now() == START

    # -- set_time() ----------------------------------------------------------

    def test_set_time(self) -> None:
        clock = SimulatedClock(start=START)
        new_time = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
        clock.set_time(new_time)
        assert clock.now() == new_time

    def test_set_time_naive_raises(self) -> None:
        clock = SimulatedClock(start=START)
        with pytest.raises(ValueError, match="UTC-aware"):
            clock.set_time(datetime(2025, 1, 1))  # naive

    def test_set_time_then_advance(self) -> None:
        clock = SimulatedClock(start=START)
        pivot = datetime(2025, 6, 15, 12, 0, 0, tzinfo=UTC)
        clock.set_time(pivot)
        clock.advance(seconds=60)
        assert clock.now() == pivot + timedelta(seconds=60)

    # -- Determinism ---------------------------------------------------------

    def test_two_clocks_same_start_same_sequence(self) -> None:
        """Two SimulatedClocks with identical starts must produce identical results."""
        c1 = SimulatedClock(start=START)
        c2 = SimulatedClock(start=START)
        for _ in range(5):
            c1.advance(seconds=7)
            c2.advance(seconds=7)
        assert c1.now() == c2.now()

    # -- Thread safety -------------------------------------------------------

    def test_concurrent_advances_are_safe(self) -> None:
        """10 threads each advancing by 1 second must yield exactly +10 seconds."""
        clock = SimulatedClock(start=START)
        threads = [threading.Thread(target=clock.advance, kwargs={"seconds": 1}) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert clock.now() == START + timedelta(seconds=10)

    # -- UTC output ----------------------------------------------------------

    def test_now_always_utc_aware(self) -> None:
        clock = SimulatedClock(start=START)
        clock.advance(hours=3)
        assert clock.now().tzinfo is not None
