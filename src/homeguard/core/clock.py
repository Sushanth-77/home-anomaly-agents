"""
Clock abstraction for HomeGuard.

Design rationale:
- Agents never call time.time() or datetime.now() directly.
  Instead, they receive a Clock at construction and call clock.now().
- RealClock wraps datetime.now(UTC) for production use.
- SimulatedClock is manually advanceable: set_time() and advance() let
  tests control exactly what time the agent thinks it is, making tests
  deterministic and independent of wall-clock speed.
- Both clocks return UTC-aware datetimes, consistent with the UTC
  enforcement in Event, Incident and Envelope validators.

Usage:
    # Production:
    clock = RealClock()
    event = Event(..., timestamp=clock.now())

    # Tests:
    clock = SimulatedClock(start=datetime(2024, 6, 1, 22, 0, 0, tzinfo=UTC))
    clock.advance(seconds=30)
    assert clock.now() == datetime(2024, 6, 1, 22, 0, 30, tzinfo=UTC)
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta


class Clock(ABC):
    """Abstract base class for all clocks used by HomeGuard agents.

    Agents depend on this interface, not on a concrete implementation.
    Swap RealClock → SimulatedClock in tests or replay scenarios without
    changing any agent code.
    """

    @abstractmethod
    def now(self) -> datetime:
        """Return the current time as a UTC-aware datetime."""
        ...


class RealClock(Clock):
    """Production clock: delegates to system wall time (UTC).

    Stateless — every call to now() reads the current system time.
    Thread-safe by nature (no shared mutable state).
    """

    def now(self) -> datetime:
        """Return current UTC wall-clock time."""
        return datetime.now(tz=UTC)


class SimulatedClock(Clock):
    """Deterministic clock for tests and replay.

    Time only moves when you explicitly call advance() or set_time().
    Useful for:
    - Unit tests that need reproducible timestamps without sleeping.
    - Replay harness (task 8) that steps through recorded events.
    - Stress-testing time-sensitive logic (e.g. dwell-time rules).

    Thread-safe: a Lock protects _current so agents running in
    concurrent asyncio tasks see a consistent value.
    """

    def __init__(self, start: datetime | None = None) -> None:
        """Create a SimulatedClock.

        Args:
            start: Initial time. Must be UTC-aware. Defaults to
                   2024-01-01T00:00:00Z if not provided.
        """
        if start is None:
            start = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC)
        if start.tzinfo is None:
            raise ValueError(
                "SimulatedClock start time must be UTC-aware. "
                "Pass e.g. datetime(2024, 1, 1, tzinfo=UTC)."
            )
        self._current: datetime = start
        self._lock = threading.Lock()

    def now(self) -> datetime:
        """Return the simulated current time (does not advance automatically)."""
        with self._lock:
            return self._current

    def advance(self, seconds: float = 0.0, **kwargs: float) -> None:
        """Advance the clock by a given duration.

        Accepts the same keyword arguments as timedelta:
            clock.advance(seconds=30)
            clock.advance(minutes=5)
            clock.advance(hours=1, minutes=30)

        Args:
            seconds: Seconds to advance (shorthand for the common case).
            **kwargs: Any timedelta keyword arguments (minutes, hours, days…).
        """
        delta = timedelta(seconds=seconds, **kwargs)
        with self._lock:
            self._current += delta

    def set_time(self, t: datetime) -> None:
        """Jump the clock to an arbitrary UTC-aware datetime.

        Useful for simulating jumps (e.g. skipping to night time).

        Args:
            t: New current time. Must be UTC-aware.
        """
        if t.tzinfo is None:
            raise ValueError("set_time requires a UTC-aware datetime.")
        with self._lock:
            self._current = t
