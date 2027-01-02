"""Small shared thread-safe concurrency primitives."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Hashable, Optional, TypeVar

T = TypeVar("T")


class _Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class SingleFlight:
    """Deduplicates concurrent synchronous calls sharing the same hashable key."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flights: Dict[Hashable, _Flight] = {}

    def do(self, key: Hashable, fn: Callable[[], T]) -> T:
        with self._lock:
            existing = self._flights.get(key)
            if existing is None:
                flight = _Flight()
                self._flights[key] = flight
                is_leader = True
            else:
                flight = existing
                is_leader = False

        if not is_leader:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.result

        try:
            flight.result = fn()
            return flight.result
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                if self._flights.get(key) is flight:
                    del self._flights[key]
            flight.event.set()
