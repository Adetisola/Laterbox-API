"""Shared in-process single-flight request deduplication."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional, Tuple


class _FlightEntry:
    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class SingleFlight:
    """Coalesces concurrent identical in-process lookups into one leader execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flights: Dict[Any, _FlightEntry] = {}

    def do_with_dedup(self, key: Any, fn: Callable[[], Any]) -> Tuple[Any, bool]:
        with self._lock:
            existing = self._flights.get(key)
            if existing is None:
                entry = _FlightEntry()
                self._flights[key] = entry
                is_leader = True
            else:
                entry = existing
                is_leader = False

        if not is_leader:
            entry.event.wait()
            if entry.error is not None:
                raise entry.error
            return entry.result, True

        try:
            entry.result = fn()
            return entry.result, False
        except BaseException as exc:
            entry.error = exc
            raise
        finally:
            with self._lock:
                if self._flights.get(key) is entry:
                    del self._flights[key]
            entry.event.set()

    def do(self, key: Any, fn: Callable[[], Any]) -> Any:
        result, _ = self.do_with_dedup(key, fn)
        return result

    run = do
