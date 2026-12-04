"""Bounded, low-cardinality Firestore read/write/cache instrumentation.

Never records user identifiers, tokens, query parameters, or raw payloads.
"""

from __future__ import annotations

import contextvars
import threading
from typing import Any, Dict, Tuple

_route_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("laterbox_firestore_route", default="direct")

_MAX_SERIES = 256
_lock = threading.Lock()
_counters: Dict[Tuple[str, str, str, str, str], int] = {}
_totals: Dict[str, int] = {
    "reads": 0,
    "writes": 0,
    "cacheHits": 0,
    "cacheMisses": 0,
    "quotaErrors": 0,
}


def set_route_context(route_label: str) -> contextvars.Token[str]:
    clean = (route_label or "direct").strip()[:96] or "direct"
    return _route_ctx.set(clean)


def reset_route_context(token: contextvars.Token[str]) -> None:
    _route_ctx.reset(token)


def get_route_context() -> str:
    return _route_ctx.get()


def record_firestore_op(
    *,
    repository: str,
    collection: str,
    op_type: str,
    count: int = 1,
    cache_status: str = "na",
    route: str | None = None,
) -> None:
    """Record a bounded, low-cardinality Firestore or cache operation."""
    if count <= 0:
        return
    r_label = (route or _route_ctx.get() or "direct")[:96]
    repo_label = (repository or "unknown")[:32]
    col_label = (collection or "unknown")[:48]
    op_label = (op_type or "unknown")[:24]
    cache_label = (cache_status or "na")[:16]
    key = (r_label, repo_label, col_label, op_label, cache_label)

    with _lock:
        if op_label in ("point_read", "batch_read", "query", "transaction"):
            _totals["reads"] += count
        elif op_label == "write":
            _totals["writes"] += count
        elif op_label == "quota_error":
            _totals["quotaErrors"] += count
        if cache_label == "hit":
            _totals["cacheHits"] += count
        elif cache_label == "miss":
            _totals["cacheMisses"] += count

        if key in _counters:
            _counters[key] += count
        elif len(_counters) < _MAX_SERIES:
            _counters[key] = count
        else:
            # Collapse overflow into a single bounded bucket so cardinality never grows unbounded.
            overflow_key = ("_overflow", repo_label, col_label, op_label, cache_label)
            _counters[overflow_key] = _counters.get(overflow_key, 0) + count


def get_firestore_telemetry_snapshot() -> Dict[str, Any]:
    """Return a JSON-safe snapshot of Firestore read/write/cache telemetry."""
    with _lock:
        top_entries = sorted(_counters.items(), key=lambda item: item[1], reverse=True)[:40]
        return {
            "totals": dict(_totals),
            "seriesCount": len(_counters),
            "byOperation": [
                {
                    "route": k[0],
                    "repository": k[1],
                    "collection": k[2],
                    "opType": k[3],
                    "cacheStatus": k[4],
                    "count": v,
                }
                for k, v in top_entries
            ],
        }


def reset_firestore_telemetry_for_testing() -> None:
    with _lock:
        _counters.clear()
        for k in _totals:
            _totals[k] = 0
