"""Bounded, low-cardinality Firestore read/write/cache instrumentation.

Never records user identifiers, tokens, query parameters, or raw payloads.
"""

from __future__ import annotations

from collections import deque
import contextvars
import os
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple

_route_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("laterbox_firestore_route", default="direct")

_MAX_SERIES = 256
_DEFAULT_QUOTA_BREAKER_SEC = 120.0
_QUOTA_ERROR_WINDOW_SEC = 900.0
_lock = threading.Lock()
_counters: Dict[Tuple[str, str, str, str, str], int] = {}
_quota_breaker_until: float = 0.0
_recent_quota_errors: Deque[Tuple[float, int]] = deque()
_totals: Dict[str, int] = {
    "reads": 0,
    "writes": 0,
    "deletes": 0,
    "transactionRetries": 0,
    "cacheHits": 0,
    "cacheMisses": 0,
    "quotaErrors": 0,
    "breakerShortCircuits": 0,
}


def set_route_context(route_label: str) -> contextvars.Token[str]:
    clean = (route_label or "direct").strip()[:96] or "direct"
    return _route_ctx.set(clean)


def reset_route_context(token: contextvars.Token[str]) -> None:
    _route_ctx.reset(token)


def get_route_context() -> str:
    return _route_ctx.get()


def is_firestore_quota_error(exc: Optional[BaseException]) -> bool:
    """Returns True if exc (or its __cause__) indicates Firestore 429 / ResourceExhausted quota exhaustion."""
    cur: Optional[BaseException] = exc
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        if name in ("ResourceExhausted", "TooManyRequests"):
            return True
        code = getattr(cur, "code", None)
        if callable(code):
            try:
                code_val = code()
            except Exception:
                code_val = None
        else:
            code_val = code
        if code_val is not None:
            code_str = str(code_val).upper()
            if "RESOURCE_EXHAUSTED" in code_str or code_val == 429:
                return True
        msg = str(cur).lower()
        if (
            "resource_exhausted" in msg
            or "resourceexhausted" in msg
            or "quota exceeded" in msg
            or "quota_exceeded" in msg
            or "quotaexhausted" in msg
            or "insufficient quota" in msg
        ):
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


def _configured_quota_breaker_sec() -> float:
    raw = os.environ.get("LATERBOX_FIRESTORE_QUOTA_BACKOFF_SEC", "").strip()
    if not raw:
        return _DEFAULT_QUOTA_BREAKER_SEC
    try:
        return max(5.0, min(900.0, float(raw)))
    except ValueError:
        return _DEFAULT_QUOTA_BREAKER_SEC


def trip_firestore_quota_breaker(
    cooldown_sec: Optional[float] = None,
    *,
    repository: str = "unknown",
    collection: str = "firestore",
) -> int:
    """Trips the process-wide Firestore quota circuit breaker so hot serverless instances stop hammering Firestore."""
    global _quota_breaker_until
    duration = _configured_quota_breaker_sec() if cooldown_sec is None else max(1.0, float(cooldown_sec))
    until = time.monotonic() + duration
    with _lock:
        if until > _quota_breaker_until:
            _quota_breaker_until = until
        remaining = max(1, int(_quota_breaker_until - time.monotonic()))
    record_firestore_op(
        repository=repository,
        collection=collection,
        op_type="quota_error",
        count=1,
    )
    return remaining


def get_firestore_quota_retry_after(*, record_short_circuit: bool = False) -> int:
    """Returns remaining cooldown seconds (>0) if the shared Firestore quota breaker is open, else 0."""
    now = time.monotonic()
    with _lock:
        if now >= _quota_breaker_until:
            return 0
        if record_short_circuit:
            _totals["breakerShortCircuits"] += 1
        return max(1, int(_quota_breaker_until - now))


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
        if op_label in ("read", "point_read", "batch_read", "query", "transaction"):
            _totals["reads"] += count
        elif op_label == "write":
            _totals["writes"] += count
        elif op_label == "delete":
            _totals["deletes"] += count
        elif op_label == "transaction_retry":
            _totals["transactionRetries"] += count
        elif op_label == "quota_error":
            _totals["quotaErrors"] += count
            now_mono = time.monotonic()
            _recent_quota_errors.append((now_mono, count))
            cutoff = now_mono - _QUOTA_ERROR_WINDOW_SEC
            while _recent_quota_errors and _recent_quota_errors[0][0] < cutoff:
                _recent_quota_errors.popleft()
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
    now = time.monotonic()
    with _lock:
        cutoff = now - _QUOTA_ERROR_WINDOW_SEC
        while _recent_quota_errors and _recent_quota_errors[0][0] < cutoff:
            _recent_quota_errors.popleft()
        recent_quota_errors = sum(c for _, c in _recent_quota_errors)
        top_entries = sorted(_counters.items(), key=lambda item: item[1], reverse=True)[:40]
        retry_after = max(0, int(_quota_breaker_until - now)) if now < _quota_breaker_until else 0
        return {
            "totals": dict(_totals),
            "recentQuotaErrors": recent_quota_errors,
            "recentQuotaErrorWindowSeconds": int(_QUOTA_ERROR_WINDOW_SEC),
            "quotaBreakerActive": retry_after > 0,
            "quotaRetryAfterSeconds": retry_after,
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


def reset_firestore_quota_breaker() -> None:
    global _quota_breaker_until
    with _lock:
        _quota_breaker_until = 0.0


def reset_firestore_telemetry_for_testing() -> None:
    global _quota_breaker_until
    with _lock:
        _counters.clear()
        _recent_quota_errors.clear()
        _quota_breaker_until = 0.0
        for k in _totals:
            _totals[k] = 0
