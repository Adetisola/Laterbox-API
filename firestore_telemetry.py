"""Bounded, low-cardinality Firestore read/write/cache instrumentation.

Never records user identifiers, tokens, query parameters, or raw payloads.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import threading
import time
from typing import Any, Dict, Optional, Tuple

_route_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("laterbox_firestore_route", default="direct")

_MAX_SERIES = 256
_DEFAULT_QUOTA_BREAKER_SEC = 120.0
_lock = threading.Lock()
_counters: Dict[Tuple[str, str, str, str, str], int] = {}
_quota_breaker_until: float = 0.0
_totals: Dict[str, int] = {
    "reads": 0,
    "writes": 0,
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


def is_firestore_quota_error(exc: Optional[BaseException]) -> bool:
    """Returns True if exc (or its __cause__) indicates Firestore 429 / ResourceExhausted quota exhaustion."""
    cur: Optional[BaseException] = exc
    seen = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__
        if name in ("ResourceExhausted", "TooManyRequests"):
            return True
        msg = str(cur).lower()
        if "quota" in msg or "resource_exhausted" in msg or "resourceexhausted" in msg or "429" in msg:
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
    from observability.profiler import record_firestore
    record_firestore(repo_label, col_label, op_label, count, cache_label)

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
    now = time.monotonic()
    with _lock:
        top_entries = sorted(_counters.items(), key=lambda item: item[1], reverse=True)[:40]
        retry_after = max(0, int(_quota_breaker_until - now)) if now < _quota_breaker_until else 0
        return {
            "totals": dict(_totals),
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
        _quota_breaker_until = 0.0
        for k in _totals:
            _totals[k] = 0


def configure_firestore_rest_transport(
    client: Any,
    *,
    v1_modules_loader: Any,
    rpc_timeout_sec: float,
    log: logging.Logger,
) -> Any:
    """Switch Firestore client to REST transport with bounded per-RPC timeout unless gRPC is forced."""
    mode = os.environ.get("LATERBOX_FIRESTORE_TRANSPORT", "rest").strip().lower()
    if mode == "grpc":
        return client
    firestore_v1, gapic_client, fs_rest = v1_modules_loader()
    if (
        firestore_v1 is None
        or gapic_client is None
        or fs_rest is None
        or not isinstance(client, firestore_v1.Client)
    ):
        return client
    try:
        credentials = getattr(client, "_credentials", None)
        target = getattr(client, "_target", None)
        if credentials is None or not target:
            return client
        transport = fs_rest.FirestoreRestTransport(host=target, credentials=credentials)
        orig_request = transport._session.request

        def _bounded_request(method: str, url: str, **kwargs: Any) -> Any:
            req_timeout = kwargs.get("timeout")
            try:
                numeric_timeout = float(req_timeout) if req_timeout is not None else None
            except (TypeError, ValueError):
                numeric_timeout = None
            if numeric_timeout is None or numeric_timeout > rpc_timeout_sec:
                kwargs["timeout"] = rpc_timeout_sec
            return orig_request(method, url, **kwargs)

        transport._session.request = _bounded_request
        client._transport = transport
        client._firestore_api_internal = gapic_client.FirestoreClient(  # type: ignore[attr-defined]
            transport=transport,
            client_options=getattr(client, "_client_options", None),
        )
    except Exception as exc:
        log.warning("Falling back to default Firestore transport: %s", type(exc).__name__)
    return client


def raise_if_firestore_quota_active(status_code: int = 429) -> None:
    """Short-circuit with HTTPException if the Firestore quota breaker is currently active."""
    retry_after = get_firestore_quota_retry_after(record_short_circuit=True)
    if retry_after > 0:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=status_code,
            detail={
                "code": "firestore_quota_exceeded",
                "message": "Firebase Firestore quota is currently exhausted.",
                "retry_after_seconds": retry_after,
            },
            headers={"Retry-After": str(retry_after)},
        )


@contextlib.contextmanager
def translate_firestore_http_errors(
    *,
    repository: str,
    collection: str,
    unavailable_code: str,
    unavailable_message: str,
    log: logging.Logger,
    log_action: str,
    quota_status: int = 429,
):
    """Translate Firestore quota/runtime failures into consistent HTTPException responses."""
    from fastapi import HTTPException

    try:
        yield
    except HTTPException:
        raise
    except Exception as exc:
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository=repository, collection=collection)
            raise HTTPException(
                status_code=quota_status,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        log.warning("Failed %s: %s", log_action, type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "code": unavailable_code,
                "message": unavailable_message,
            },
        ) from exc

