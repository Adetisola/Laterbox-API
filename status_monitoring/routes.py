"""Admin-protected & secret-gated FastAPI routes for Laterbox System Status monitoring."""

from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from collections import deque
from typing import Deque, Dict

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from config import auth as config_auth
from config.models import AdminPrincipal
from status_monitoring.alerts import (
    evaluate_and_send_transition_alerts,
    get_whatsapp_alert_config,
    send_whatsapp_message,
)
from status_monitoring.checker import run_status_check
from status_monitoring.models import StatusRange
from status_monitoring.repository import StatusStorageThrottled, get_status_repository

logger = logging.getLogger("laterbox_status_routes")

admin_router = APIRouter(prefix="/config/v1/admin/status", tags=["status-admin"])

# Per-admin rate limit for POST /refresh: max 6 requests per 5 minutes
_RATE_WINDOW_SEC = 300.0
_RATE_MAX_CALLS = 6
# Per-admin rate limit for POST /test-alert: max 3 requests per 10 minutes
_TEST_ALERT_WINDOW_SEC = 600.0
_TEST_ALERT_MAX_CALLS = 3

_rate_lock = threading.Lock()
_refresh_timestamps_by_uid: Dict[str, Deque[float]] = {}
_test_alert_timestamps_by_uid: Dict[str, Deque[float]] = {}


def reset_status_rate_limits_for_testing() -> None:
    with _rate_lock:
        _refresh_timestamps_by_uid.clear()
        _test_alert_timestamps_by_uid.clear()


def _check_sliding_window_limit(
    store: Dict[str, Deque[float]],
    uid: str,
    window_sec: float,
    max_calls: int,
    code: str,
    message: str,
) -> None:
    now = time.monotonic()
    with _rate_lock:
        dq = store.setdefault(uid, deque())
        while dq and (now - dq[0]) >= window_sec:
            dq.popleft()
        if len(dq) >= max_calls:
            retry_after = max(1, int(window_sec - (now - dq[0])))
            raise HTTPException(
                status_code=429,
                detail={
                    "code": code,
                    "message": message,
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        dq.append(now)


def _check_admin_refresh_rate_limit(uid: str) -> None:
    _check_sliding_window_limit(
        _refresh_timestamps_by_uid,
        uid,
        _RATE_WINDOW_SEC,
        _RATE_MAX_CALLS,
        "status_refresh_rate_limited",
        "Too many status refresh requests. Please wait before refreshing again.",
    )


def _check_admin_test_alert_rate_limit(uid: str) -> None:
    _check_sliding_window_limit(
        _test_alert_timestamps_by_uid,
        uid,
        _TEST_ALERT_WINDOW_SEC,
        _TEST_ALERT_MAX_CALLS,
        "status_test_alert_rate_limited",
        "Too many test alert requests. Please wait before sending another test alert.",
    )


def _verify_internal_tick_secret(request: Request) -> None:
    expected = os.environ.get("LATERBOX_STATUS_TICK_SECRET", "").strip()
    if not expected:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "status_tick_not_configured",
                "message": "Scheduled status tick secret is not configured.",
            },
        )
    supplied = (request.headers.get("x-laterbox-status-secret") or "").strip()
    if not supplied:
        auth_hdr = (request.headers.get("authorization") or "").strip()
        if auth_hdr.lower().startswith("bearer "):
            supplied = auth_hdr[7:].strip()
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail={
                "code": "invalid_status_tick_secret",
                "message": "Invalid or missing status tick secret.",
            },
        )


def _load_overview_or_http_error(repo: Any, range_key: StatusRange) -> Dict[str, Any]:
    from firestore_telemetry import is_firestore_quota_error, trip_firestore_quota_breaker

    try:
        return repo.get_overview(range_key=range_key)
    except HTTPException:
        raise
    except Exception as exc:
        if isinstance(exc, StatusStorageThrottled) or is_firestore_quota_error(exc):
            backoff = (
                exc.retry_after
                if isinstance(exc, StatusStorageThrottled)
                else trip_firestore_quota_breaker(repository="status", collection="system_status")
            )
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "System status store is temporarily throttled due to Firestore quota.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        logger.warning("Failed loading system status overview: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "status_unavailable",
                "message": "System status store is temporarily unavailable.",
            },
        ) from exc


def _execute_locked_refresh(*, range_key: StatusRange, force: bool) -> Dict[str, object]:
    repo = get_status_repository()
    acquired, skip_reason = repo.try_acquire_refresh_lock(force=force)
    if not acquired:
        overview = _load_overview_or_http_error(repo, range_key)
        return {
            "refreshed": False,
            "skippedReason": skip_reason or "cooldown",
            "alertsDispatched": 0,
            "overview": overview,
        }

    alerts_sent = []
    try:
        try:
            prev_statuses = repo.get_previous_statuses(bypass_cache=True)
        except TypeError:
            prev_statuses = repo.get_previous_statuses()
        try:
            streaks = repo.get_failure_streaks(bypass_cache=True)
        except TypeError:
            streaks = repo.get_failure_streaks()
        if streaks is None:
            raise RuntimeError("Status failure streaks unavailable; aborting check to avoid resetting active streaks.")
        run = run_status_check(prev_streaks=streaks)
        try:
            repo.record_check_run(run, release_lock=False)
        except TypeError:
            repo.record_check_run(run)
    except Exception as exc:
        repo.release_refresh_lock()
        logger.warning("System status check failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "status_check_failed",
                "message": "Monitoring check failed before completing.",
            },
        ) from exc

    try:
        alerted_ids = None
        if hasattr(repo, "get_alerted_outage_ids"):
            try:
                alerted_ids = repo.get_alerted_outage_ids(bypass_cache=True)
            except TypeError:
                alerted_ids = repo.get_alerted_outage_ids()
        alerts_sent = evaluate_and_send_transition_alerts(
            prev_statuses,
            run,
            alerted_outage_ids=alerted_ids,
        )
        if alerted_ids is not None and hasattr(repo, "set_alerted_outage_ids"):
            next_alerted = set(alerted_ids)
            changed = False
            for ev in alerts_sent:
                if not ev.get("sent"):
                    continue
                sid = str(ev.get("serviceId") or "")
                if ev.get("transition") == "outage" and sid and sid not in next_alerted:
                    next_alerted.add(sid)
                    changed = True
                elif ev.get("transition") == "recovered" and sid in next_alerted:
                    next_alerted.discard(sid)
                    changed = True
            if changed:
                repo.set_alerted_outage_ids(next_alerted)
    except Exception as alert_exc:
        logger.warning("Status transition alert dispatch failed: %s", type(alert_exc).__name__)
    finally:
        repo.release_refresh_lock()

    overview = _load_overview_or_http_error(repo, range_key)
    sqlite_prune = None
    try:
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            from storage.sqlite_firestore import get_sqlite_firestore_client

            sqlite_prune = get_sqlite_firestore_client().prune_expired_docs()
    except Exception as prune_exc:
        logger.warning("SQLite prune during status tick failed: %s", type(prune_exc).__name__)
        sqlite_prune = {
            "pruned": False,
            "skipped": False,
            "reason": "error",
            "errorType": type(prune_exc).__name__,
        }
    return {
        "refreshed": True,
        "skippedReason": None,
        "alertsDispatched": sum(1 for a in alerts_sent if a.get("sent")),
        "overview": overview,
        "sqlitePrune": sqlite_prune,
    }


@admin_router.get("/overview")
def get_admin_status_overview(
    range: StatusRange = Query(default="24h"),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    repo = get_status_repository()
    return _load_overview_or_http_error(repo, range)


@admin_router.post("/refresh")
def post_admin_status_refresh(
    range: StatusRange = Query(default="24h"),
    force: bool = Query(default=False),
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    _check_admin_refresh_rate_limit(principal.uid)
    return _execute_locked_refresh(range_key=range, force=force)


@admin_router.post("/internal-tick")
def post_internal_status_tick(request: Request):
    """Secret-gated endpoint for scheduled background monitoring (e.g. GitHub Actions every 15 min)."""
    _verify_internal_tick_secret(request)
    res = _execute_locked_refresh(range_key="24h", force=False)
    ov = res.get("overview") if isinstance(res.get("overview"), dict) else {}
    return {
        "refreshed": res["refreshed"],
        "skippedReason": res["skippedReason"],
        "alertsDispatched": res["alertsDispatched"],
        "overallStatus": ov.get("overallStatus"),
        "checkedAtIso": ov.get("lastCheckedAtIso"),
    }


@admin_router.post("/test-alert")
def post_admin_status_test_alert(
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    """Admin-only, rate-limited test for configured status alerting (ntfy / WhatsApp)."""
    _check_admin_test_alert_rate_limit(principal.uid)
    configured, provider, _ = get_whatsapp_alert_config()
    if not configured:
        return {
            "sent": False,
            "configured": False,
            "provider": provider,
            "message": "Alerting is not configured. Set LATERBOX_NTFY_TOPIC_URL (or WhatsApp credentials) in the backend environment.",
        }
    ok, detail = send_whatsapp_message(
        "[LATERBOX TEST ALERT] Control Centre outage & recovery alerting is active.",
        title="Laterbox Test Alert",
        priority="default",
        tags="bell",
    )
    return {
        "sent": ok,
        "configured": True,
        "provider": provider,
        "message": detail,
    }
