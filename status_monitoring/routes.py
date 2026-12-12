"""Admin-protected FastAPI routes for Laterbox System Status monitoring."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Deque, Dict

from fastapi import APIRouter, Depends, HTTPException, Query

from config import auth as config_auth
from config.models import AdminPrincipal
from status_monitoring.checker import run_status_check
from status_monitoring.models import StatusRange
from status_monitoring.repository import get_status_repository

logger = logging.getLogger("laterbox_status_routes")

admin_router = APIRouter(prefix="/config/v1/admin/status", tags=["status-admin"])

# Per-admin rate limit for POST /refresh: max 6 requests per 5 minutes
_RATE_WINDOW_SEC = 300.0
_RATE_MAX_CALLS = 6
_rate_lock = threading.Lock()
_refresh_timestamps_by_uid: Dict[str, Deque[float]] = {}


def reset_status_rate_limits_for_testing() -> None:
    with _rate_lock:
        _refresh_timestamps_by_uid.clear()


def _check_admin_refresh_rate_limit(uid: str) -> None:
    now = time.monotonic()
    with _rate_lock:
        dq = _refresh_timestamps_by_uid.setdefault(uid, deque())
        while dq and (now - dq[0]) >= _RATE_WINDOW_SEC:
            dq.popleft()
        if len(dq) >= _RATE_MAX_CALLS:
            retry_after = max(1, int(_RATE_WINDOW_SEC - (now - dq[0])))
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "status_refresh_rate_limited",
                    "message": "Too many status refresh requests. Please wait before refreshing again.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        dq.append(now)


@admin_router.get("/overview")
def get_admin_status_overview(
    range: StatusRange = Query(default="24h"),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    repo = get_status_repository()
    try:
        return repo.get_overview(range_key=range)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Failed loading system status overview: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "status_unavailable",
                "message": "System status store is temporarily unavailable.",
            },
        ) from exc


@admin_router.post("/refresh")
def post_admin_status_refresh(
    range: StatusRange = Query(default="24h"),
    force: bool = Query(default=False),
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    _check_admin_refresh_rate_limit(principal.uid)
    repo = get_status_repository()
    acquired, skip_reason = repo.try_acquire_refresh_lock(force=force)
    if not acquired:
        overview = repo.get_overview(range_key=range)
        return {
            "refreshed": False,
            "skippedReason": skip_reason or "cooldown",
            "overview": overview,
        }

    try:
        streaks = repo.get_failure_streaks()
        run = run_status_check(prev_streaks=streaks)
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

    overview = repo.get_overview(range_key=range)
    return {
        "refreshed": True,
        "skippedReason": None,
        "overview": overview,
    }
