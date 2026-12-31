"""FastAPI routes for anonymous analytics ingestion and Control Centre admin overview."""

from __future__ import annotations

import os
import logging
from fastapi import APIRouter, Depends, HTTPException, Query, Request

import security
from pydantic import ValidationError

from analytics.geo import extract_trusted_geo_context
from analytics.models import (
    AnalyticsEventInput,
    AnalyticsIngestRequest,
    AnalyticsRange,
    InstallHistoryRange,
)
from analytics.repository import get_analytics_repository
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal

logger = logging.getLogger("laterbox_analytics_routes")
ingest_router = APIRouter(prefix="/analytics/v1", tags=["analytics"])
admin_router = APIRouter(prefix="/config/v1/admin/analytics", tags=["analytics-admin"])


def _is_non_public_debug_client(request: Request | None) -> bool:
    if request is None:
        return False
    if os.getenv("LATERBOX_ALLOW_INTERNAL_ANALYTICS", "").strip().lower() in ("1", "true", "yes"):
        return False
    channel = (request.headers.get("x-laterbox-channel") or "").strip().lower()
    pkg = (request.headers.get("x-laterbox-package") or "").strip().lower()
    return channel in ("internal", "staging", "debug") or pkg.endswith(".debug")


@ingest_router.post("/ingest", dependencies=[Depends(security.require_api_auth)])
def post_analytics_ingest(body: AnalyticsIngestRequest, request: Request):
    if _is_non_public_debug_client(request):
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "liveUpdated": 0,
            "ignored": True,
            "reason": "non_public_channel",
        }
    from firestore_telemetry import (
        get_firestore_quota_retry_after,
        is_firestore_quota_error,
        trip_firestore_quota_breaker,
    )
    from storage.sqlite_firestore import is_sqlite_backend_enabled

    if not is_sqlite_backend_enabled():
        retry_after = get_firestore_quota_retry_after(record_short_circuit=True)
        if retry_after > 0:
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )

    ctl = config_service.get_authoritative_analytics_control_for_ingest()
    if not ctl.collectionEnabled:
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "liveUpdated": 0,
            "paused": True,
            "collectionEnabled": False,
        }
    valid_events = []
    rejected_errors = []
    for idx, raw_ev in enumerate(body.events):
        if not isinstance(raw_ev, dict):
            rejected_errors.append(
                {
                    "index": idx,
                    "errors": [
                        {
                            "type": "dict_type",
                            "loc": [],
                            "msg": "Input should be a valid dictionary",
                        }
                    ],
                }
            )
            continue
        try:
            valid_events.append(AnalyticsEventInput.model_validate(raw_ev))
        except ValidationError as exc:
            rejected_errors.append({"index": idx, "errors": exc.errors(include_context=False, include_url=False)})
    if not valid_events:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "invalid_analytics_events",
                "message": "All events in the analytics batch failed validation.",
                "rejectedCount": len(rejected_errors),
                "errors": rejected_errors[:5],
            },
        )
    repo = get_analytics_repository()
    peer_ip = request.client.host if request.client else None
    client_ip = security.resolve_trusted_client_ip(request)
    geo_context = extract_trusted_geo_context(request.headers, client_ip=client_ip, peer_ip=peer_ip)
    try:
        result = repo.ingest_events(valid_events, geo_context=geo_context)
        if rejected_errors and isinstance(result, dict):
            result = {**result, "rejectedCount": len(rejected_errors)}
        return result
    except HTTPException:
        raise
    except Exception as exc:
        name = type(exc).__name__
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository="analytics", collection="analytics_ingest")
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        logger.warning("Failed ingesting analytics events: %s", name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "analytics_unavailable",
                "message": "Analytics store is temporarily unavailable.",
            },
        ) from exc


@admin_router.get("/overview")
def get_admin_analytics_overview(
    range: AnalyticsRange = Query(default="4d"),
    refresh: bool = Query(default=False),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    from firestore_telemetry import is_firestore_quota_error, trip_firestore_quota_breaker

    ctl = config_service.get_analytics_control_if_configured()
    vp = config_service.get_enforcement_version_policy_if_configured()
    enforcement_mode = (
        ("enforce" if vp.enforcementEnabled else vp.enforcementMode)
        if vp is not None
        else "disabled"
    )
    repo = get_analytics_repository()
    try:
        overview = repo.get_overview(range_key=range, force_refresh=refresh)
    except HTTPException:
        raise
    except Exception as exc:
        name = type(exc).__name__
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository="analytics", collection="analytics_overview")
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        logger.warning("Failed loading analytics overview: %s", name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "analytics_unavailable",
                "message": "Analytics store is temporarily unavailable.",
            },
        ) from exc
    overview = dict(overview)
    overview["collectionEnabled"] = bool(ctl.collectionEnabled)
    overview["pausedReason"] = ctl.pausedReason
    if isinstance(overview.get("versionEnforcementSummary"), dict):
        overview["versionEnforcementSummary"] = {
            **overview["versionEnforcementSummary"],
            "mode": enforcement_mode,
        }
    if hasattr(repo, "get_operational_stats"):
        overview["operationalStats"] = repo.get_operational_stats()
    return overview


@admin_router.get("/installs")
def get_admin_analytics_installs(
    range: InstallHistoryRange = Query(default="30d"),
    refresh: bool = Query(default=False),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    from firestore_telemetry import is_firestore_quota_error, trip_firestore_quota_breaker

    repo = get_analytics_repository()
    try:
        return repo.get_installs_history(range_key=range, force_refresh=refresh)
    except HTTPException:
        raise
    except Exception as exc:
        name = type(exc).__name__
        if is_firestore_quota_error(exc):
            backoff = trip_firestore_quota_breaker(repository="analytics", collection="analytics_installs_history")
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                    "retry_after_seconds": backoff,
                },
                headers={"Retry-After": str(backoff)},
            ) from exc
        logger.warning("Failed loading daily installs history: %s", name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "analytics_unavailable",
                "message": "Analytics install history is temporarily unavailable.",
            },
        ) from exc
