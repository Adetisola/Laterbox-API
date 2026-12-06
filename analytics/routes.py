"""FastAPI routes for anonymous analytics ingestion and Control Centre admin overview."""

from __future__ import annotations

import os
import logging
from fastapi import APIRouter, Depends, HTTPException, Query, Request

import security
from analytics.models import AnalyticsIngestRequest, AnalyticsRange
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
    ctl = config_service.get_authoritative_analytics_control_for_ingest()
    if not ctl.collectionEnabled:
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "liveUpdated": 0,
            "paused": True,
            "collectionEnabled": False,
        }
    repo = get_analytics_repository()
    try:
        return repo.ingest_events(body.events)
    except HTTPException:
        raise
    except Exception as exc:
        name = type(exc).__name__
        if name in ("ResourceExhausted", "TooManyRequests") or "quota" in str(exc).lower():
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                },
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
        if name in ("ResourceExhausted", "TooManyRequests") or "quota" in str(exc).lower():
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "firestore_quota_exceeded",
                    "message": "Firebase Firestore quota is currently exhausted.",
                },
            ) from exc
        logger.warning("Failed loading analytics overview: %s", name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "analytics_unavailable",
                "message": "Analytics store is temporarily unavailable.",
            },
        ) from exc
    overview["collectionEnabled"] = bool(ctl.collectionEnabled)
    overview["pausedReason"] = ctl.pausedReason
    if isinstance(overview.get("versionEnforcementSummary"), dict):
        overview["versionEnforcementSummary"]["mode"] = enforcement_mode
    if hasattr(repo, "get_operational_stats"):
        overview["operationalStats"] = repo.get_operational_stats()
    return overview
