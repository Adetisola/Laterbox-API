"""FastAPI routes for anonymous analytics ingestion and Control Centre admin overview."""

from __future__ import annotations

from observability.profiler import profiled_route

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
@profiled_route('endpoint')
def post_analytics_ingest(body: AnalyticsIngestRequest, request: Request):
    if _is_non_public_debug_client(request):
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "liveUpdated": 0,
            "ignored": True,
            "reason": "non_public_channel",
        }
    from firestore_telemetry import raise_if_firestore_quota_active, translate_firestore_http_errors

    raise_if_firestore_quota_active(status_code=429)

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
    with translate_firestore_http_errors(
        repository="analytics",
        collection="analytics_ingest",
        unavailable_code="analytics_unavailable",
        unavailable_message="Analytics store is temporarily unavailable.",
        log=logger,
        log_action="ingesting analytics events",
        quota_status=429,
    ):
        return repo.ingest_events(body.events)


@admin_router.get("/overview")
@profiled_route('endpoint')
def get_admin_analytics_overview(
    range: AnalyticsRange = Query(default="4d"),
    refresh: bool = Query(default=False),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    from firestore_telemetry import translate_firestore_http_errors

    ctl = config_service.get_analytics_control_if_configured()
    vp = config_service.get_enforcement_version_policy_if_configured()
    enforcement_mode = (
        ("enforce" if vp.enforcementEnabled else vp.enforcementMode)
        if vp is not None
        else "disabled"
    )
    repo = get_analytics_repository()
    with translate_firestore_http_errors(
        repository="analytics",
        collection="analytics_overview",
        unavailable_code="analytics_unavailable",
        unavailable_message="Analytics store is temporarily unavailable.",
        log=logger,
        log_action="loading analytics overview",
        quota_status=503,
    ):
        overview = repo.get_overview(range_key=range, force_refresh=refresh)
    overview["collectionEnabled"] = bool(ctl.collectionEnabled)
    overview["pausedReason"] = ctl.pausedReason
    if isinstance(overview.get("versionEnforcementSummary"), dict):
        overview["versionEnforcementSummary"]["mode"] = enforcement_mode
    if hasattr(repo, "get_operational_stats"):
        overview["operationalStats"] = repo.get_operational_stats()
    return overview
