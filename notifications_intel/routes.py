"""FastAPI endpoints for Notification Intelligence telemetry and Control Centre admin overview."""

from __future__ import annotations

from observability.profiler import profiled_route

import logging
from fastapi import APIRouter, Depends, HTTPException, Query, Request

import security
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal
from notifications_intel.models import (
    NotificationEventsIngestRequest,
    NotificationsRange,
)
from notifications_intel.repository import get_notifications_repository

logger = logging.getLogger("laterbox_notifications_routes")
ingest_router = APIRouter(prefix="/notifications/v1", tags=["notifications-intelligence"])
admin_router = APIRouter(prefix="/config/v1/admin/notifications", tags=["notifications-admin"])


@ingest_router.post("/events", dependencies=[Depends(security.require_api_auth)])
@profiled_route('endpoint')
def post_notification_events(body: NotificationEventsIngestRequest, request: Request):
    from analytics.routes import _is_non_public_debug_client
    from firestore_telemetry import raise_if_firestore_quota_active, translate_firestore_http_errors

    if _is_non_public_debug_client(request):
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "ignored": True,
            "reason": "non_public_channel",
        }

    raise_if_firestore_quota_active(status_code=429)

    analytics_ctl = config_service.get_authoritative_analytics_control_for_ingest()
    notif_ctl = config_service.get_notifications_control_if_configured()
    if not analytics_ctl.collectionEnabled:
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "paused": True,
            "collectionEnabled": False,
            "globalPaused": bool(notif_ctl.globalPaused),
        }

    repo = get_notifications_repository()
    with translate_firestore_http_errors(
        repository="notifications_intel",
        collection="notifications_events",
        unavailable_code="notifications_unavailable",
        unavailable_message="Notification Intelligence store is temporarily unavailable.",
        log=logger,
        log_action="ingesting notification events",
        quota_status=429,
    ):
        result = repo.ingest_events(body.events)
    return {
        **result,
        "paused": False,
        "collectionEnabled": True,
        "globalPaused": bool(notif_ctl.globalPaused),
        "pausedReason": notif_ctl.pausedReason,
    }


@admin_router.get("/overview")
@profiled_route('endpoint')
def get_admin_notifications_overview(
    range: NotificationsRange = Query(default="7d"),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    from firestore_telemetry import translate_firestore_http_errors

    notif_ctl = config_service.get_notifications_control_if_configured()
    repo = get_notifications_repository()
    with translate_firestore_http_errors(
        repository="notifications_intel",
        collection="notifications_overview",
        unavailable_code="notifications_unavailable",
        unavailable_message="Notification Intelligence store is temporarily unavailable.",
        log=logger,
        log_action="loading notification intelligence overview",
        quota_status=503,
    ):
        overview = repo.get_overview(range_key=range)
    overview["globalPaused"] = bool(notif_ctl.globalPaused)
    overview["pausedReason"] = notif_ctl.pausedReason
    overview["policy"] = notif_ctl.model_dump(mode="json")
    return overview
