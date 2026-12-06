"""FastAPI endpoints for Notification Intelligence telemetry and Control Centre admin overview."""

from __future__ import annotations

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
def post_notification_events(body: NotificationEventsIngestRequest, request: Request):
    import os
    allow_internal = os.getenv("LATERBOX_ALLOW_INTERNAL_ANALYTICS", "").strip().lower() in ("1", "true", "yes")
    channel = (request.headers.get("x-laterbox-channel") or "").strip().lower()
    pkg = (request.headers.get("x-laterbox-package") or "").strip().lower()
    if not allow_internal and (channel in ("internal", "staging", "debug") or pkg.endswith(".debug")):
        return {
            "acceptedCount": 0,
            "skippedDuplicates": 0,
            "ignored": True,
            "reason": "non_public_channel",
        }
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
    try:
        result = repo.ingest_events(body.events)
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
        logger.warning("Failed ingesting notification events: %s", name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "notifications_unavailable",
                "message": "Notification Intelligence store is temporarily unavailable.",
            },
        ) from exc
    return {
        **result,
        "paused": False,
        "collectionEnabled": True,
        "globalPaused": bool(notif_ctl.globalPaused),
        "pausedReason": notif_ctl.pausedReason,
    }


@admin_router.get("/overview")
def get_admin_notifications_overview(
    range: NotificationsRange = Query(default="7d"),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    notif_ctl = config_service.get_notifications_control_if_configured()
    repo = get_notifications_repository()
    try:
        overview = repo.get_overview(range_key=range)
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
        logger.warning("Failed loading notification intelligence overview: %s", name)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "notifications_unavailable",
                "message": "Notification Intelligence store is temporarily unavailable.",
            },
        ) from exc
    overview["globalPaused"] = bool(notif_ctl.globalPaused)
    overview["pausedReason"] = notif_ctl.pausedReason
    overview["policy"] = notif_ctl.model_dump(mode="json")
    return overview
