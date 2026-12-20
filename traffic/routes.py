"""Read-only Control Centre administrator endpoint for backend HTTP traffic monitoring."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Query

from config import auth as config_auth
from config.models import AdminPrincipal
from traffic.models import TrafficEnvironment, TrafficRange
from traffic.store import get_traffic_store

logger = logging.getLogger("laterbox_traffic_routes")
admin_router = APIRouter(prefix="/config/v1/admin/traffic", tags=["traffic-admin"])


@admin_router.get("/overview")
def get_admin_traffic_overview(
    range: TrafficRange = Query(default="24h"),
    environment: TrafficEnvironment = Query(default="production"),
    refresh: bool = Query(default=False),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    """Return bounded, privacy-safe aggregate HTTP traffic metrics for the selected range & environment."""
    try:
        store = get_traffic_store()
        return store.get_overview(range_key=range, environment=environment, force_refresh=refresh)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Failed loading traffic overview: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "traffic_unavailable",
                "message": "Backend traffic metrics are temporarily unavailable.",
            },
        ) from exc
