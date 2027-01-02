"""FastAPI routes for public Android remote configuration and authenticated administrator Control Centre APIs."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

import security
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal

logger = logging.getLogger("laterbox_config_routes")
router = APIRouter(prefix="/config/v1", tags=["remote-config"])


def _run_admin_op(operation: str, fn):
    try:
        return fn()
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Admin operation '%s' failed with %s", operation, type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail={
                "code": "control_plane_error",
                "message": f"Control Plane backend could not complete {operation}. Live settings were not changed.",
            },
        ) from exc


class SessionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idToken: str = Field(min_length=20)
    expiresHours: int = Field(default=8, ge=1, le=24)


class DraftSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    config: Dict[str, Any]


class PublishRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expectedBaseRevision: int = Field(ge=0)
    summary: str = Field(default="", max_length=240)
    confirm: bool = True
    config: Optional[Dict[str, Any]] = None


class RollbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    targetRevision: int = Field(ge=1)
    expectedCurrentRevision: int = Field(ge=0)
    summary: str = Field(default="", max_length=240)


def _parse_capabilities_param(raw: Optional[str]) -> Optional[Set[str]]:
    if raw is None:
        return None
    clean = raw.strip()
    if not clean:
        return None
    return {item.strip() for item in clean.split(",") if item.strip()}


def _etag_matches(if_none_match: Optional[str], current_etag: str) -> bool:
    if not if_none_match:
        return False
    candidates = [part.strip() for part in if_none_match.split(",")]
    clean_current = current_etag.removeprefix("W/").strip()
    for cand in candidates:
        if cand == "*":
            return True
        if cand.removeprefix("W/").strip() == clean_current:
            return True
    return False


# ---------------------------------------------------------------------------
# Public Android Configuration Endpoints (Protected by Firebase App Check)
# ---------------------------------------------------------------------------


@router.get("/published", dependencies=[Depends(security.require_api_auth)])
def get_published_config(
    request: Request,
    response: Response,
    versionCode: Optional[int] = Query(default=None, ge=1, le=1000000),
    versionName: Optional[str] = Query(default=None, max_length=32),
    capabilities: Optional[str] = Query(default=None, max_length=1024),
    refresh: bool = Query(default=False),
):
    _ = versionName  # Recorded/accepted for forward compatibility without polluting caches
    parsed_caps = _parse_capabilities_param(capabilities)
    payload, etag, cache_status = config_service.build_client_published_payload(
        client_version_code=versionCode,
        client_capabilities=parsed_caps,
        force_refresh=refresh,
    )

    cache_age_sec = 0 if cache_status == "miss" else config_service.get_published_cache_age_seconds()
    diag_headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
        "X-Laterbox-Config-Cache": cache_status,
        "X-Laterbox-Config-Revision": str(payload.get("revision", 0)),
        "X-Laterbox-Config-Published-At": str(payload.get("publishedAt") or ""),
        "X-Laterbox-Config-Cache-Age-Sec": str(cache_age_sec),
    }
    for k, v in diag_headers.items():
        response.headers[k] = v

    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(
            status_code=304,
            headers=diag_headers,
        )
    return payload


@router.get("/stream", dependencies=[Depends(security.require_api_auth)])
async def stream_published_config(
    request: Request,
    lastRevision: Optional[int] = Query(default=None, ge=0),
):
    return StreamingResponse(
        config_service.stream_published_config_events(
            last_known_revision=lastRevision,
            is_disconnected=request.is_disconnected,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/notices", dependencies=[Depends(security.require_api_auth)])
def get_published_notices(
    request: Request,
    response: Response,
    versionCode: Optional[int] = Query(default=None, ge=1, le=1000000),
    versionName: Optional[str] = Query(default=None, max_length=32),
    capabilities: Optional[str] = Query(default=None, max_length=1024),
    refresh: bool = Query(default=False),
):
    _ = versionName
    parsed_caps = _parse_capabilities_param(capabilities)
    payload, etag, cache_status = config_service.build_client_notices_payload(
        client_version_code=versionCode,
        client_capabilities=parsed_caps,
        force_refresh=refresh,
    )
    response.headers["ETag"] = etag
    response.headers["Cache-Control"] = "private, no-cache"
    response.headers["X-Laterbox-Config-Cache"] = cache_status
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(
            status_code=304,
            headers={
                "ETag": etag,
                "Cache-Control": "private, no-cache",
                "X-Laterbox-Config-Cache": cache_status,
            },
        )
    return payload


@router.get("/capabilities", dependencies=[Depends(security.require_api_auth)])
def get_capabilities_catalog():
    return config_service.get_capabilities_catalog()


# ---------------------------------------------------------------------------
# Administrator Session & Control Centre Endpoints (Firebase Admin Auth)
# ---------------------------------------------------------------------------


@router.post("/admin/session")
def create_admin_session(request: Request, body: SessionCreateRequest):
    ip = config_auth._client_ip(request)
    config_auth.check_rate_limit(f"admin_login:{ip}", max_requests=15, window_seconds=300.0)
    principal, session_cookie = config_auth.create_admin_session_cookie(
        body.idToken,
        expires_hours=body.expiresHours,
    )
    return {
        "status": "ok",
        "admin": {
            "uid": principal.uid,
            "email": principal.email,
            "authTime": principal.auth_time,
        },
        "sessionCookie": session_cookie,
        "expiresInSeconds": body.expiresHours * 3600,
    }


@router.post("/admin/session/revoke")
def revoke_admin_session(principal: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    config_auth.revoke_admin_sessions(principal.uid)
    return {"status": "ok", "revoked": True}


@router.get("/admin/me")
def get_admin_me(principal: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return {
        "uid": principal.uid,
        "email": principal.email,
        "authTime": principal.auth_time,
        "admin": True,
    }


@router.get("/admin/overview")
def get_admin_overview(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return _run_admin_op("loading overview", config_service.get_admin_overview)


def _resolve_analytics_days(days: Optional[int], range_key: Optional[str]) -> int:
    if days is not None:
        return days
    range_map = {"7d": 7, "14d": 14, "30d": 30, "90d": 90}
    if range_key:
        cleaned = range_key.strip().lower()
        if cleaned in range_map:
            return range_map[cleaned]
    return 30


@router.get("/admin/analytics/watch-retention")
def get_admin_watch_retention_analytics(
    days: Optional[int] = Query(default=None, ge=1, le=90),
    range_key: Optional[str] = Query(default=None, alias="range"),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    from analytics.repository import get_analytics_repository

    effective_days = _resolve_analytics_days(days, range_key)

    def _load():
        repo = get_analytics_repository()
        if hasattr(repo, "get_watch_retention_overview"):
            return repo.get_watch_retention_overview(days=effective_days)
        raise HTTPException(status_code=501, detail="Watch retention analytics unavailable on this repository.")

    return _run_admin_op("loading watch retention analytics", _load)


@router.get("/admin/analytics/experiments")
def get_admin_experiments_analytics(
    days: Optional[int] = Query(default=None, ge=1, le=90),
    range_key: Optional[str] = Query(default=None, alias="range"),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    from analytics.repository import get_analytics_repository

    effective_days = _resolve_analytics_days(days, range_key)

    def _load():
        repo = get_analytics_repository()
        if hasattr(repo, "get_experiments_overview"):
            return repo.get_experiments_overview(days=effective_days)
        raise HTTPException(status_code=501, detail="Experiments analytics unavailable on this repository.")

    return _run_admin_op("loading experiments analytics", _load)


@router.get("/admin/releases")
def list_admin_releases(
    refresh: bool = Query(default=False),
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    import updates

    if refresh:
        config_auth.check_rate_limit(f"admin_releases_refresh:{principal.uid}", max_requests=10, window_seconds=300.0)
    try:
        return updates.get_release_catalogue(force_refresh=refresh)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unable to load release catalogue: {getattr(exc, 'message', type(exc).__name__)}",
        ) from exc


@router.get("/admin/capabilities")
def get_admin_capabilities(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return config_service.get_capabilities_catalog()


@router.get("/admin/published")
def get_admin_published(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return _run_admin_op(
        "loading published configuration",
        lambda: config_service.get_config_repository().get_published().model_dump(mode="json"),
    )


@router.get("/admin/draft")
def get_admin_draft(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return _run_admin_op(
        "loading draft configuration",
        lambda: config_service.get_config_repository().get_draft().model_dump(mode="json"),
    )


@router.put("/admin/draft")
def put_admin_draft(
    body: DraftSaveRequest,
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "saving draft configuration",
        lambda: config_service.save_draft(body.config, principal).model_dump(mode="json"),
    )


@router.post("/admin/draft/validate")
def validate_admin_draft(
    body: DraftSaveRequest,
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "validating configuration",
        lambda: config_service.validate_draft_payload(body.config),
    )


@router.post("/admin/publish")
def publish_admin_draft(
    body: PublishRequest,
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    if not body.confirm:
        raise HTTPException(status_code=400, detail="Explicit publish confirmation is required.")
    return _run_admin_op(
        "publishing configuration",
        lambda: config_service.publish_draft(
            expected_base_revision=body.expectedBaseRevision,
            summary=body.summary,
            actor=principal,
            raw_config=body.config,
        ).model_dump(mode="json"),
    )


@router.get("/admin/revisions")
def list_admin_revisions(
    limit: int = Query(default=30, ge=1, le=100),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "listing configuration revisions",
        lambda: {"revisions": [r.model_dump(mode="json") for r in config_service.list_revisions(limit=limit)]},
    )


@router.get("/admin/revisions/{revision}")
def get_admin_revision(
    revision: int,
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "loading configuration revision",
        lambda: config_service.get_revision(revision).model_dump(mode="json"),
    )


@router.post("/admin/rollback")
def rollback_admin_revision(
    body: RollbackRequest,
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "rolling back configuration",
        lambda: config_service.rollback_revision(
            target_revision=body.targetRevision,
            expected_current_revision=body.expectedCurrentRevision,
            summary=body.summary,
            actor=principal,
        ).model_dump(mode="json"),
    )


@router.get("/admin/audit")
def list_admin_audit(
    limit: int = Query(default=50, ge=1, le=200),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "loading audit events",
        lambda: {"events": [e.model_dump(mode="json") for e in config_service.list_audit_events(limit=limit)]},
    )


@router.post("/admin/hero-assets")
async def upload_hero_asset(
    request: Request,
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    import base64
    import binascii
    import json
    from urllib.parse import unquote

    from config.assets import MAX_HERO_ASSET_BYTES

    raw_body = await request.body()
    content_type_header = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if content_type_header == "application/json":
        if len(raw_body) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded payload exceeds size limit.")
        try:
            body_json = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON asset payload.") from exc
        if not isinstance(body_json, dict):
            raise HTTPException(status_code=400, detail="JSON asset payload must be an object.")
        b64_raw = str(body_json.get("dataBase64") or "").strip()
        if b64_raw.startswith("data:") and "," in b64_raw:
            b64_raw = b64_raw.split(",", 1)[1]
        try:
            data = base64.b64decode(b64_raw, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Invalid base64 image payload.") from exc
        filename = str(body_json.get("filename") or "")
        declared_mime = str(body_json.get("contentType") or "") or None
    else:
        if len(raw_body) > MAX_HERO_ASSET_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image file size exceeds the {MAX_HERO_ASSET_BYTES // 1024} KB limit.",
            )
        data = raw_body
        filename = unquote(request.headers.get("x-asset-filename") or "")
        declared_mime = content_type_header or None

    from starlette.concurrency import run_in_threadpool

    metadata = await run_in_threadpool(
        config_service.upload_hero_asset,
        data,
        filename=filename,
        declared_content_type=declared_mime,
        actor=principal,
    )
    return metadata.model_dump(mode="json")


@router.get("/assets/{asset_id}")
def get_hero_asset(asset_id: str):
    import re

    if not re.match(r"^hero_[a-f0-9]{16,32}$", asset_id or ""):
        raise HTTPException(status_code=404, detail="Hero asset not found.")
    asset = config_service.get_hero_asset_payload(asset_id)
    return Response(
        content=asset["data"],
        media_type=asset["contentType"],
        headers={
            "Cache-Control": "public, max-age=31536000, immutable",
            "X-Content-Type-Options": "nosniff",
        },
    )
