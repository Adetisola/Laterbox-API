"""FastAPI routes for public Android remote configuration and authenticated administrator Control Centre APIs."""

from __future__ import annotations

from observability.profiler import profiled_route

import logging
from typing import Any, Dict, Optional, Set

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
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


def _serve_etag_cached(
    request: Request,
    response: Response,
    builder,
    version_code: Optional[int],
    capabilities: Optional[str],
    refresh: bool,
):
    payload, etag, cache_status = builder(
        client_version_code=version_code,
        client_capabilities=_parse_capabilities_param(capabilities),
        force_refresh=refresh,
    )
    headers = {
        "ETag": etag,
        "Cache-Control": "private, no-cache",
        "X-Laterbox-Config-Cache": cache_status,
    }
    response.headers.update(headers)
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return payload


@router.get("/published", dependencies=[Depends(security.require_api_auth)])
@profiled_route('endpoint')
def get_published_config(
    request: Request,
    response: Response,
    versionCode: Optional[int] = Query(default=None, ge=1, le=1000000),
    versionName: Optional[str] = Query(default=None, max_length=32),
    capabilities: Optional[str] = Query(default=None, max_length=1024),
    refresh: bool = Query(default=False),
):
    _ = versionName  # Recorded/accepted for forward compatibility without polluting caches
    return _serve_etag_cached(
        request, response, config_service.build_client_published_payload, versionCode, capabilities, refresh
    )


@router.get("/notices", dependencies=[Depends(security.require_api_auth)])
@profiled_route('endpoint')
def get_published_notices(
    request: Request,
    response: Response,
    versionCode: Optional[int] = Query(default=None, ge=1, le=1000000),
    versionName: Optional[str] = Query(default=None, max_length=32),
    capabilities: Optional[str] = Query(default=None, max_length=1024),
    refresh: bool = Query(default=False),
):
    _ = versionName
    return _serve_etag_cached(
        request, response, config_service.build_client_notices_payload, versionCode, capabilities, refresh
    )


@router.get("/capabilities", dependencies=[Depends(security.require_api_auth)])
@profiled_route('endpoint')
def get_capabilities_catalog():
    return config_service.get_capabilities_catalog()


# ---------------------------------------------------------------------------
# Administrator Session & Control Centre Endpoints (Firebase Admin Auth)
# ---------------------------------------------------------------------------


@router.post("/admin/session")
@profiled_route('endpoint')
def create_admin_session(request: Request, body: SessionCreateRequest):
    ip = request.client.host if request.client else "unknown"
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
@profiled_route('endpoint')
def revoke_admin_session(principal: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    config_auth.revoke_admin_sessions(principal.uid)
    return {"status": "ok", "revoked": True}


@router.get("/admin/me")
@profiled_route('endpoint')
def get_admin_me(principal: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return {
        "uid": principal.uid,
        "email": principal.email,
        "authTime": principal.auth_time,
        "admin": True,
    }


@router.get("/admin/overview")
@profiled_route('endpoint')
def get_admin_overview(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return _run_admin_op("loading overview", config_service.get_admin_overview)


@router.get("/admin/releases")
@profiled_route('endpoint')
def list_admin_releases(
    refresh: bool = Query(default=False),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    import updates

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
@profiled_route('endpoint')
def get_admin_capabilities(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return config_service.get_capabilities_catalog()


@router.get("/admin/published")
@profiled_route('endpoint')
def get_admin_published(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return _run_admin_op(
        "loading published configuration",
        lambda: config_service.get_config_repository().get_published().model_dump(mode="json"),
    )


@router.get("/admin/draft")
@profiled_route('endpoint')
def get_admin_draft(_: AdminPrincipal = Depends(config_auth.require_admin_auth)):
    return _run_admin_op(
        "loading draft configuration",
        lambda: config_service.get_config_repository().get_draft().model_dump(mode="json"),
    )


@router.put("/admin/draft")
@profiled_route('endpoint')
def put_admin_draft(
    body: DraftSaveRequest,
    principal: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "saving draft configuration",
        lambda: config_service.save_draft(body.config, principal).model_dump(mode="json"),
    )


@router.post("/admin/draft/validate")
@profiled_route('endpoint')
def validate_admin_draft(
    body: DraftSaveRequest,
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "validating configuration",
        lambda: config_service.validate_draft_payload(body.config),
    )


@router.post("/admin/publish")
@profiled_route('endpoint')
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
@profiled_route('endpoint')
def list_admin_revisions(
    limit: int = Query(default=30, ge=1, le=100),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "listing configuration revisions",
        lambda: {"revisions": [r.model_dump(mode="json") for r in config_service.list_revisions(limit=limit)]},
    )


@router.get("/admin/revisions/{revision}")
@profiled_route('endpoint')
def get_admin_revision(
    revision: int,
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "loading configuration revision",
        lambda: config_service.get_revision(revision).model_dump(mode="json"),
    )


@router.post("/admin/rollback")
@profiled_route('endpoint')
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
@profiled_route('endpoint')
def list_admin_audit(
    limit: int = Query(default=50, ge=1, le=200),
    _: AdminPrincipal = Depends(config_auth.require_admin_auth),
):
    return _run_admin_op(
        "loading audit events",
        lambda: {"events": [e.model_dump(mode="json") for e in config_service.list_audit_events(limit=limit)]},
    )


@router.post("/admin/hero-assets")
@profiled_route('endpoint')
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
@profiled_route('endpoint')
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
