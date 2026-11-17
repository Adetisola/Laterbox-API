"""Access control, validation, and operational hardening for MovieBox API."""
import os
import re
import secrets
from typing import List, Optional

from fastapi import HTTPException, Request

_TRUTHY = {"1", "true", "yes", "on"}
_SUBJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def is_truthy_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in _TRUTHY


def get_api_key() -> Optional[str]:
    val = os.environ.get("MOVIEBOX_API_KEY", "").strip()
    return val or None


def get_admin_token() -> Optional[str]:
    val = os.environ.get("MOVIEBOX_ADMIN_TOKEN", "").strip()
    return val or get_api_key()


def get_cors_origins() -> List[str]:
    raw = os.environ.get("MOVIEBOX_CORS_ORIGINS", "").strip()
    if not raw:
        return ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


def _extract_presented_token(request: Request) -> Optional[str]:
    api_key_header = request.headers.get("x-api-key", "").strip()
    if api_key_header:
        return api_key_header
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    return None


def require_api_auth(request: Request) -> None:
    """Enforces optional MOVIEBOX_API_KEY (or fail-closed MOVIEBOX_REQUIRE_AUTH=1)."""
    configured_key = get_api_key()
    require_auth = is_truthy_env("MOVIEBOX_REQUIRE_AUTH", default=False)
    if require_auth and not configured_key:
        raise HTTPException(
            status_code=503,
            detail="API authentication is required but MOVIEBOX_API_KEY is not configured.",
        )
    if not configured_key:
        return
    presented = _extract_presented_token(request)
    if not presented or not secrets.compare_digest(presented, configured_key):
        raise HTTPException(status_code=401, detail="Unauthorized")


def require_diagnostics_auth(request: Request) -> None:
    """Disables /diagnostics/egress unless explicitly enabled and authenticated."""
    if not is_truthy_env("MOVIEBOX_ENABLE_DIAGNOSTICS", default=False):
        raise HTTPException(status_code=404, detail="Not found")
    admin_token = get_admin_token()
    if not admin_token:
        raise HTTPException(
            status_code=403,
            detail="Diagnostics endpoint requires MOVIEBOX_ADMIN_TOKEN or MOVIEBOX_API_KEY.",
        )
    presented = _extract_presented_token(request)
    if not presented or not secrets.compare_digest(presented, admin_token):
        raise HTTPException(status_code=401, detail="Unauthorized")


def validate_subject_id(subject_id: str) -> str:
    clean = (subject_id or "").strip()
    if not _SUBJECT_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid subject_id")
    return clean
