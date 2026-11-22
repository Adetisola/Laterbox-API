"""Access control, validation, and operational hardening for MovieBox API."""
import os
import re
import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Set

import httpx
import jwt
from fastapi import HTTPException, Request, Response

_TRUTHY = {"1", "true", "yes", "on"}
_SUBJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
APPCHECK_JWKS_URL = "https://firebaseappcheck.googleapis.com/v1/jwks"
_JWKS_TTL_SECONDS = 3600.0
_JWKS_MIN_REFRESH_INTERVAL_SECONDS = 60.0

_jwks_lock = threading.Lock()
_jwks_cache: Optional[Dict[str, Any]] = None
_jwks_fetched_at: float = 0.0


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


def get_website_metadata_key() -> Optional[str]:
    val = os.environ.get("LATERBOX_SHARE_METADATA_KEY", "").strip()
    return val or None


def get_firebase_project_number() -> Optional[str]:
    val = os.environ.get("FIREBASE_PROJECT_NUMBER", "").strip()
    return val or None


def get_allowed_appcheck_app_ids() -> Set[str]:
    raw = os.environ.get("MOVIEBOX_APPCHECK_ALLOWED_APP_IDS", "").strip()
    if not raw:
        return set()
    return {item.strip() for item in raw.split(",") if item.strip()}


def get_cors_origins() -> List[str]:
    raw = os.environ.get("MOVIEBOX_CORS_ORIGINS", "").strip()
    if not raw:
        return ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or ["*"]


def reset_jwks_cache() -> None:
    global _jwks_cache, _jwks_fetched_at
    with _jwks_lock:
        _jwks_cache = None
        _jwks_fetched_at = 0.0


def _fetch_appcheck_jwks() -> Dict[str, Any]:
    with httpx.Client(timeout=5.0) as client:
        resp = client.get(APPCHECK_JWKS_URL)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
            raise ValueError("Invalid App Check JWKS payload")
        return payload


def _get_jwks(force_refresh: bool = False) -> Dict[str, Any]:
    global _jwks_cache, _jwks_fetched_at
    now = time.monotonic()
    with _jwks_lock:
        if (
            not force_refresh
            and _jwks_cache is not None
            and (now - _jwks_fetched_at) < _JWKS_TTL_SECONDS
        ):
            return _jwks_cache
        if (
            force_refresh
            and _jwks_cache is not None
            and (now - _jwks_fetched_at) < _JWKS_MIN_REFRESH_INTERVAL_SECONDS
        ):
            return _jwks_cache

    fresh = _fetch_appcheck_jwks()
    with _jwks_lock:
        _jwks_cache = fresh
        _jwks_fetched_at = time.monotonic()
    return fresh


def verify_app_check_token(
    token: str,
    project_number: str,
    allowed_app_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    if not token:
        raise ValueError("Missing App Check token")
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise ValueError(f"Malformed App Check header: {exc}") from exc

    alg = header.get("alg")
    if alg != "RS256":
        raise ValueError("Unsupported App Check signing algorithm")
    kid = header.get("kid")
    if not kid:
        raise ValueError("App Check token missing kid")

    jwks_data = _get_jwks(force_refresh=False)
    jwk_set = jwt.PyJWKSet.from_dict(jwks_data)
    signing_key = next((k for k in jwk_set.keys if k.key_id == kid), None)
    if signing_key is None:
        jwks_data = _get_jwks(force_refresh=True)
        jwk_set = jwt.PyJWKSet.from_dict(jwks_data)
        signing_key = next((k for k in jwk_set.keys if k.key_id == kid), None)
    if signing_key is None:
        raise ValueError("Unknown App Check signing key")

    try:
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=f"projects/{project_number}",
            issuer=f"https://firebaseappcheck.googleapis.com/{project_number}",
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            leeway=30,
        )
    except jwt.PyJWTError as exc:
        raise ValueError(f"App Check verification failed: {exc}") from exc

    iat = claims.get("iat")
    if not isinstance(iat, (int, float)) or iat > time.time() + 30:
        raise ValueError("App Check token issuance time is invalid")

    sub = str(claims.get("sub") or claims.get("app_id") or "").strip()
    if not sub:
        raise ValueError("App Check token missing subject")
    if allowed_app_ids and sub not in allowed_app_ids:
        raise ValueError("App Check token subject is not in allowed app IDs")

    return claims


def _extract_presented_token(request: Request) -> Optional[str]:
    api_key_header = (
        request.headers.get("x-api-key", "").strip()
        or request.headers.get("x-laterbox-api-key", "").strip()
    )
    if api_key_header:
        return api_key_header
    auth_header = request.headers.get("authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    return None


def require_api_auth(request: Request, response: Response) -> None:
    """Enforces Firebase App Check and/or legacy MOVIEBOX_API_KEY dual-accept."""
    configured_key = get_api_key()
    project_number = get_firebase_project_number()
    require_auth = is_truthy_env("MOVIEBOX_REQUIRE_AUTH", default=False)
    require_appcheck = is_truthy_env("MOVIEBOX_REQUIRE_APPCHECK", default=False)
    allow_legacy = is_truthy_env("MOVIEBOX_ALLOW_LEGACY_API_KEY", default=True)
    allowed_app_ids = get_allowed_appcheck_app_ids()

    if require_appcheck and not project_number and (not allow_legacy or not configured_key):
        raise HTTPException(
            status_code=503,
            detail="Firebase App Check is required but FIREBASE_PROJECT_NUMBER is not configured.",
        )

    if require_auth and not configured_key and not project_number:
        raise HTTPException(
            status_code=503,
            detail="API authentication is required but no verifier or MOVIEBOX_API_KEY is configured.",
        )

    # Open dev mode only when neither auth nor key/project verifier is configured/required
    if not require_auth and not require_appcheck and not configured_key and not project_number:
        return

    app_check_token = request.headers.get("x-firebase-appcheck", "").strip()
    legacy_token = _extract_presented_token(request)
    app_check_error: Optional[str] = None

    if app_check_token:
        if not project_number:
            app_check_error = "Firebase App Check verifier is not configured on the server"
        else:
            try:
                verify_app_check_token(
                    app_check_token,
                    project_number=project_number,
                    allowed_app_ids=allowed_app_ids or None,
                )
                request.state.auth_method = "appcheck"
                request.state.legacy_auth_deprecated = False
                return
            except Exception as exc:
                app_check_error = str(exc)

    can_accept_legacy = (
        allow_legacy
        and not require_appcheck
        and configured_key is not None
        and legacy_token is not None
        and secrets.compare_digest(legacy_token, configured_key)
    )
    if can_accept_legacy:
        request.state.auth_method = "legacy_api_key"
        request.state.legacy_auth_deprecated = True
        response.headers["Deprecation"] = "true"
        return

    if app_check_error:
        raise HTTPException(status_code=401, detail=f"Unauthorized: {app_check_error}")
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


def require_website_metadata_auth(request: Request) -> None:
    """Authenticates server-to-server public share metadata fetches from Laterbox Website."""
    expected_key = get_website_metadata_key()
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="Website share metadata key is not configured.",
        )
    presented = (
        request.headers.get("x-laterbox-share-key", "").strip()
        or _extract_presented_token(request)
    )
    if not presented or not secrets.compare_digest(presented, expected_key):
        raise HTTPException(status_code=401, detail="Unauthorized")


_STAFF_ID_RE = re.compile(r"^\d{1,32}$")


def validate_subject_id(subject_id: str) -> str:
    clean = (subject_id or "").strip()
    if not _SUBJECT_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid subject_id")
    return clean


def validate_staff_id(staff_id: str) -> str:
    clean = (staff_id or "").strip()
    if not _STAFF_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid staff_id")
    return clean

