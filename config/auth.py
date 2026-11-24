"""Firebase Admin SDK initialization, administrator authorization, and rate limiting."""

from __future__ import annotations

import base64
from datetime import timedelta
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, Request

from config.models import AdminPrincipal

logger = logging.getLogger("laterbox_config_auth")

try:
    import firebase_admin
    from firebase_admin import auth as fb_auth
    from firebase_admin import credentials as fb_credentials
except Exception:  # pragma: no cover - defensive import
    firebase_admin = None
    fb_auth = None
    fb_credentials = None

_APP_NAME = "laterbox_control_plane"
_firebase_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets: Dict[str, List[float]] = {}

ADMIN_SESSION_COOKIE_NAME = "laterbox_admin_session"


def reset_auth_state() -> None:
    with _rate_lock:
        _rate_buckets.clear()


def _load_service_account_dict() -> Optional[Dict[str, Any]]:
    raw_json = (
        os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
        or os.environ.get("FIREBASE_CREDENTIALS_JSON", "").strip()
    )
    if raw_json:
        if (raw_json.startswith('"') and raw_json.endswith('"')) or (
            raw_json.startswith("'") and raw_json.endswith("'")
        ):
            raw_json = raw_json[1:-1].strip()
        if not raw_json.startswith("{"):
            try:
                raw_json = base64.b64decode(raw_json).decode("utf-8")
            except Exception as exc:
                raise HTTPException(
                    status_code=503,
                    detail="Firebase service account configuration is malformed.",
                ) from exc
        try:
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict) and parsed.get("private_key") and parsed.get("client_email"):
                return parsed
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail="Firebase service account JSON could not be parsed.",
            ) from exc

    project_id = os.environ.get("FIREBASE_PROJECT_ID", "").strip()
    client_email = os.environ.get("FIREBASE_CLIENT_EMAIL", "").strip()
    private_key = os.environ.get("FIREBASE_PRIVATE_KEY", "").strip()
    if project_id and client_email and private_key:
        if "\\n" in private_key and "\n" not in private_key:
            private_key = private_key.replace("\\n", "\n")
        return {
            "type": "service_account",
            "project_id": project_id,
            "client_email": client_email,
            "private_key": private_key,
            "token_uri": "https://oauth2.googleapis.com/token",
        }
    return None


def get_firebase_app():
    if firebase_admin is None or fb_credentials is None:
        raise HTTPException(status_code=503, detail="Firebase Admin SDK is not installed.")
    with _firebase_lock:
        try:
            return firebase_admin.get_app(_APP_NAME)
        except ValueError:
            pass
        sa_info = _load_service_account_dict()
        if not sa_info:
            raise HTTPException(
                status_code=503,
                detail="Firebase Admin credentials are not configured on the server.",
            )
        try:
            cred = fb_credentials.Certificate(sa_info)
            return firebase_admin.initialize_app(cred, name=_APP_NAME)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed initializing Firebase Admin app: %s", type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="Firebase Admin credentials could not be initialized on the server.",
            ) from exc


def check_rate_limit(bucket_key: str, *, max_requests: int, window_seconds: float) -> None:
    now = time.monotonic()
    cutoff = now - window_seconds
    with _rate_lock:
        entries = [ts for ts in _rate_buckets.get(bucket_key, []) if ts > cutoff]
        if len(entries) >= max_requests:
            raise HTTPException(
                status_code=429,
                detail="Too many administrative requests. Please wait and try again.",
                headers={"Retry-After": str(max(1, int(window_seconds)))},
            )
        entries.append(now)
        _rate_buckets[bucket_key] = entries


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def verify_firebase_admin_id_token(id_token: str) -> AdminPrincipal:
    app = get_firebase_app()
    try:
        claims = fb_auth.verify_id_token(id_token, app=app, check_revoked=True)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Firebase ID token verification failed: %s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Invalid, expired, or revoked authentication token.") from exc
    return _principal_from_claims(claims)


def verify_firebase_admin_session_cookie(session_cookie: str) -> AdminPrincipal:
    app = get_firebase_app()
    try:
        claims = fb_auth.verify_session_cookie(session_cookie, app=app, check_revoked=True)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Firebase session cookie verification failed: %s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Invalid, expired, or revoked admin session.") from exc
    return _principal_from_claims(claims)


def _principal_from_claims(claims: Dict[str, Any]) -> AdminPrincipal:
    if not isinstance(claims, dict) or not claims.get("uid") and not claims.get("sub"):
        raise HTTPException(status_code=401, detail="Authentication token missing subject.")
    if claims.get("admin") is not True:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: account does not have server-assigned administrator authorization.",
        )
    uid = str(claims.get("uid") or claims.get("sub"))
    email = str(claims.get("email") or "").strip()
    return AdminPrincipal(
        uid=uid,
        email=email,
        auth_time=claims.get("auth_time"),
        claims=claims,
    )


def create_admin_session_cookie(id_token: str, expires_hours: int = 8) -> tuple[AdminPrincipal, str]:
    principal = verify_firebase_admin_id_token(id_token)
    app = get_firebase_app()
    expires_delta = timedelta(hours=max(1, min(24, expires_hours)))
    try:
        cookie = fb_auth.create_session_cookie(id_token, expires_in=expires_delta, app=app)
    except Exception as exc:
        logger.warning("Failed creating Firebase session cookie: %s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Unable to establish administrator session.") from exc
    return principal, cookie


def revoke_admin_sessions(uid: str) -> None:
    app = get_firebase_app()
    fb_auth.revoke_refresh_tokens(uid, app=app)


def require_admin_auth(request: Request) -> AdminPrincipal:
    """
    Independently authenticates and authorizes an administrator via Firebase ID token
    or Firebase session cookie. Never trusts client-provided role headers or App Check.
    """
    ip = _client_ip(request)
    is_write = request.method.upper() in ("POST", "PUT", "PATCH", "DELETE")
    check_rate_limit(
        f"admin:{'w' if is_write else 'r'}:{ip}",
        max_requests=30 if is_write else 120,
        window_seconds=60.0,
    )

    auth_header = request.headers.get("authorization", "").strip()
    bearer_token = ""
    if auth_header.lower().startswith("bearer "):
        bearer_token = auth_header[7:].strip()

    session_cookie = (
        request.headers.get("x-firebase-session", "").strip()
        or request.cookies.get(ADMIN_SESSION_COOKIE_NAME, "").strip()
    )

    if session_cookie:
        return verify_firebase_admin_session_cookie(session_cookie)
    if bearer_token:
        return verify_firebase_admin_id_token(bearer_token)

    raise HTTPException(status_code=401, detail="Administrator authentication required.")
