"""Firebase Admin SDK initialization, administrator authorization, and rate limiting."""

from __future__ import annotations

import base64
from collections import OrderedDict
from datetime import timedelta
import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, Request

from config.models import AdminPrincipal

logger = logging.getLogger("laterbox_config_auth")

_APP_NAME = "laterbox_control_plane"
_firebase_import_lock = threading.Lock()
_firebase_lock = threading.Lock()
_rate_lock = threading.Lock()
_rate_buckets: OrderedDict[str, List[float]] = OrderedDict()
_MAX_ADMIN_RATE_BUCKET_KEYS = 10_000

_SESSION_COOKIE_CACHE_LOCK = threading.Lock()
_SESSION_COOKIE_CACHE: Dict[str, tuple[float, AdminPrincipal]] = {}
_SESSION_COOKIE_CACHE_TTL_SEC = 15.0
_SESSION_COOKIE_CACHE_MAX_ENTRIES = 64

ADMIN_SESSION_COOKIE_NAME = "laterbox_admin_session"


def _ensure_firebase_sdk():
    """Lazily import Firebase Admin SDK once, honoring test monkeypatches on module globals."""
    g = globals()
    if "firebase_admin" in g or "fb_auth" in g or "fb_credentials" in g:
        return g.get("firebase_admin"), g.get("fb_auth"), g.get("fb_credentials")
    with _firebase_import_lock:
        if "firebase_admin" in g or "fb_auth" in g or "fb_credentials" in g:
            return g.get("firebase_admin"), g.get("fb_auth"), g.get("fb_credentials")
        try:
            import firebase_admin as _fb_admin
            from firebase_admin import auth as _fb_auth
            from firebase_admin import credentials as _fb_credentials
        except Exception:  # pragma: no cover - defensive import
            _fb_admin = None
            _fb_auth = None
            _fb_credentials = None
        g["firebase_admin"] = _fb_admin
        g["fb_auth"] = _fb_auth
        g["fb_credentials"] = _fb_credentials
        return _fb_admin, _fb_auth, _fb_credentials


def __getattr__(name: str):
    if name in ("firebase_admin", "fb_auth", "fb_credentials"):
        _ensure_firebase_sdk()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def reset_auth_state() -> None:
    with _rate_lock:
        _rate_buckets.clear()
    with _SESSION_COOKIE_CACHE_LOCK:
        _SESSION_COOKIE_CACHE.clear()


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
    fb_admin_mod, _, fb_creds_mod = _ensure_firebase_sdk()
    if fb_admin_mod is None or fb_creds_mod is None:
        raise HTTPException(status_code=503, detail="Firebase Admin SDK is not installed.")
    with _firebase_lock:
        try:
            return fb_admin_mod.get_app(_APP_NAME)
        except ValueError:
            pass
        sa_info = _load_service_account_dict()
        if not sa_info:
            raise HTTPException(
                status_code=503,
                detail="Firebase Admin credentials are not configured on the server.",
            )
        try:
            cred = fb_creds_mod.Certificate(sa_info)
            return fb_admin_mod.initialize_app(cred, name=_APP_NAME)
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Failed initializing Firebase Admin app: %s", type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="Firebase Admin credentials could not be initialized on the server.",
            ) from exc


def _enforce_rate_limit_exceeded(bucket_key: str, *, max_requests: int, window_seconds: float) -> None:
    """Reject immediately if bucket_key has already reached max_requests, without recording a new entry."""
    now = time.monotonic()
    cutoff = now - window_seconds
    with _rate_lock:
        entries = [ts for ts in _rate_buckets.get(bucket_key, []) if ts > cutoff]
        if len(entries) >= max_requests:
            _rate_buckets[bucket_key] = entries
            _rate_buckets.move_to_end(bucket_key)
            retry_after = max(1, int(window_seconds - (now - entries[0]) + 0.999))
            raise HTTPException(
                status_code=429,
                detail="Too many administrative requests. Please wait and try again.",
                headers={"Retry-After": str(retry_after)},
            )


def check_rate_limit(bucket_key: str, *, max_requests: int, window_seconds: float) -> None:
    now = time.monotonic()
    cutoff = now - window_seconds
    with _rate_lock:
        if len(_rate_buckets) >= _MAX_ADMIN_RATE_BUCKET_KEYS:
            stale = [k for k, vals in _rate_buckets.items() if not vals or vals[-1] <= cutoff]
            for k in stale:
                _rate_buckets.pop(k, None)
            while len(_rate_buckets) >= _MAX_ADMIN_RATE_BUCKET_KEYS:
                _rate_buckets.popitem(last=False)
        entries = [ts for ts in _rate_buckets.get(bucket_key, []) if ts > cutoff]
        if len(entries) >= max_requests:
            _rate_buckets[bucket_key] = entries
            _rate_buckets.move_to_end(bucket_key)
            retry_after = max(1, int(window_seconds - (now - entries[0]) + 0.999))
            raise HTTPException(
                status_code=429,
                detail="Too many administrative requests. Please wait and try again.",
                headers={"Retry-After": str(retry_after)},
            )
        entries.append(now)
        _rate_buckets[bucket_key] = entries
        _rate_buckets.move_to_end(bucket_key)


def _client_ip(request: Request) -> str:
    import security

    return security.resolve_trusted_client_ip(request)


def verify_firebase_admin_id_token(id_token: str) -> AdminPrincipal:
    _, fb_auth_mod, _ = _ensure_firebase_sdk()
    app = get_firebase_app()
    cache_key = "id:" + hashlib.sha256(f"{id(app)}:{id(fb_auth_mod)}:{id_token}".encode("utf-8")).hexdigest()
    now_mono = time.monotonic()
    with _SESSION_COOKIE_CACHE_LOCK:
        cached = _SESSION_COOKIE_CACHE.get(cache_key)
        if cached is not None and cached[0] > now_mono:
            return cached[1].model_copy(deep=True)
        if cached is not None:
            _SESSION_COOKIE_CACHE.pop(cache_key, None)
    try:
        claims = fb_auth_mod.verify_id_token(id_token, app=app, check_revoked=True)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Firebase ID token verification failed: %s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Invalid, expired, or revoked authentication token.") from exc
    principal = _principal_from_claims(claims)
    exp_mono = time.monotonic() + _SESSION_COOKIE_CACHE_TTL_SEC
    token_exp = claims.get("exp") if isinstance(claims, dict) else None
    if isinstance(token_exp, (int, float)):
        remaining = float(token_exp) - time.time()
        if remaining <= 0:
            raise HTTPException(status_code=401, detail="Invalid, expired, or revoked authentication token.")
        exp_mono = min(exp_mono, time.monotonic() + remaining)
    with _SESSION_COOKIE_CACHE_LOCK:
        if len(_SESSION_COOKIE_CACHE) >= _SESSION_COOKIE_CACHE_MAX_ENTRIES:
            expired_keys = [k for k, (e, _p) in _SESSION_COOKIE_CACHE.items() if e <= time.monotonic()]
            for ek in expired_keys:
                _SESSION_COOKIE_CACHE.pop(ek, None)
            if len(_SESSION_COOKIE_CACHE) >= _SESSION_COOKIE_CACHE_MAX_ENTRIES:
                oldest_key = min(_SESSION_COOKIE_CACHE, key=lambda k: _SESSION_COOKIE_CACHE[k][0])
                _SESSION_COOKIE_CACHE.pop(oldest_key, None)
        _SESSION_COOKIE_CACHE[cache_key] = (exp_mono, principal.model_copy(deep=True))
    return principal


def verify_firebase_admin_session_cookie(session_cookie: str) -> AdminPrincipal:
    _, fb_auth_mod, _ = _ensure_firebase_sdk()
    app = get_firebase_app()
    cache_key = hashlib.sha256(f"{id(app)}:{id(fb_auth_mod)}:{session_cookie}".encode("utf-8")).hexdigest()
    now_mono = time.monotonic()
    with _SESSION_COOKIE_CACHE_LOCK:
        cached = _SESSION_COOKIE_CACHE.get(cache_key)
        if cached is not None and cached[0] > now_mono:
            return cached[1].model_copy(deep=True)
        if cached is not None:
            _SESSION_COOKIE_CACHE.pop(cache_key, None)
    try:
        claims = fb_auth_mod.verify_session_cookie(session_cookie, app=app, check_revoked=True)
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("Firebase session cookie verification failed: %s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Invalid, expired, or revoked admin session.") from exc
    principal = _principal_from_claims(claims)
    exp_mono = time.monotonic() + _SESSION_COOKIE_CACHE_TTL_SEC
    token_exp = claims.get("exp") if isinstance(claims, dict) else None
    if isinstance(token_exp, (int, float)):
        remaining = float(token_exp) - time.time()
        if remaining <= 0:
            raise HTTPException(status_code=401, detail="Invalid, expired, or revoked admin session.")
        exp_mono = min(exp_mono, time.monotonic() + remaining)
    with _SESSION_COOKIE_CACHE_LOCK:
        if len(_SESSION_COOKIE_CACHE) >= _SESSION_COOKIE_CACHE_MAX_ENTRIES:
            expired_keys = [k for k, (e, _p) in _SESSION_COOKIE_CACHE.items() if e <= time.monotonic()]
            for ek in expired_keys:
                _SESSION_COOKIE_CACHE.pop(ek, None)
            if len(_SESSION_COOKIE_CACHE) >= _SESSION_COOKIE_CACHE_MAX_ENTRIES:
                oldest_key = min(_SESSION_COOKIE_CACHE, key=lambda k: _SESSION_COOKIE_CACHE[k][0])
                _SESSION_COOKIE_CACHE.pop(oldest_key, None)
        _SESSION_COOKIE_CACHE[cache_key] = (exp_mono, principal.model_copy(deep=True))
    return principal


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
    _, fb_auth_mod, _ = _ensure_firebase_sdk()
    principal = verify_firebase_admin_id_token(id_token)
    app = get_firebase_app()
    expires_delta = timedelta(hours=max(1, min(24, expires_hours)))
    try:
        cookie = fb_auth_mod.create_session_cookie(id_token, expires_in=expires_delta, app=app)
    except Exception as exc:
        logger.warning("Failed creating Firebase session cookie: %s", type(exc).__name__)
        raise HTTPException(status_code=401, detail="Unable to establish administrator session.") from exc
    return principal, cookie


def revoke_admin_sessions(uid: str) -> None:
    _, fb_auth_mod, _ = _ensure_firebase_sdk()
    app = get_firebase_app()
    fb_auth_mod.revoke_refresh_tokens(uid, app=app)
    with _SESSION_COOKIE_CACHE_LOCK:
        to_remove = [k for k, (_e, p) in _SESSION_COOKIE_CACHE.items() if p.uid == uid]
        for k in to_remove:
            _SESSION_COOKIE_CACHE.pop(k, None)


def require_admin_auth(request: Request) -> AdminPrincipal:
    """
    Independently authenticates and authorizes an administrator via Firebase ID token
    or Firebase session cookie. Never trusts client-provided role headers or App Check.
    """
    ip = _client_ip(request)
    is_write = request.method.upper() in ("POST", "PUT", "PATCH", "DELETE")

    # Enforce auth-failure backoff BEFORE calling Firebase Admin verification
    # so credential-stuffing floods cannot amplify outbound Firebase calls.
    _enforce_rate_limit_exceeded(f"admin:auth_fail:{ip}", max_requests=60, window_seconds=60.0)

    auth_header = request.headers.get("authorization", "").strip()
    bearer_token = ""
    if auth_header.lower().startswith("bearer "):
        bearer_token = auth_header[7:].strip()

    session_cookie = (
        request.headers.get("x-firebase-session", "").strip()
        or request.cookies.get(ADMIN_SESSION_COOKIE_NAME, "").strip()
    )

    principal: Optional[AdminPrincipal] = None
    try:
        if session_cookie:
            principal = verify_firebase_admin_session_cookie(session_cookie)
        elif bearer_token:
            principal = verify_firebase_admin_id_token(bearer_token)
    except HTTPException:
        check_rate_limit(f"admin:auth_fail:{ip}", max_requests=60, window_seconds=60.0)
        raise

    if principal is None:
        check_rate_limit(f"admin:auth_fail:{ip}", max_requests=60, window_seconds=60.0)
        raise HTTPException(status_code=401, detail="Administrator authentication required.")

    check_rate_limit(
        f"admin:{'w' if is_write else 'r'}:uid:{principal.uid}",
        max_requests=30 if is_write else 300,
        window_seconds=60.0,
    )
    return principal
