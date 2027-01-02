"""Access control, validation, and operational hardening for MovieBox API."""
from __future__ import annotations

from collections import OrderedDict, deque
import hashlib
import hmac
import ipaddress
import os
import re
import secrets
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, quote, urlencode

from fastapi import HTTPException, Request, Response


def _get_httpx():
    mod = globals().get("httpx")
    if mod is None:
        import httpx as _httpx
        globals()["httpx"] = _httpx
        return _httpx
    return mod


def _get_jwt():
    mod = globals().get("jwt")
    if mod is None:
        import jwt as _jwt
        globals()["jwt"] = _jwt
        return _jwt
    return mod


def __getattr__(name: str):
    if name == "httpx":
        return _get_httpx()
    if name == "jwt":
        return _get_jwt()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_TRUTHY = {"1", "true", "yes", "on"}
_SUBJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SHARE_SUBJECT_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,120}$")
APPCHECK_JWKS_URL = "https://firebaseappcheck.googleapis.com/v1/jwks"
_JWKS_TTL_SECONDS = 3600.0
_JWKS_MIN_REFRESH_INTERVAL_SECONDS = 60.0

_jwks_lock = threading.Lock()
_jwks_refresh_lock = threading.Lock()
_jwks_cache: Optional[Dict[str, Any]] = None
_jwks_fetched_at: float = 0.0
_jwks_generation: int = 0
_jwks_parsed_generation: int = -1
_jwks_parsed_keys: Dict[str, Any] = {}
_jwks_http_client: Any = None

_APPCHECK_VERIFIED_LOCK = threading.Lock()
_APPCHECK_VERIFIED_CACHE: "OrderedDict[Tuple[int, str, bytes], Tuple[float, Dict[str, Any]]]" = OrderedDict()
_APPCHECK_VERIFIED_MAX_ENTRIES = 4096
_APPCHECK_VERIFIED_MAX_TTL_SEC = 120.0

_guest_rate_lock = threading.Lock()
_guest_rate_buckets: "OrderedDict[str, deque]" = OrderedDict()
_guest_failure_buckets: "OrderedDict[str, deque]" = OrderedDict()
_MAX_RATE_BUCKET_KEYS = 5000
_MAX_GUEST_RATE_WINDOW_SEC = 300.0
_last_rate_prune_mono: float = 0.0
_last_rate_prune_by_map: Dict[int, float] = {}

# Explicit allowlist of (HTTP_METHOD, FastAPI_route_template) accessible via lower-trust
# Firebase Anonymous guest authentication. Bounded /ai/v1/capabilities/manifest,
# /ai/v1/chat/stream, and /api/assistant/tts routes are guest-allowlisted with
# per-UID/per-IP quotas, while admin, diagnostics, /ai/v1/titles/generate,
# /ai/v1/chat/action-result, /ai/v1/capabilities/evaluate, share metadata,
# root info, and cache invalidation routes fail closed with HTTP 403.
GUEST_ALLOWED_ROUTES: Dict[Tuple[str, str], str] = {
    ("GET", "/config/v1/published"): "config",
    ("GET", "/config/v1/stream"): "config",
    ("GET", "/config/v1/notices"): "config",
    ("GET", "/notices"): "config",
    ("GET", "/config/v1/capabilities"): "config",
    ("GET", "/updates/laterbox/latest"): "updates",
    ("GET", "/updates/laterbox/assets/{asset_id}/download-url"): "updates",
    ("GET", "/home"): "catalogue",
    ("GET", "/movies"): "catalogue",
    ("GET", "/tv-series"): "catalogue",
    ("GET", "/api/movies"): "catalogue",
    ("GET", "/api/tv-series"): "catalogue",
    ("GET", "/api/browse"): "catalogue",
    ("GET", "/api/catalogue"): "catalogue",
    ("GET", "/search"): "catalogue",
    ("GET", "/search/suggest"): "catalogue",
    ("GET", "/detail/{subject_id}"): "catalogue",
    ("POST", "/movies/metadata/runtimes"): "catalogue",
    ("GET", "/episodes/{subject_id}"): "catalogue",
    ("GET", "/episodes/{subject_id}/sizes"): "catalogue",
    ("GET", "/episodes/{subject_id}/metadata"): "catalogue",
    ("GET", "/staff/{staff_id}/titles"): "catalogue",
    ("GET", "/api/stream/{subject_id}"): "stream",
    ("GET", "/api/stream/{subject_id}/captions"): "stream",
    ("GET", "/api/segments/{subject_id}"): "catalogue",
    ("POST", "/api/inbox/resolve/twitter"): "inbox",
    ("POST", "/api/inbox/resolve/instagram"): "inbox",
    ("POST", "/api/inbox/resolve/spotify"): "inbox",
    ("GET", "/api/inbox/download/instagram"): "inbox",
    ("POST", "/api/assistant/tts"): "tts",
    ("GET", "/ai/v1/capabilities/manifest"): "ai_manifest",
    ("POST", "/ai/v1/chat/stream"): "chat",
    ("POST", "/ai/v1/chat/summarize"): "chat",
    ("POST", "/ai/v1/digest"): "chat",
    ("POST", "/ai/v1/transcribe"): "tts",
    ("POST", "/analytics/v1/ingest"): "analytics",
    ("POST", "/notifications/v1/events"): "notifications",
    ("POST", "/ei/v2/signals/batch"): "ei_signals",
    ("GET", "/ei/v2/understanding/profile"): "ei_understanding",
    ("POST", "/ei/v2/understanding/refresh"): "ei_understanding",
    ("POST", "/ei/v2/media/analyze"): "ei_media",
    ("GET", "/ei/v2/media/profile/{media_key}"): "ei_media",
    ("POST", "/ei/v2/recommendations"): "ei_recommendations",
    ("POST", "/ei/v2/assistant/context"): "ei_assistant",
    ("POST", "/ei/v2/sync/push"): "ei_sync",
    ("GET", "/ei/v2/sync/pull"): "ei_sync",
    ("DELETE", "/ei/v2/account/data"): "ei_sync",
    ("GET", "/ei/v3/consent"): "ei_understanding",
    ("POST", "/ei/v3/consent"): "ei_understanding",
    ("POST", "/ei/v3/ingest"): "ei_signals",
    ("GET", "/ei/v3/understanding"): "ei_understanding",
    ("POST", "/ei/v3/understanding/refresh"): "ei_understanding",
    ("POST", "/ei/v3/compose"): "ei_recommendations",
    ("POST", "/ei/v3/catalog/resolve"): "ei_recommendations",
    ("POST", "/ei/v3/feedback"): "ei_signals",
    ("GET", "/ei/v3/metrics"): "ei_understanding",
    ("DELETE", "/ei/v3/account/data"): "ei_sync",
    ("POST", "/watch-party/v1/rooms"): "watch_party_create",
    ("GET", "/watch-party/v1/rooms/my-active"): "watch_party_poll",
    ("GET", "/watch-party/v1/rooms/history"): "watch_party_poll",
    ("GET", "/watch-party/v1/rooms/{invite_token}"): "watch_party_poll",
    ("POST", "/watch-party/v1/rooms/{invite_token}/join"): "watch_party_join",
    ("POST", "/watch-party/v1/rooms/{invite_token}/verify-passcode"): "watch_party_join",
    ("GET", "/watch-party/v1/rooms/{invite_token}/state"): "watch_party_poll",
    ("POST", "/watch-party/v1/rooms/{invite_token}/heartbeat"): "watch_party_poll",
    ("POST", "/watch-party/v1/rooms/{invite_token}/leave"): "watch_party_join",
    ("POST", "/watch-party/v1/rooms/{invite_token}/cancel"): "watch_party_join",
    ("PUT", "/watch-party/v1/rooms/{invite_token}/queue"): "watch_party_join",
    ("POST", "/watch-party/v1/rooms/{invite_token}/queue/advance"): "watch_party_join",
    ("POST", "/watch-party/v1/rooms/{invite_token}/reactions"): "watch_party_react",
    ("GET", "/watch-party/v1/rooms/{invite_token}/reactions"): "watch_party_react",
    ("GET", "/watch-party/v1/rooms/{invite_token}/reactions/stream"): "watch_party_react",
}

# Additional routes allowed for verified non-anonymous Firebase user accounts
# authenticating via X-Laterbox-User-Token fallback (kept closed to anonymous guests).
ACCOUNT_ALLOWED_ROUTES: Dict[Tuple[str, str], str] = {
    **GUEST_ALLOWED_ROUTES,
    ("POST", "/ai/v1/titles/generate"): "chat",
    ("POST", "/ai/v1/chat/action-result"): "chat",
    ("POST", "/ai/v1/capabilities/evaluate"): "ai_manifest",
}

# (max_requests_per_uid, max_requests_per_ip, window_seconds)
_GUEST_CATEGORY_LIMITS: Dict[str, Tuple[int, int, float]] = {
    "config": (30, 60, 60.0),
    "updates": (15, 30, 60.0),
    "catalogue": (60, 120, 60.0),
    "stream": (20, 40, 60.0),
    "inbox": (30, 60, 60.0),
    "tts": (20, 40, 60.0),
    "chat": (20, 40, 60.0),
    "ai_manifest": (30, 60, 60.0),
    "analytics": (15, 30, 60.0),
    "notifications": (15, 30, 60.0),
    "ei_signals": (40, 80, 60.0),
    "ei_understanding": (20, 40, 60.0),
    "ei_media": (40, 80, 60.0),
    "ei_recommendations": (30, 60, 60.0),
    "ei_assistant": (30, 60, 60.0),
    "ei_sync": (30, 60, 60.0),
    "watch_party_create": (8, 16, 300.0),
    "watch_party_join": (20, 40, 60.0),
    "watch_party_poll": (40, 80, 60.0),
    "watch_party_react": (60, 120, 60.0),
    "account": (30, 60, 60.0),
}
_GUEST_FAILURE_MAX_ATTEMPTS = 20
_GUEST_FAILURE_WINDOW_SECONDS = 300.0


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


def get_website_service_key() -> Optional[str]:
    """Returns the shared HMAC secret for website-to-backend request signing.

    Returns None when not configured; callers treat an unset key as
    "unverified website" rather than failing closed globally.
    """
    val = os.environ.get("LATERBOX_WEB_SERVICE_KEY", "").strip()
    return val or None


WEBSITE_SERVICE_HEADER = "X-Laterbox-Web-Service"
WEBSITE_SERVICE_PROTOCOL = "v1"
WEBSITE_SERVICE_MAX_CLOCK_SKEW_SECONDS = 60

# Exact method + route-template allowlist for website compatibility exemption.
# Only these routes may be exempted from Android version enforcement when a
# verified website-service signature is presented. No prefix matching.
WEBSITE_ROUTE_ALLOWLIST: Set[Tuple[str, str]] = {
    ("GET", "/home"),
    ("GET", "/movies"),
    ("GET", "/tv-series"),
    ("GET", "/search"),
    ("GET", "/search/suggest"),
    ("GET", "/detail/{subject_id}"),
    ("GET", "/api/stream/{subject_id}"),
    ("GET", "/api/stream/{subject_id}/captions"),
    ("POST", "/api/inbox/resolve/twitter"),
    ("POST", "/api/inbox/resolve/instagram"),
    ("POST", "/api/inbox/resolve/spotify"),
}


def _build_web_service_canonical(
    method: str,
    path_template: str,
    canonical_query: str,
    timestamp: int,
    nonce: str,
    body_hash: str,
) -> str:
    """Builds the canonical request string for website-service HMAC.

    Must match the website signer exactly (LF-joined):
      v1
      <METHOD>
      <PATH_TEMPLATE>
      <CANONICAL_QUERY>
      <TIMESTAMP>
      <NONCE>
      <BODY_HASH>
    """
    return "\n".join(
        [
            WEBSITE_SERVICE_PROTOCOL,
            method.upper(),
            path_template,
            canonical_query,
            str(timestamp),
            nonce,
            body_hash,
        ]
    )


def _canonicalize_query(query: str) -> str:
    """Canonicalizes a query string for HMAC signing.

    Keys and values are percent-encoded, sorted by key then value,
    and joined with &. Empty string when no query parameters.
    """
    if not query or not query.strip():
        return ""

    pairs = parse_qsl(query, keep_blank_values=True)
    pairs.sort(key=lambda kv: (kv[0], kv[1]))
    return urlencode(
        pairs, quote_via=lambda s, safe="", encoding=None, errors=None: quote(s, safe="!'()*")
    )


def _hash_body(body_bytes: Optional[bytes]) -> str:
    """Returns lowercase hex SHA-256 of request body bytes.

    Empty or missing bodies are represented as an empty string, matching
    the website signer's hashBody() which returns "" for null/empty bodies.
    """
    if not body_bytes:
        return ""
    return hashlib.sha256(body_bytes).hexdigest()


class NonceStore:
    """Abstract interface for nonce replay-protection storage.

    Production deployments on Vercel/serverless should use a shared store
    (e.g. Firestore or Redis) so that nonce rejection works across
    function instances. This base class documents the required contract.
    """

    def record_if_absent(self, nonce: str, ttl_seconds: int) -> bool:
        """Atomically records a nonce if it has not been seen before.

        Returns True if the nonce was recorded (first sighting), False if
        the nonce was already present (replay attempt).
        """
        raise NotImplementedError


class InMemoryNonceStore(NonceStore):
    """Thread-safe in-memory nonce store with TTL-based expiration.

    Suitable for single-instance deployments and testing. Not safe for
    multi-instance/serverless production use because nonces are not
    shared across processes.
    """

    def __init__(self) -> None:
        self._nonces: "OrderedDict[str, float]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_entries = 50_000

    def record_if_absent(self, nonce: str, ttl_seconds: int) -> bool:
        now = time.time()
        with self._lock:
            # O(1) amortized head-eviction for uniform-TTL nonces.
            while self._nonces:
                oldest_k, oldest_exp = next(iter(self._nonces.items()))
                if oldest_exp <= now:
                    self._nonces.popitem(last=False)
                else:
                    break
            existing = self._nonces.get(nonce)
            if existing is not None:
                if existing > now:
                    return False
                self._nonces.pop(nonce, None)
            if len(self._nonces) >= self._max_entries:
                expired = [k for k, v in self._nonces.items() if v <= now]
                for k in expired:
                    self._nonces.pop(k, None)
                if len(self._nonces) >= self._max_entries:
                    return False
            self._nonces[nonce] = now + ttl_seconds
            return True

    def clear(self) -> None:
        """Remove all recorded nonces (for testing)."""
        with self._lock:
            self._nonces.clear()


# Module-level nonce store. Replace with a shared-store implementation
# (e.g. Firestore-backed) for multi-instance production deployments.
nonce_store: NonceStore = InMemoryNonceStore()


def _verify_web_service_request(
    request: Request,
    website_service_key: Optional[str],
) -> bool:
    """Verifies the X-Laterbox-Web-Service HMAC signature on a request.

    Returns True when the signature is valid, the timestamp is within the
    allowed clock skew, and the key is configured. Returns False otherwise.
    Never raises — failures simply mean "unverified website".
    """
    if not website_service_key:
        return False

    header_value = request.headers.get(WEBSITE_SERVICE_HEADER, "").strip()
    if not header_value:
        return False

    if not header_value.startswith(f"{WEBSITE_SERVICE_PROTOCOL}="):
        return False

    payload = header_value[len(f"{WEBSITE_SERVICE_PROTOCOL}="):]
    parts = payload.split(".")
    if len(parts) != 3:
        return False

    timestamp_str, nonce, signature = parts
    if not timestamp_str or not nonce or not signature:
        return False

    try:
        timestamp = int(timestamp_str)
    except ValueError:
        return False

    if timestamp <= 0:
        return False

    now = int(time.time())
    if abs(now - timestamp) > WEBSITE_SERVICE_MAX_CLOCK_SKEW_SECONDS:
        return False

    # Rebuild the canonical string from the actual request.
    # Use the actual URL pathname (e.g. /detail/12345), NOT the route
    # template (/detail/{subject_id}), so signatures bind to specific
    # resources and cannot be replayed across different IDs.
    actual_path = request.url.path or ""
    if not actual_path:
        return False

    raw_query = str(request.url.query) if request.url.query else ""
    canonical_query = _canonicalize_query(raw_query)

    # Body hash verification: the middleware caches the raw body on
    # request.state._raw_body so it can be hashed here and still be
    # available to downstream route handlers.
    # Missing or unavailable body state fails closed for signed requests.
    body_bytes = getattr(request.state, "_raw_body", None)
    if body_bytes is None:
        return False
    body_hash = _hash_body(body_bytes)

    canonical = _build_web_service_canonical(
        request.method,
        actual_path,
        canonical_query,
        timestamp,
        nonce,
        body_hash,
    )

    expected = hmac.new(
        website_service_key.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()

    if not secrets.compare_digest(expected, signature):
        return False

    # Replay protection: atomically record the nonce ONLY after all
    # verification checks have passed. An invalid signature must not
    # consume a nonce. TTL must span the full [-skew, +skew] acceptance
    # window so a valid timestamp cannot be replayed after early eviction.
    nonce_ttl_seconds = (WEBSITE_SERVICE_MAX_CLOCK_SKEW_SECONDS * 2) + 1
    if not nonce_store.record_if_absent(nonce, nonce_ttl_seconds):
        return False

    return True


DEFAULT_PUBLIC_SITE_URL = "https://laterbox.xyz"

DEFAULT_CORS_ORIGINS: List[str] = [
    "https://laterbox.xyz",
    "https://www.laterbox.xyz",
    "https://admin.laterbox.xyz",
    "https://laterbox-website.vercel.app",
    "https://laterbox-control-centre.vercel.app",
]


def get_public_site_url() -> str:
    raw = os.environ.get("LATERBOX_PUBLIC_SITE_URL", "").strip().rstrip("/")
    if raw.startswith("https://") or raw.startswith("http://"):
        return raw
    return DEFAULT_PUBLIC_SITE_URL


def _parse_origin_list(raw: str) -> List[str]:
    """Parse comma-separated origins; drops wildcards/blank entries and trailing slashes."""
    out: List[str] = []
    for item in (raw or "").split(","):
        origin = item.strip().rstrip("/")
        if not origin or origin == "*" or "*" in origin:
            continue
        if origin not in out:
            out.append(origin)
    return out


def get_cors_origins() -> List[str]:
    """
    Explicit browser-origin allowlist (never a wildcard). Production origins come from
    MOVIEBOX_CORS_ORIGINS (falls back to the official website and Control Centre origins).
    Development origins (e.g. http://localhost:3000) are opt-in via MOVIEBOX_CORS_DEV_ORIGINS only.
    Native Android requests are not subject to browser CORS.
    """
    origins = _parse_origin_list(os.environ.get("MOVIEBOX_CORS_ORIGINS", "")) or list(DEFAULT_CORS_ORIGINS)
    for dev in _parse_origin_list(os.environ.get("MOVIEBOX_CORS_DEV_ORIGINS", "")):
        if dev not in origins:
            origins.append(dev)
    return origins


def reset_jwks_cache() -> None:
    global _jwks_cache, _jwks_fetched_at, _jwks_generation, _jwks_parsed_generation, _jwks_parsed_keys
    with _jwks_lock:
        _jwks_cache = None
        _jwks_fetched_at = 0.0
        _jwks_generation += 1
        _jwks_parsed_generation = -1
        _jwks_parsed_keys = {}
    with _APPCHECK_VERIFIED_LOCK:
        _APPCHECK_VERIFIED_CACHE.clear()


def _get_jwks_http_client():
    global _jwks_http_client
    client = _jwks_http_client
    if client is not None and not getattr(client, "is_closed", False):
        return client
    with _jwks_lock:
        client = _jwks_http_client
        if client is None or getattr(client, "is_closed", False):
            hx = _get_httpx()
            client = hx.Client(timeout=5.0)
            _jwks_http_client = client
        return client


class JwksUnavailableError(RuntimeError):
    """Raised when the upstream App Check JWKS endpoint returns an error or malformed payload."""


def _fetch_appcheck_jwks() -> Dict[str, Any]:
    client = _get_jwks_http_client()
    resp = client.get(APPCHECK_JWKS_URL)
    resp.raise_for_status()
    try:
        payload = resp.json()
    except Exception as exc:
        raise JwksUnavailableError("Invalid App Check JWKS JSON payload") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("keys"), list):
        raise JwksUnavailableError("Invalid App Check JWKS payload")
    return payload


def _get_jwks(force_refresh: bool = False) -> Dict[str, Any]:
    global _jwks_cache, _jwks_fetched_at, _jwks_generation, _jwks_parsed_generation, _jwks_parsed_keys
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

    # Single-flight JWKS refresh so concurrent cold requests don't stampede Google's JWKS endpoint.
    with _jwks_refresh_lock:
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
            _jwks_generation += 1
            _jwks_parsed_generation = -1
            _jwks_parsed_keys = {}
        return fresh


def _get_parsed_signing_keys(jwks_data: Dict[str, Any]) -> Dict[str, Any]:
    global _jwks_parsed_generation, _jwks_parsed_keys
    with _jwks_lock:
        gen = _jwks_generation
        if _jwks_parsed_generation == gen and _jwks_parsed_keys:
            return _jwks_parsed_keys

    jwt_mod = _get_jwt()
    try:
        jwk_set = jwt_mod.PyJWKSet.from_dict(jwks_data)
        parsed = {k.key_id: k for k in jwk_set.keys if getattr(k, "key_id", None)}
    except Exception as exc:
        raise JwksUnavailableError("Malformed App Check JWKS key set") from exc
    with _jwks_lock:
        if _jwks_generation == gen:
            _jwks_parsed_generation = gen
            _jwks_parsed_keys = parsed
    return parsed


def verify_app_check_token(
    token: str,
    project_number: str,
    allowed_app_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    if not token:
        raise ValueError("Missing App Check token")

    # Fast-path: check verified App Check LRU cache to skip RS256 crypto on repeated valid tokens.
    now_mono = time.monotonic()
    with _jwks_lock:
        gen = _jwks_generation
        jwks_warm = _jwks_cache is not None and (now_mono - _jwks_fetched_at) < _JWKS_TTL_SECONDS
    token_digest = hashlib.sha256(token.encode("utf-8")).digest()
    cache_key = (gen, project_number, token_digest)
    if jwks_warm:
        with _APPCHECK_VERIFIED_LOCK:
            cached_ac = _APPCHECK_VERIFIED_CACHE.get(cache_key)
            if cached_ac is not None:
                if cached_ac[0] > now_mono:
                    _APPCHECK_VERIFIED_CACHE.move_to_end(cache_key)
                    claims_hit = cached_ac[1]
                    sub_hit = str(claims_hit.get("sub") or claims_hit.get("app_id") or "").strip()
                    if allowed_app_ids and sub_hit not in allowed_app_ids:
                        raise ValueError("App Check token subject is not in allowed app IDs")
                    return dict(claims_hit)
                _APPCHECK_VERIFIED_CACHE.pop(cache_key, None)

    jwt_mod = _get_jwt()
    try:
        header = jwt_mod.get_unverified_header(token)
    except jwt_mod.PyJWTError as exc:
        raise ValueError(f"Malformed App Check header: {exc}") from exc

    alg = header.get("alg")
    if alg != "RS256":
        raise ValueError("Unsupported App Check signing algorithm")
    kid = header.get("kid")
    if not kid:
        raise ValueError("App Check token missing kid")

    jwks_data = _get_jwks(force_refresh=False)
    signing_key = _get_parsed_signing_keys(jwks_data).get(kid)
    if signing_key is None:
        jwks_data = _get_jwks(force_refresh=True)
        signing_key = _get_parsed_signing_keys(jwks_data).get(kid)
    if signing_key is None:
        raise ValueError("Unknown App Check signing key")

    try:
        claims = jwt_mod.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=f"projects/{project_number}",
            issuer=f"https://firebaseappcheck.googleapis.com/{project_number}",
            options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            leeway=30,
        )
    except jwt_mod.PyJWTError as exc:
        raise ValueError(f"App Check verification failed: {exc}") from exc

    iat = claims.get("iat")
    if not isinstance(iat, (int, float)) or iat > time.time() + 30:
        raise ValueError("App Check token issuance time is invalid")

    sub = str(claims.get("sub") or claims.get("app_id") or "").strip()
    if not sub:
        raise ValueError("App Check token missing subject")

    # Cache verified RS256 claims (before checking caller-specific allowed_app_ids, which is verified on hit).
    exp_val = claims.get("exp")
    if isinstance(exp_val, (int, float)):
        remaining_sec = float(exp_val) + 30.0 - time.time()
        ttl = min(_APPCHECK_VERIFIED_MAX_TTL_SEC, remaining_sec)
        if ttl >= 2.0:
            with _jwks_lock:
                store_gen = _jwks_generation
            store_key = (store_gen, project_number, token_digest)
            with _APPCHECK_VERIFIED_LOCK:
                while len(_APPCHECK_VERIFIED_CACHE) >= _APPCHECK_VERIFIED_MAX_ENTRIES:
                    _APPCHECK_VERIFIED_CACHE.popitem(last=False)
                _APPCHECK_VERIFIED_CACHE[store_key] = (time.monotonic() + ttl, dict(claims))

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


_VERSION_POLICY_EXEMPT_EXACT = {
    "/config/v1/published",
    "/config/v1/stream",
    "/config/v1/notices",
    "/notices",
    "/config/v1/capabilities",
    "/ai/v1/capabilities/manifest",
}
_VERSION_POLICY_EXEMPT_PREFIXES = (
    "/config/v1/assets/",
    "/config/v1/admin/",
    "/ei/v3/admin/",
    "/ei/v3/internal/",
    "/updates/",
    "/analytics/v1/",
    "/notifications/v1/",
)


def _is_version_policy_exempt_path(path: str) -> bool:
    if path in _VERSION_POLICY_EXEMPT_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in _VERSION_POLICY_EXEMPT_PREFIXES)


def _parse_client_version_code(request: Request) -> tuple[Optional[int], str]:
    raw_vcode = (request.headers.get("x-laterbox-version-code") or "").strip()
    if not raw_vcode:
        return None, "missing_version"
    if not (raw_vcode.isascii() and raw_vcode.isdigit()):
        return None, "malformed_version"
    try:
        parsed = int(raw_vcode)
    except ValueError:
        return None, "malformed_version"
    if parsed <= 0 or parsed > 1_000_000:
        return None, "malformed_version"
    return parsed, "present"


def enforce_minimum_app_version(request: Request) -> None:
    """
    Enforces or monitors the administrator-published minimum supported Android version
    across covered Android application endpoints, returning HTTP 426 Upgrade Required
    when active enforcement is enabled and the client is unsupported/missing/malformed.
    """
    if request.method == "OPTIONS":
        return
    path = request.url.path
    if _is_version_policy_exempt_path(path):
        return

    from config import service as config_service

    policy = config_service.get_enforcement_version_policy_if_configured()
    if policy is None or policy.minimumSupportedVersionCode <= 0:
        return

    mode = "enforce" if policy.enforcementEnabled else policy.enforcementMode
    if mode not in ("monitor", "enforce"):
        return

    parsed_vcode, parse_state = _parse_client_version_code(request)
    if parse_state != "present":
        outcome = parse_state
    elif parsed_vcode is not None and parsed_vcode < policy.minimumSupportedVersionCode:
        outcome = "below_minimum"
    else:
        outcome = "supported"

    try:
        analytics_enabled = bool(config_service.get_analytics_control_if_configured().collectionEnabled)
    except Exception:
        analytics_enabled = True

    if mode == "monitor":
        if analytics_enabled:
            try:
                from analytics.repository import get_analytics_repository

                get_analytics_repository().record_version_enforcement_check(
                    outcome, client_kind="android"
                )
            except Exception:
                pass
        return

    # mode == "enforce"
    if outcome == "supported":
        return

    if analytics_enabled:
        try:
            from analytics.repository import get_analytics_repository

            repo = get_analytics_repository()
            repo.record_version_enforcement_check(outcome, client_kind="android")
            repo.record_version_enforcement_check("blocked", client_kind="android")
        except Exception:
            pass

    try:
        import updates

        hint = updates.get_latest_release_hint_from_cache()
    except Exception:
        hint = {}

    min_tag = (policy.minimumSupportedTag or "").strip()
    min_version = min_tag.lstrip("vV") if min_tag else ""
    rec_tag = (policy.recommendedTag or "").strip()
    target_tag = str(rec_tag or hint.get("latestStableTag") or "").strip()
    latest_version = str(
        (rec_tag.lstrip("vV") if rec_tag else "") or hint.get("latestStableVersion") or (target_tag.lstrip("vV") if target_tag else "")
    ).strip()
    public_site_url = get_public_site_url()
    update_url = (
        f"{public_site_url}/releases/{rec_tag}"
        if rec_tag
        else (
            str(hint["updateUrl"])
            if hint.get("latestStableTag") and hint.get("updateUrl")
            else (f"{public_site_url}/releases/{target_tag}" if target_tag else public_site_url)
        )
    )
    custom_msg = (policy.updateMessage or "").strip()
    min_label = min_tag or f"build {policy.minimumSupportedVersionCode}"
    target_label = target_tag or min_label
    default_msg = (
        f"This version of Laterbox is no longer supported (minimum required: {min_label}). "
        f"Please update to {target_label} or newer to continue using online services."
    )

    raise HTTPException(
        status_code=426,
        detail={
            "code": "UNSUPPORTED_APP_VERSION",
            "error": "UNSUPPORTED_APP_VERSION",
            "message": custom_msg or default_msg,
            "reason": outcome,
            "minimumSupportedVersionCode": policy.minimumSupportedVersionCode,
            "minimumSupportedTag": min_tag,
            "minimumSupportedVersion": min_version,
            "recommendedVersionCode": policy.recommendedVersionCode,
            "recommendedTag": rec_tag,
            "latestStableTag": target_tag,
            "latestStableVersion": latest_version,
            "updateUrl": update_url,
            "enforcementMode": "enforce",
        },
        headers={"X-Laterbox-Min-Version-Code": str(policy.minimumSupportedVersionCode)},
    )


def is_guest_auth_enabled() -> bool:
    return is_truthy_env("MOVIEBOX_ALLOW_GUEST_AUTH", default=True)


def reset_guest_rate_limits() -> None:
    with _guest_rate_lock:
        _guest_rate_buckets.clear()
        _guest_failure_buckets.clear()


def _parse_canonical_ip(raw: str) -> Optional[str]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    try:
        ip = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip)


def _is_trusted_proxy_peer(host: str) -> bool:
    cleaned = (host or "").strip().lower()
    if not cleaned:
        return False
    if cleaned in ("127.0.0.1", "::1", "localhost", "testclient"):
        return True
    canonical = _parse_canonical_ip(cleaned)
    if not canonical:
        return False
    try:
        ip = ipaddress.ip_address(canonical)
        return ip.is_loopback or ip.is_private
    except ValueError:
        return False


def resolve_trusted_client_ip(request: Request) -> str:
    """Resolve client IP without blindly trusting spoofable leftmost proxy headers."""
    peer_host = request.client.host if request.client else ""
    canonical_peer = _parse_canonical_ip(peer_host) or (peer_host.strip() if peer_host else "")
    if is_truthy_env("VERCEL", default=False):
        vercel_fwd = request.headers.get("x-vercel-forwarded-for", "").split(",")[0].strip()
        parsed_vercel = _parse_canonical_ip(vercel_fwd)
        if parsed_vercel:
            return parsed_vercel

    raw_hops = os.environ.get("LATERBOX_TRUSTED_PROXY_HOPS", "").strip()
    if raw_hops:
        try:
            trusted_hops = int(raw_hops)
        except ValueError:
            trusted_hops = 0
        if trusted_hops <= 0:
            return canonical_peer or "unknown"
    else:
        trusted_hops = 1

    # Only trust forwarding headers when the immediate TCP peer is a trusted proxy
    # (loopback / RFC1918 private network / testclient). Setting LATERBOX_TRUSTED_PROXY_HOPS
    # must never cause forwarding headers from an untrusted public peer to be accepted.
    peer_trusted = _is_trusted_proxy_peer(peer_host)
    if peer_trusted:
        if hasattr(request.headers, "getlist"):
            xff_values = [v.strip() for v in request.headers.getlist("x-forwarded-for") if v and v.strip()]
            forwarded_raw = ",".join(xff_values)
        else:
            forwarded_raw = request.headers.get("x-forwarded-for", "").strip()
        if forwarded_raw:
            parts = [p.strip() for p in forwarded_raw.split(",") if p.strip()]
            if parts:
                idx = max(0, len(parts) - trusted_hops)
                candidate = parts[idx]
                parsed_xff = _parse_canonical_ip(candidate)
                if parsed_xff:
                    return parsed_xff
                # XFF was present but the selected hop entry is malformed: fail safe to peer_host
                # instead of falling through to x-real-ip.
                return canonical_peer or "unknown"
        real_ip = request.headers.get("x-real-ip", "").strip()
        if real_ip:
            parsed_real = _parse_canonical_ip(real_ip)
            if parsed_real:
                return parsed_real

    return canonical_peer or "unknown"


def _guest_client_ip(request: Request) -> str:
    return resolve_trusted_client_ip(request)


def _resolve_request_route_template(request: Request) -> str:
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str) and route_path.strip():
        return route_path.strip()
    raw_path = request.url.path or "/"
    if len(raw_path) > 1:
        raw_path = raw_path.rstrip("/")
    return raw_path


def _prune_bucket_map(buckets: "OrderedDict[str, deque]", now: float) -> None:
    global _last_rate_prune_mono
    if len(buckets) < _MAX_RATE_BUCKET_KEYS:
        return
    # Sweep stale entries across the maximum window (300s) at most once every 10s per bucket map,
    # avoiding per-request O(N) scans and preventing one bucket map from suppressing cleanup on another.
    map_id = id(buckets)
    last_prune = _last_rate_prune_by_map.get(map_id, 0.0)
    if (now - last_prune) >= 10.0:
        _last_rate_prune_by_map[map_id] = now
        _last_rate_prune_mono = now
        global_cutoff = now - _MAX_GUEST_RATE_WINDOW_SEC
        stale_keys = [k for k, vals in buckets.items() if not vals or vals[-1] <= global_cutoff]
        for k in stale_keys:
            buckets.pop(k, None)
    while len(buckets) >= _MAX_RATE_BUCKET_KEYS:
        buckets.popitem(last=False)


def _check_auth_failure_rate_limit(ip: str) -> None:
    now = time.monotonic()
    cutoff = now - _GUEST_FAILURE_WINDOW_SECONDS
    with _guest_rate_lock:
        entries = _guest_failure_buckets.get(ip)
        if entries is None:
            return
        while entries and entries[0] <= cutoff:
            entries.popleft()
        if not entries:
            _guest_failure_buckets.pop(ip, None)
            return
        _guest_failure_buckets.move_to_end(ip)
        if len(entries) >= _GUEST_FAILURE_MAX_ATTEMPTS:
            retry_after = max(1, int(round(_GUEST_FAILURE_WINDOW_SECONDS - (now - entries[0]))))
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "auth_rate_limited",
                    "message": "Too many failed authentication attempts. Please try again later.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )


def _record_auth_failure(ip: str) -> None:
    now = time.monotonic()
    cutoff = now - _GUEST_FAILURE_WINDOW_SECONDS
    with _guest_rate_lock:
        _prune_bucket_map(_guest_failure_buckets, now)
        entries = _guest_failure_buckets.get(ip)
        if entries is None:
            entries = deque()
            _guest_failure_buckets[ip] = entries
        else:
            while entries and entries[0] <= cutoff:
                entries.popleft()
            _guest_failure_buckets.move_to_end(ip)
        entries.append(now)


def _check_guest_rate_limits(uid: str, ip: str, category: str) -> None:
    max_uid, max_ip, window = _GUEST_CATEGORY_LIMITS.get(category, (60, 120, 60.0))
    now = time.monotonic()
    cutoff = now - window
    uid_key = f"uid:{category}:{uid}"
    ip_key = f"ip:{category}:{ip}"
    with _guest_rate_lock:
        _prune_bucket_map(_guest_rate_buckets, now)
        uid_entries = _guest_rate_buckets.get(uid_key)
        if uid_entries is None:
            uid_entries = deque()
            _guest_rate_buckets[uid_key] = uid_entries
        else:
            while uid_entries and uid_entries[0] <= cutoff:
                uid_entries.popleft()
            _guest_rate_buckets.move_to_end(uid_key)
        ip_entries = _guest_rate_buckets.get(ip_key)
        if ip_entries is None:
            ip_entries = deque()
            _guest_rate_buckets[ip_key] = ip_entries
        else:
            while ip_entries and ip_entries[0] <= cutoff:
                ip_entries.popleft()
            _guest_rate_buckets.move_to_end(ip_key)
        if len(uid_entries) >= max_uid:
            retry_after = max(1, int(round(window - (now - uid_entries[0]))))
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "guest_rate_limited",
                    "message": "Session rate limit reached. Please wait a moment and try again.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        if len(ip_entries) >= max_ip:
            retry_after = max(1, int(round(window - (now - ip_entries[0]))))
            raise HTTPException(
                status_code=429,
                detail={
                    "code": "guest_rate_limited",
                    "message": "Network rate limit reached. Please wait a moment and try again.",
                    "retry_after_seconds": retry_after,
                },
                headers={"Retry-After": str(retry_after)},
            )
        uid_entries.append(now)
        ip_entries.append(now)


_INSTALL_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{6,128}$")
_EI_SCOPE_SAFE_RE = re.compile(r"^[A-Za-z0-9._:-]{3,160}$")


class EiCallerIdentity:
    """Verified per-user or per-install identity scope for Experience Intelligence 2.0."""

    def __init__(
        self,
        *,
        scope_key: str,
        auth_kind: str,
        uid: Optional[str] = None,
        install_id: Optional[str] = None,
        email: Optional[str] = None,
        sign_in_provider: Optional[str] = None,
        is_account: bool = False,
        is_anonymous: bool = True,
    ) -> None:
        self.scope_key = scope_key
        self.auth_kind = auth_kind
        self.uid = uid
        self.install_id = install_id
        self.email = email
        self.sign_in_provider = sign_in_provider
        self.is_account = is_account
        self.is_anonymous = is_anonymous


def _parse_install_id_header(request: Request) -> Optional[str]:
    raw = (request.headers.get("x-laterbox-install-id") or "").strip()
    if raw and _INSTALL_ID_RE.match(raw):
        return raw
    return None


class _IdTokenFlight:
    __slots__ = ("event", "claims", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.claims: Optional[Dict[str, Any]] = None
        self.error: Optional[BaseException] = None


_VERIFIED_ID_TOKEN_CACHE_LOCK = threading.Lock()
_VERIFIED_ID_TOKEN_CACHE: "OrderedDict[Tuple[int, int, bytes], Tuple[float, Dict[str, Any]]]" = OrderedDict()
_VERIFIED_ID_TOKEN_INFLIGHT: Dict[Tuple[int, int, bytes], _IdTokenFlight] = {}
_VERIFIED_ID_TOKEN_CACHE_MAX_ENTRIES = 4096
_VERIFIED_ID_TOKEN_CACHE_MAX_TTL_SEC = 120.0
_VERIFIED_GUEST_TOKEN_CACHE_MAX_TTL_SEC = 300.0


def _clear_verified_id_token_cache_for_tests() -> None:
    with _VERIFIED_ID_TOKEN_CACHE_LOCK:
        _VERIFIED_ID_TOKEN_CACHE.clear()
        _VERIFIED_ID_TOKEN_INFLIGHT.clear()


def _verify_firebase_id_token_common(token: str, *, require_anonymous: Optional[bool]) -> Dict[str, Any]:
    from config import auth as config_auth

    if config_auth.firebase_admin is None or config_auth.fb_auth is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "auth_service_unavailable",
                "message": "Authentication verifier is temporarily unavailable.",
            },
        )
    try:
        app = config_auth.get_firebase_app()
    except HTTPException as exc:
        if exc.status_code == 503:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "auth_service_unavailable",
                    "message": "Authentication service is temporarily unavailable.",
                },
            ) from exc
        raise

    cache_key = (id(app), id(config_auth.fb_auth), hashlib.sha256(token.encode("utf-8")).digest())
    now_mono = time.monotonic()
    is_owner = False
    flight: Optional[_IdTokenFlight] = None
    with _VERIFIED_ID_TOKEN_CACHE_LOCK:
        cached_entry = _VERIFIED_ID_TOKEN_CACHE.get(cache_key)
        if cached_entry is not None and cached_entry[0] > now_mono:
            _VERIFIED_ID_TOKEN_CACHE.move_to_end(cache_key)
            claims = dict(cached_entry[1])
            cached_hit = True
        else:
            if cached_entry is not None:
                _VERIFIED_ID_TOKEN_CACHE.pop(cache_key, None)
            claims = None
            cached_hit = False
            flight = _VERIFIED_ID_TOKEN_INFLIGHT.get(cache_key)
            if flight is None:
                flight = _IdTokenFlight()
                _VERIFIED_ID_TOKEN_INFLIGHT[cache_key] = flight
                is_owner = True

    if not cached_hit and not is_owner and flight is not None:
        flight.event.wait(timeout=5.0)
        if flight.error is not None:
            raise flight.error
        if flight.claims is not None:
            claims = dict(flight.claims)
            cached_hit = True
        else:
            now_after = time.monotonic()
            with _VERIFIED_ID_TOKEN_CACHE_LOCK:
                cached_entry = _VERIFIED_ID_TOKEN_CACHE.get(cache_key)
                if cached_entry is not None and cached_entry[0] > now_after:
                    _VERIFIED_ID_TOKEN_CACHE.move_to_end(cache_key)
                    claims = dict(cached_entry[1])
                    cached_hit = True

    if not cached_hit:
        raised_exc: Optional[BaseException] = None
        try:
            claims = config_auth.fb_auth.verify_id_token(token, app=app, check_revoked=True)
        except HTTPException as exc:
            if exc.status_code == 503:
                raised_exc = HTTPException(
                    status_code=503,
                    detail={
                        "code": "auth_service_unavailable",
                        "message": "Authentication service is temporarily unavailable.",
                    },
                )
                raise raised_exc from exc
            raised_exc = exc
            raise
        except Exception as exc:
            fb_auth = config_auth.fb_auth
            if hasattr(fb_auth, "ExpiredIdTokenError") and isinstance(exc, fb_auth.ExpiredIdTokenError):
                code = "guest_token_expired" if require_anonymous is True else "user_token_expired"
                raised_exc = HTTPException(
                    status_code=401,
                    detail={"code": code, "message": "Authentication token expired."},
                )
                raise raised_exc from exc
            if (
                (hasattr(fb_auth, "RevokedIdTokenError") and isinstance(exc, fb_auth.RevokedIdTokenError))
                or (hasattr(fb_auth, "UserDisabledError") and isinstance(exc, fb_auth.UserDisabledError))
            ):
                code = "guest_session_revoked" if require_anonymous is True else "user_session_revoked"
                raised_exc = HTTPException(
                    status_code=401,
                    detail={"code": code, "message": "Session has been revoked or disabled."},
                )
                raise raised_exc from exc
            if hasattr(fb_auth, "CertificateFetchError") and isinstance(exc, fb_auth.CertificateFetchError):
                raised_exc = HTTPException(
                    status_code=503,
                    detail={
                        "code": "auth_service_unavailable",
                        "message": "Authentication certificates temporarily unavailable.",
                    },
                )
                raise raised_exc from exc
            code = "guest_token_invalid" if require_anonymous is True else "user_token_invalid"
            raised_exc = HTTPException(
                status_code=401,
                detail={"code": code, "message": "Invalid authentication token."},
            )
            raise raised_exc from exc
        finally:
            if is_owner and flight is not None:
                flight.error = raised_exc
                if raised_exc is None and isinstance(claims, dict):
                    flight.claims = dict(claims)
                with _VERIFIED_ID_TOKEN_CACHE_LOCK:
                    _VERIFIED_ID_TOKEN_INFLIGHT.pop(cache_key, None)
                flight.event.set()

        if isinstance(claims, dict):
            now_wall = time.time()
            max_ttl = _VERIFIED_GUEST_TOKEN_CACHE_MAX_TTL_SEC if require_anonymous is True else _VERIFIED_ID_TOKEN_CACHE_MAX_TTL_SEC
            exp_val = claims.get("exp")
            remaining_sec = (
                max(0.0, float(exp_val) - now_wall)
                if isinstance(exp_val, (int, float))
                else max_ttl
            )
            ttl = min(max_ttl, remaining_sec)
            if ttl >= 2.0:
                with _VERIFIED_ID_TOKEN_CACHE_LOCK:
                    while len(_VERIFIED_ID_TOKEN_CACHE) >= _VERIFIED_ID_TOKEN_CACHE_MAX_ENTRIES:
                        _VERIFIED_ID_TOKEN_CACHE.popitem(last=False)
                    _VERIFIED_ID_TOKEN_CACHE[cache_key] = (time.monotonic() + ttl, dict(claims))

    if not isinstance(claims, dict):
        code = "guest_token_invalid" if require_anonymous is True else "user_token_invalid"
        raise HTTPException(
            status_code=401,
            detail={"code": code, "message": "Malformed authentication token claims."},
        )
    uid = str(claims.get("uid") or claims.get("sub") or "").strip()
    if not uid:
        code = "guest_token_invalid" if require_anonymous is True else "user_token_invalid"
        raise HTTPException(
            status_code=401,
            detail={"code": code, "message": "Authentication token missing subject."},
        )
    fb_meta = claims.get("firebase")
    sign_in_provider = str(fb_meta.get("sign_in_provider") or "").strip().lower() if isinstance(fb_meta, dict) else ""
    if require_anonymous is True and sign_in_provider != "anonymous":
        raise HTTPException(
            status_code=401,
            detail={
                "code": "guest_provider_invalid",
                "message": "Alternative authentication requires an anonymous session.",
            },
        )
    if require_anonymous is False and (not sign_in_provider or sign_in_provider == "anonymous"):
        raise HTTPException(
            status_code=401,
            detail={
                "code": "user_account_required",
                "message": "Signed-in Laterbox account token is required.",
            },
        )
    return claims


def _verify_firebase_guest_id_token_with_admin(token: str) -> Dict[str, Any]:
    return _verify_firebase_id_token_common(token, require_anonymous=True)


def verify_firebase_guest_id_token(token: str) -> Dict[str, Any]:
    clean = (token or "").strip()
    if not clean:
        raise HTTPException(
            status_code=401,
            detail={"code": "guest_token_invalid", "message": "Missing guest authentication token."},
        )
    return _verify_firebase_guest_id_token_with_admin(clean)


def verify_firebase_user_id_token(token: str) -> Dict[str, Any]:
    clean = (token or "").strip()
    if not clean:
        raise HTTPException(
            status_code=401,
            detail={"code": "user_token_invalid", "message": "Missing user authentication token."},
        )
    return _verify_firebase_id_token_common(clean, require_anonymous=False)


def _attach_verified_user_claims(request: Request, response: Response, claims: Dict[str, Any]) -> str:
    uid = str(claims.get("uid") or claims.get("sub") or "").strip()
    fb_meta = claims.get("firebase")
    sign_in_provider = str(fb_meta.get("sign_in_provider") or "").strip().lower() if isinstance(fb_meta, dict) else "account"
    request.state.account_uid = uid
    request.state.auth_uid = uid
    request.state.is_anonymous = False
    request.state.sign_in_provider = sign_in_provider
    request.state.auth_email = str(claims.get("email") or "").strip()
    response.headers["X-Laterbox-User-Kind"] = "account"
    return uid


def resolve_ei_identity(request: Request, *, require_account: bool = False) -> EiCallerIdentity:
    account_uid = getattr(request.state, "account_uid", None)
    if isinstance(account_uid, str) and account_uid.strip():
        clean_uid = account_uid.strip()
        return EiCallerIdentity(
            scope_key=f"account:{clean_uid}",
            auth_kind="account",
            uid=clean_uid,
            install_id=_parse_install_id_header(request),
            email=getattr(request.state, "auth_email", None) or None,
            sign_in_provider=getattr(request.state, "sign_in_provider", None) or None,
            is_account=True,
            is_anonymous=False,
        )

    if require_account:
        raise HTTPException(
            status_code=401,
            detail={
                "code": "user_account_required",
                "message": "Sign in to a Laterbox account to perform this action.",
            },
        )

    guest_uid = getattr(request.state, "guest_uid", None)
    install_id = _parse_install_id_header(request)
    if isinstance(guest_uid, str) and guest_uid.strip():
        clean_guest = guest_uid.strip()
        return EiCallerIdentity(
            scope_key=f"guest:{clean_guest}",
            auth_kind="guest",
            uid=clean_guest,
            install_id=install_id,
            sign_in_provider="anonymous",
            is_account=False,
            is_anonymous=True,
        )

    if install_id:
        return EiCallerIdentity(
            scope_key=f"install:{install_id}",
            auth_kind=str(getattr(request.state, "auth_method", None) or "install"),
            install_id=install_id,
            is_account=False,
            is_anonymous=True,
        )

    auth_method = getattr(request.state, "auth_method", None)
    if auth_method == "appcheck":
        raise HTTPException(
            status_code=401,
            detail={
                "code": "user_identity_required",
                "message": "A verified user or installation identity is required.",
            },
        )

    return EiCallerIdentity(
        scope_key="dev:local",
        auth_kind=str(auth_method or "dev"),
        is_account=False,
        is_anonymous=True,
    )


def _enforce_or_exempt_website(
    request: Request, website_service_key: Optional[str]
) -> None:
    """Enforces version policy unless this is a verified website request
    on an allowlisted route, in which case version enforcement is exempted.

    Firebase authentication must have already succeeded before this is called.
    The HMAC signature only controls the version-enforcement exemption; it
    does not create a user identity or bypass any auth check.
    """
    route_path = _resolve_request_route_template(request)
    method = request.method.upper()

    if _verify_web_service_request(request, website_service_key):
        if (method, route_path) in WEBSITE_ROUTE_ALLOWLIST:
            request.state.web_service_verified = True
            request.state.client_platform = "web"
            # Record website exemption in analytics ONLY when version enforcement is active
            # (matches Android enforce_minimum_app_version, which skips writes when mode == "off").
            try:
                from config import service as config_service

                policy = config_service.get_enforcement_version_policy_if_configured()
                raw_mode = (getattr(policy, "enforcementMode", "") or "").strip().lower()
                enabled = bool(getattr(policy, "enforcementEnabled", False))
                effective_mode = "enforce" if enabled else raw_mode
                if effective_mode in ("monitor", "enforce"):
                    analytics_enabled = bool(
                        config_service.get_analytics_control_if_configured().collectionEnabled
                    )
                    if analytics_enabled:
                        from analytics.repository import get_analytics_repository

                        get_analytics_repository().record_version_enforcement_check(
                            "web_exempt", client_kind="web"
                        )
            except Exception:
                pass
            return

    request.state.web_service_verified = False
    request.state.client_platform = "android"
    enforce_minimum_app_version(request)


def require_api_auth(request: Request, response: Response) -> None:
    """
    Enforces Firebase App Check (primary verified Android path), optional signed-in Laterbox
    Firebase account token (`X-Laterbox-User-Token`), alternative Firebase anonymous guest
    authentication (`X-Firebase-Auth`), and optional legacy API key, then checks version policy (HTTP 426).
    """
    configured_key = get_api_key()
    project_number = get_firebase_project_number()
    require_auth = is_truthy_env("MOVIEBOX_REQUIRE_AUTH", default=False)
    require_appcheck = is_truthy_env("MOVIEBOX_REQUIRE_APPCHECK", default=False)
    allow_legacy = is_truthy_env("MOVIEBOX_ALLOW_LEGACY_API_KEY", default=True)
    allow_guest = is_guest_auth_enabled()
    allowed_app_ids = get_allowed_appcheck_app_ids()

    if require_appcheck and not project_number:
        raise HTTPException(
            status_code=503,
            detail="Firebase App Check is required but FIREBASE_PROJECT_NUMBER is not configured.",
        )

    if require_auth and not configured_key and not project_number:
        raise HTTPException(
            status_code=503,
            detail="API authentication is required but no verifier or MOVIEBOX_API_KEY is configured.",
        )

    app_check_token = request.headers.get("x-firebase-appcheck", "").strip()
    user_auth_token = request.headers.get("x-laterbox-user-token", "").strip()
    guest_auth_token = request.headers.get("x-firebase-auth", "").strip()
    legacy_token = _extract_presented_token(request)
    website_service_key = get_website_service_key()

    # Open dev mode only when neither auth nor key/project verifier is configured/required
    if (
        not require_auth
        and not require_appcheck
        and not configured_key
        and not project_number
        and not app_check_token
        and not user_auth_token
        and not guest_auth_token
    ):
        _enforce_or_exempt_website(request, website_service_key)
        return

    # 1. Primary Play Integrity / App Check path (strict: never silently downgrade on failure)
    if app_check_token:
        if not project_number:
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: Firebase App Check verifier is not configured on the server",
            )
        client_ip = _guest_client_ip(request)
        _check_auth_failure_rate_limit(client_ip)
        try:
            verify_app_check_token(
                app_check_token,
                project_number=project_number,
                allowed_app_ids=allowed_app_ids or None,
            )
        except JwksUnavailableError as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "auth_service_unavailable",
                    "message": "App Check verifier is temporarily unavailable.",
                },
            ) from exc
        except ValueError as exc:
            _record_auth_failure(client_ip)
            raise HTTPException(status_code=401, detail=f"Unauthorized: {exc}") from exc
        except HTTPException as exc:
            if exc.status_code == 401:
                _record_auth_failure(client_ip)
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "auth_service_unavailable",
                    "message": "App Check verifier is temporarily unavailable.",
                },
            ) from exc

        if user_auth_token:
            try:
                claims = verify_firebase_user_id_token(user_auth_token)
            except HTTPException as exc:
                if exc.status_code == 401:
                    _record_auth_failure(client_ip)
                raise
            _attach_verified_user_claims(request, response, claims)
        elif guest_auth_token:
            try:
                gclaims = verify_firebase_guest_id_token(guest_auth_token)
            except HTTPException as exc:
                if exc.status_code == 401:
                    _record_auth_failure(client_ip)
                raise
            guid = str(gclaims.get("uid") or gclaims.get("sub") or "").strip()
            request.state.guest_uid = guid
            request.state.auth_uid = guid
            request.state.is_anonymous = True
            request.state.sign_in_provider = "anonymous"
            response.headers["X-Laterbox-User-Kind"] = "guest"

        request.state.auth_method = "appcheck"
        request.state.legacy_auth_deprecated = False
        response.headers["X-Laterbox-Auth-Path"] = "appcheck"
        _enforce_or_exempt_website(request, website_service_key)
        return

    # 2. Signed-in Laterbox User Account path (non-anonymous Firebase ID token)
    if user_auth_token:
        if not allow_guest and require_appcheck:
            raise HTTPException(
                status_code=401,
                detail={"code": "appcheck_required", "message": "App verification is required."},
            )
        client_ip = _guest_client_ip(request)
        _check_auth_failure_rate_limit(client_ip)
        try:
            claims = verify_firebase_user_id_token(user_auth_token)
        except HTTPException as exc:
            if exc.status_code == 401:
                _record_auth_failure(client_ip)
            raise
        uid = _attach_verified_user_claims(request, response, claims)
        route_path = _resolve_request_route_template(request)
        category = ACCOUNT_ALLOWED_ROUTES.get((request.method.upper(), route_path))
        if category is None:
            if require_appcheck:
                raise HTTPException(
                    status_code=403,
                    detail={
                        "code": "appcheck_required",
                        "message": "This endpoint requires a verified Android device.",
                    },
                )
            category = "account"
        _check_guest_rate_limits(uid, client_ip, category)
        request.state.auth_method = "firebase_account"
        request.state.legacy_auth_deprecated = False
        response.headers["X-Laterbox-Auth-Path"] = "firebase_account"
        _enforce_or_exempt_website(request, website_service_key)
        return

    # 3. Alternative Firebase Anonymous Guest Auth path (explicit endpoint allowlist + quotas)
    if guest_auth_token:
        if not allow_guest:
            raise HTTPException(
                status_code=401,
                detail={"code": "guest_auth_disabled", "message": "Alternative guest authentication is disabled."},
            )
        client_ip = _guest_client_ip(request)
        _check_auth_failure_rate_limit(client_ip)
        try:
            claims = verify_firebase_guest_id_token(guest_auth_token)
        except HTTPException as exc:
            if exc.status_code == 401:
                _record_auth_failure(client_ip)
            raise

        uid = str(claims.get("uid") or claims.get("sub") or "").strip()
        method = request.method.upper()
        route_path = _resolve_request_route_template(request)
        category = GUEST_ALLOWED_ROUTES.get((method, route_path))
        if category is None:
            raise HTTPException(
                status_code=403,
                detail={
                    "code": "guest_endpoint_restricted",
                    "message": "This feature requires a verified Android device.",
                },
            )

        _check_guest_rate_limits(uid, client_ip, category)
        request.state.auth_method = "firebase_guest"
        request.state.guest_uid = uid
        request.state.auth_uid = uid
        request.state.is_anonymous = True
        request.state.sign_in_provider = "anonymous"
        request.state.legacy_auth_deprecated = False
        response.headers["X-Laterbox-Auth-Path"] = "firebase_guest"
        response.headers["X-Laterbox-User-Kind"] = "guest"
        _enforce_or_exempt_website(request, website_service_key)
        return

    # 4. Legacy static API key fallback (only when permitted)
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
        response.headers["X-Laterbox-Auth-Path"] = "legacy_api_key"
        _enforce_or_exempt_website(request, website_service_key)
        return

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


def validate_share_subject_id(subject_id: str) -> str:
    clean = (subject_id or "").strip()
    if not _SHARE_SUBJECT_ID_RE.match(clean) or ".." in clean:
        raise HTTPException(status_code=400, detail="Invalid subject_id")
    return clean


def validate_staff_id(staff_id: str) -> str:
    clean = (staff_id or "").strip()
    if not _STAFF_ID_RE.match(clean):
        raise HTTPException(status_code=400, detail="Invalid staff_id")
    return clean

