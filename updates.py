"""Authenticated, rate-limit-resilient GitHub Releases update service for Laterbox."""

from __future__ import annotations

import base64
from datetime import datetime
import hashlib
import hmac
import json
import logging
import os
import random
import re
import secrets
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

import security

logger = logging.getLogger("laterbox_updates")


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

router = APIRouter(prefix="/updates/laterbox", tags=["updates"])

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_GITHUB_API_BASE = "https://api.github.com"
_GITHUB_API_VERSION = "2022-11-28"
_DEFAULT_REPO = "Adetisola/Laterbox"
_DEFAULT_CACHE_TTL_SEC = 300.0
_DEFAULT_MANUAL_REFRESH_COOLDOWN_SEC = 15.0
_DEFAULT_STALE_MAX_AGE_SEC = 86400.0
_DEFAULT_MANIFEST_CACHE_TTL_SEC = 86400.0
_DEFAULT_DOWNLOAD_URL_TTL_SEC = 60

_ALLOWED_ASSET_HOST_SUFFIXES = (
    "objects.githubusercontent.com",
    "release-assets.githubusercontent.com",
    "github-releases.githubusercontent.com",
    ".githubusercontent.com",
    ".blob.core.windows.net",
    ".amazonaws.com",
)


class _UpdateUpstreamError(Exception):
    """Structured upstream error converted cleanly to HTTPException."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        retry_after_seconds: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retry_after_seconds = retry_after_seconds

    def to_http_exception(self) -> HTTPException:
        detail: Dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        headers: Dict[str, str] = {}
        if self.retry_after_seconds is not None and self.retry_after_seconds > 0:
            detail["retry_after_seconds"] = self.retry_after_seconds
            headers["Retry-After"] = str(self.retry_after_seconds)
        return HTTPException(
            status_code=self.status_code,
            detail=detail,
            headers=headers or None,
        )


class _FlightEntry:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class _SingleFlight:
    """Deduplicates concurrent upstream requests on the same key."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flights: Dict[str, _FlightEntry] = {}

    def do(self, key: str, fn: Callable[[], Any]) -> Any:
        with self._lock:
            existing = self._flights.get(key)
            if existing is None:
                entry = _FlightEntry()
                self._flights[key] = entry
                is_leader = True
            else:
                entry = existing
                is_leader = False

        if not is_leader:
            entry.event.wait()
            if entry.error is not None:
                raise entry.error
            return entry.result

        try:
            entry.result = fn()
            return entry.result
        except BaseException as exc:
            entry.error = exc
            raise
        finally:
            with self._lock:
                if self._flights.get(key) is entry:
                    del self._flights[key]
            entry.event.set()


_single_flight = _SingleFlight()
_state_lock = threading.Lock()

_installation_token_cache: Dict[str, Any] = {}  # {token, expires_at_epoch, cache_key}
_release_cache: Dict[str, Any] = {}  # {repo: {etag, payload, fetched_at, last_upstream_check_at}}
_recommendation_cache: Dict[str, Tuple[float, Optional[Tuple[int, str]], float, Optional[Tuple[int, str]]]] = {}
_catalogue_cache: Dict[str, Any] = {}  # {repo: {etag, payload, fetched_at, last_upstream_check_at}}
_manifest_cache: Dict[int, Dict[str, Any]] = {}  # {asset_id: {manifest, fetched_at}}
_apk_version_cache: Dict[int, Optional[int]] = {}  # {asset_id: versionCode}
_rate_limit_until_by_repo: Dict[str, Tuple[float, int]] = {}  # {repo: (monotonic_until, retry_after_sec)}


def reset_update_caches() -> None:
    """Clears all cached GitHub auth tokens, release metadata, manifests, and cooldowns."""
    with _state_lock:
        _installation_token_cache.clear()
        _release_cache.clear()
        _catalogue_cache.clear()
        _recommendation_cache.clear()
        _manifest_cache.clear()
        _apk_version_cache.clear()
        _rate_limit_until_by_repo.clear()


_DEFAULT_DEBUG_REPO = "Adetisola/Laterbox-Dist-Staging"
_ALLOWED_CHANNELS = {"public", "internal"}


def _normalize_channel(channel: Optional[str]) -> str:
    clean = (channel or "public").strip().lower() or "public"
    if clean not in _ALLOWED_CHANNELS:
        raise _UpdateUpstreamError(
            400,
            "invalid_channel",
            "Invalid channel parameter. Expected 'public' or 'internal'.",
        )
    return clean


def _get_repo_slug(channel: str = "public") -> str:
    clean_channel = _normalize_channel(channel)
    if clean_channel == "internal":
        raw = os.environ.get("LATERBOX_DEBUG_GITHUB_REPO", _DEFAULT_DEBUG_REPO).strip() or _DEFAULT_DEBUG_REPO
    else:
        raw = os.environ.get("LATERBOX_GITHUB_REPO", _DEFAULT_REPO).strip() or _DEFAULT_REPO
    if not _REPO_RE.match(raw):
        raise _UpdateUpstreamError(
            500,
            "invalid_server_config",
            "Server repository configuration is invalid.",
        )
    return raw


def _float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        parsed = float(raw)
        return max(min_val, min(max_val, parsed))
    except ValueError:
        return default


def _create_github_http_client(follow_redirects: bool = False) -> "httpx.Client":
    hx = _get_httpx()
    timeout_sec = _float_env("LATERBOX_GITHUB_TIMEOUT_SEC", 12.0, 2.0, 30.0)
    return hx.Client(
        timeout=hx.Timeout(timeout_sec, connect=5.0),
        follow_redirects=follow_redirects,
    )


def _decode_private_key_pem(raw_key: str) -> str:
    cleaned = (raw_key or "").strip()
    if not cleaned:
        raise _UpdateUpstreamError(
            503,
            "github_auth_failed",
            "GitHub App private key is not configured.",
        )
    # Strip surrounding quotes if pasted with quotes
    if (cleaned.startswith('"') and cleaned.endswith('"')) or (
        cleaned.startswith("'") and cleaned.endswith("'")
    ):
        cleaned = cleaned[1:-1].strip()
    if "\\n" in cleaned and "\n" not in cleaned:
        cleaned = cleaned.replace("\\n", "\n")
    if "-----BEGIN" not in cleaned:
        try:
            decoded = base64.b64decode(cleaned).decode("utf-8").strip()
            if "-----BEGIN" in decoded:
                cleaned = decoded
        except Exception as exc:
            raise _UpdateUpstreamError(
                503,
                "github_auth_failed",
                "GitHub App private key format is invalid.",
            ) from exc
    return cleaned


def _mint_github_app_jwt(app_id: str, private_key_pem: str) -> str:
    now = int(time.time())
    payload = {
        "iat": now - 60,
        "exp": now + 540,  # 9 minutes (GitHub maximum is 10 minutes)
        "iss": app_id,
    }
    try:
        return _get_jwt().encode(payload, private_key_pem, algorithm="RS256")
    except Exception as exc:
        logger.warning("Failed to sign GitHub App JWT: %s", type(exc).__name__)
        raise _UpdateUpstreamError(
            503,
            "github_auth_failed",
            "GitHub App signing key could not be loaded.",
        ) from exc


def _parse_iso_epoch(raw_ts: Optional[str]) -> Optional[float]:
    if not raw_ts or not isinstance(raw_ts, str):
        return None
    normalized = raw_ts.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return None


def _get_installation_access_token(
    app_id: str,
    installation_id: str,
    private_key_raw: str,
    force_refresh: bool = False,
) -> str:
    cache_key = f"{app_id}:{installation_id}"
    now_epoch = time.time()

    with _state_lock:
        if (
            not force_refresh
            and _installation_token_cache.get("cache_key") == cache_key
            and _installation_token_cache.get("token")
            and float(_installation_token_cache.get("expires_at_epoch", 0.0)) - 300.0 > now_epoch
        ):
            return str(_installation_token_cache["token"])

    def _exchange() -> str:
        inner_now = time.time()
        with _state_lock:
            if (
                not force_refresh
                and _installation_token_cache.get("cache_key") == cache_key
                and _installation_token_cache.get("token")
                and float(_installation_token_cache.get("expires_at_epoch", 0.0)) - 300.0 > inner_now
            ):
                return str(_installation_token_cache["token"])

        pem = _decode_private_key_pem(private_key_raw)
        app_jwt = _mint_github_app_jwt(app_id, pem)
        url = f"{_GITHUB_API_BASE}/app/installations/{installation_id}/access_tokens"
        headers = {
            "Authorization": f"Bearer {app_jwt}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
            "User-Agent": "Laterbox-Update-Service",
        }
        try:
            with _create_github_http_client(follow_redirects=False) as client:
                resp = client.post(url, headers=headers)
        except _get_httpx().TimeoutException as exc:
            raise _UpdateUpstreamError(
                504,
                "github_upstream_error",
                "Timed out authenticating with GitHub.",
            ) from exc
        except _get_httpx().HTTPError as exc:
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                f"Failed to connect to GitHub authentication endpoint ({type(exc).__name__}).",
            ) from exc

        if resp.status_code in (401, 403, 404, 422):
            logger.warning("GitHub App token exchange rejected with HTTP %s", resp.status_code)
            raise _UpdateUpstreamError(
                502,
                "github_auth_failed",
                "GitHub App authentication failed. Verify App ID, installation ID, and permissions.",
            )
        if resp.status_code == 429:
            retry_after = _parse_retry_after_seconds(resp) or 60
            raise _UpdateUpstreamError(
                429,
                "github_rate_limited",
                "GitHub authentication rate limit reached. Please try again shortly.",
                retry_after_seconds=retry_after,
            )
        if resp.status_code not in (200, 201):
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                f"GitHub App token endpoint returned HTTP {resp.status_code}.",
            )

        try:
            data = resp.json()
        except Exception as exc:
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                "GitHub App token response was malformed.",
            ) from exc

        token = str(data.get("token") or "").strip()
        if not token:
            raise _UpdateUpstreamError(
                502,
                "github_auth_failed",
                "GitHub App token response did not contain an access token.",
            )

        expires_at_epoch = _parse_iso_epoch(data.get("expires_at")) or (time.time() + 3600.0)
        with _state_lock:
            _installation_token_cache["cache_key"] = cache_key
            _installation_token_cache["token"] = token
            _installation_token_cache["expires_at_epoch"] = expires_at_epoch
        return token

    flight_key = f"gh_app_token:{cache_key}:{'force' if force_refresh else 'cached'}"
    return _single_flight.do(flight_key, _exchange)


def _resolve_github_auth(force_refresh_app_token: bool = False) -> Tuple[Optional[str], str]:
    """
    Resolves GitHub authentication strategy.
    Returns (bearer_token_or_none, auth_mode).
    """
    app_id = os.environ.get("GITHUB_APP_ID", "").strip()
    install_id = os.environ.get("GITHUB_APP_INSTALLATION_ID", "").strip()
    private_key = os.environ.get("GITHUB_APP_PRIVATE_KEY", "").strip()

    has_any_app_var = bool(app_id or install_id or private_key)
    has_all_app_vars = bool(app_id and install_id and private_key)

    pat = (
        os.environ.get("GITHUB_RELEASE_TOKEN", "").strip()
        or os.environ.get("LATERBOX_GITHUB_TOKEN", "").strip()
    )

    if has_all_app_vars:
        if not install_id.isdigit() or not app_id.isdigit():
            raise _UpdateUpstreamError(
                503,
                "github_auth_failed",
                "GitHub App ID or installation ID format is invalid.",
            )
        token = _get_installation_access_token(
            app_id=app_id,
            installation_id=install_id,
            private_key_raw=private_key,
            force_refresh=force_refresh_app_token,
        )
        return token, "github_app"

    if has_any_app_var and not pat:
        raise _UpdateUpstreamError(
            503,
            "github_auth_failed",
            "Incomplete GitHub App configuration on update server.",
        )

    if pat:
        return pat, "pat"

    if security.is_truthy_env("LATERBOX_ALLOW_UNAUTHENTICATED_GITHUB", default=False):
        return None, "unauthenticated"

    raise _UpdateUpstreamError(
        503,
        "github_auth_failed",
        "GitHub release authentication is not configured on the server.",
    )


def _invalidate_cached_app_token() -> None:
    with _state_lock:
        _installation_token_cache.clear()


def _parse_int_header(resp: httpx.Response, name: str) -> Optional[int]:
    raw = resp.headers.get(name, "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _parse_retry_after_seconds(resp: httpx.Response) -> Optional[int]:
    retry_after = _parse_int_header(resp, "Retry-After")
    if retry_after is not None and retry_after > 0:
        return min(retry_after, 3600)
    reset_epoch = _parse_int_header(resp, "X-RateLimit-Reset")
    if reset_epoch is not None:
        delta = reset_epoch - int(time.time())
        if delta > 0:
            return min(delta, 3600)
    return None


def _is_rate_limit_response(resp: httpx.Response) -> bool:
    if resp.status_code == 429:
        return True
    if resp.status_code != 403:
        return False
    remaining = _parse_int_header(resp, "X-RateLimit-Remaining")
    if remaining == 0:
        return True
    if resp.headers.get("Retry-After"):
        return True
    try:
        body_msg = str((resp.json() or {}).get("message") or "").lower()
    except Exception:
        body_msg = (resp.text or "").lower()
    return any(
        marker in body_msg
        for marker in ("rate limit", "secondary rate", "abuse detection", "too many requests")
    )


def _github_request(
    method: str,
    url: str,
    *,
    repo: str,
    accept: str = "application/vnd.github+json",
    extra_headers: Optional[Dict[str, str]] = None,
    follow_redirects: bool = False,
) -> httpx.Response:
    """
    Executes an authenticated GitHub API request with bounded exponential backoff + jitter
    on transient 5xx / transport failures and one-time App token refresh on unexpected 401.
    """
    max_attempts = 3
    app_token_refreshed = False

    for attempt in range(max_attempts):
        token, auth_mode = _resolve_github_auth(force_refresh_app_token=app_token_refreshed)
        headers: Dict[str, str] = {
            "Accept": accept,
            "X-GitHub-Api-Version": _GITHUB_API_VERSION,
            "User-Agent": "Laterbox-Update-Service",
        }
        if extra_headers:
            headers.update(extra_headers)
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            with _create_github_http_client(follow_redirects=follow_redirects) as client:
                resp = client.request(method, url, headers=headers)
        except _get_httpx().TimeoutException as exc:
            if attempt + 1 < max_attempts:
                _sleep_backoff(attempt)
                continue
            raise _UpdateUpstreamError(
                504,
                "github_upstream_error",
                "Timed out communicating with GitHub Releases API.",
            ) from exc
        except _get_httpx().HTTPError as exc:
            if attempt + 1 < max_attempts:
                _sleep_backoff(attempt)
                continue
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                f"Failed to connect to GitHub Releases API ({type(exc).__name__}).",
            ) from exc

        if resp.status_code == 401:
            if auth_mode == "github_app" and not app_token_refreshed:
                _invalidate_cached_app_token()
                app_token_refreshed = True
                continue
            raise _UpdateUpstreamError(
                502,
                "github_auth_failed",
                "GitHub authentication failed while accessing release data.",
            )

        if _is_rate_limit_response(resp):
            retry_after = _parse_retry_after_seconds(resp) or 60
            # Brief secondary rate limit can be retried once with jitter inside request budget
            if attempt + 1 < max_attempts and retry_after <= 2:
                time.sleep(float(retry_after) + random.uniform(0.05, 0.25))
                continue
            with _state_lock:
                _rate_limit_until_by_repo[repo] = (
                    time.monotonic() + min(float(retry_after), 900.0),
                    retry_after,
                )
            raise _UpdateUpstreamError(
                429,
                "github_rate_limited",
                "GitHub API rate limit reached. Please try again later.",
                retry_after_seconds=retry_after,
            )

        if resp.status_code == 403:
            raise _UpdateUpstreamError(
                502,
                "github_auth_failed",
                "GitHub rejected access to repository releases (insufficient permissions).",
            )

        if resp.status_code in (500, 502, 503, 504) and attempt + 1 < max_attempts:
            _sleep_backoff(attempt)
            continue

        if resp.status_code >= 500:
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                f"GitHub server returned HTTP {resp.status_code}.",
            )

        return resp

    raise _UpdateUpstreamError(
        502,
        "github_upstream_error",
        "GitHub request failed after retries.",
    )


def _sleep_backoff(attempt: int) -> None:
    delay = min(2.0, (0.25 * (2**attempt)) + random.uniform(0.05, 0.25))
    time.sleep(delay)


def _verify_repo_access_on_404(
    repo: str,
    not_found_code: str = "release_not_found",
    not_found_msg: str = "No published stable release found in repository.",
) -> None:
    """
    On private repos, GitHub returns 404 when the token/App lacks repo access or Contents permission.
    Probe `/repos/{repo}/releases?per_page=1` to distinguish permission failure from missing release/asset.
    """
    url = f"{_GITHUB_API_BASE}/repos/{repo}/releases?per_page=1"
    resp = _github_request("GET", url, repo=repo)
    if resp.status_code == 200:
        raise _UpdateUpstreamError(
            404,
            not_found_code,
            not_found_msg,
        )
    raise _UpdateUpstreamError(
        502,
        "github_auth_failed",
        "Unable to access repository releases; check GitHub credentials and Contents read permission.",
    )


def _validate_signed_asset_redirect_url(location: str) -> str:
    clean = (location or "").strip()
    if not clean:
        raise _UpdateUpstreamError(
            502,
            "github_upstream_error",
            "GitHub asset endpoint returned an empty redirect location.",
        )
    parsed = urlsplit(clean)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise _UpdateUpstreamError(
            502,
            "github_upstream_error",
            "GitHub asset redirect URL is not valid HTTPS.",
        )
    host = (parsed.hostname or "").lower()
    is_allowed_host = any(
        host == suffix.lstrip(".") or host.endswith(suffix)
        for suffix in _ALLOWED_ASSET_HOST_SUFFIXES
    )
    if not is_allowed_host:
        raise _UpdateUpstreamError(
            502,
            "github_upstream_error",
            "GitHub asset redirect pointed to an unexpected host.",
        )
    return clean


def _resolve_asset_redirect_url(repo: str, asset_id: int) -> str:
    url = f"{_GITHUB_API_BASE}/repos/{repo}/releases/assets/{asset_id}"
    resp = _github_request(
        "GET",
        url,
        repo=repo,
        accept="application/octet-stream",
        follow_redirects=False,
    )
    if resp.status_code in (301, 302, 303, 307, 308):
        location = resp.headers.get("Location") or ""
        return _validate_signed_asset_redirect_url(location)
    if resp.status_code == 404:
        _verify_repo_access_on_404(
            repo,
            not_found_code="asset_not_found",
            not_found_msg=f"Release asset {asset_id} was not found.",
        )
    raise _UpdateUpstreamError(
        502,
        "github_upstream_error",
        f"GitHub asset resolution returned unexpected HTTP {resp.status_code}.",
    )


def _fetch_delta_manifest_for_asset(
    repo: str,
    asset_id: int,
    *,
    asset_updated_at: Optional[str] = None,
    force_refresh: bool = False,
    require_target_version: bool = True,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    now = time.monotonic()
    manifest_ttl = _float_env("LATERBOX_MANIFEST_CACHE_TTL_SEC", _DEFAULT_MANIFEST_CACHE_TTL_SEC, 60.0, 604800.0)
    with _state_lock:
        cached = _manifest_cache.get(asset_id)
        if (
            not force_refresh
            and cached
            and (now - cached["fetched_at"]) < manifest_ttl
            and (asset_updated_at is None or cached.get("updated_at") == asset_updated_at)
        ):
            return cached["manifest"], cached.get("error")

    def _load() -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        try:
            signed_url = _resolve_asset_redirect_url(repo, asset_id)
        except _UpdateUpstreamError as exc:
            if exc.code == "github_auth_failed":
                raise
            return None, exc.message
        # Fetch pre-signed CDN object WITHOUT Authorization header so no GitHub token is ever sent to CDN
        try:
            with _create_github_http_client(follow_redirects=True) as client:
                cdn_resp = client.get(
                    signed_url,
                    headers={"User-Agent": "Laterbox-Update-Service", "Accept": "application/json"},
                )
        except _get_httpx().TimeoutException:
            return None, "Timed out downloading manifest JSON"
        except _get_httpx().HTTPError as exc:
            return None, f"Failed downloading manifest JSON ({type(exc).__name__})"

        if cdn_resp.status_code not in (200, 206):
            return None, f"Manifest JSON download returned HTTP {cdn_resp.status_code}"

        try:
            parsed = cdn_resp.json()
        except Exception:
            return None, "Manifest JSON is malformed JSON"

        if not isinstance(parsed, dict):
            return None, "Manifest JSON is not an object"
        if require_target_version and not parsed.get("targetVersion"):
            return None, "delta-manifest.json is missing required fields"
        if not require_target_version and not (
            parsed.get("versionCode") or parsed.get("targetVersionCode") or parsed.get("version_code")
        ):
            return None, "manifest.json is missing versionCode"

        with _state_lock:
            _manifest_cache[asset_id] = {
                "manifest": parsed,
                "error": None,
                "updated_at": asset_updated_at,
                "fetched_at": time.monotonic(),
            }
        return parsed, None

    flight_key = f"manifest:{repo}:{asset_id}:{'refresh' if force_refresh else 'std'}"
    return _single_flight.do(flight_key, _load)


def _clean_version(raw: str) -> str:
    clean = (raw or "").strip()
    for prefix in ("Letterbox version ", "Laterbox version ", "Version ", "version ", "v", "V"):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
    return clean.strip()


def _normalize_release_payload(
    repo: str,
    release_json: Dict[str, Any],
    *,
    force_refresh_manifest: bool = False,
    channel: str = "public",
) -> Dict[str, Any]:
    if not isinstance(release_json, dict):
        raise _UpdateUpstreamError(
            502,
            "invalid_release_metadata",
            "GitHub release payload is malformed.",
        )

    tag_name = str(release_json.get("tag_name") or "").strip()
    if not tag_name:
        raise _UpdateUpstreamError(
            502,
            "invalid_release_metadata",
            "GitHub release payload is missing tag_name.",
        )

    raw_assets = release_json.get("assets")
    if raw_assets is None:
        raw_assets = []
    if not isinstance(raw_assets, list):
        raise _UpdateUpstreamError(
            502,
            "invalid_release_metadata",
            "GitHub release assets payload is malformed.",
        )

    normalized_assets: List[Dict[str, Any]] = []
    manifest_asset_id: Optional[int] = None
    manifest_asset_updated_at: Optional[str] = None
    debug_manifest_asset_id: Optional[int] = None
    debug_manifest_updated_at: Optional[str] = None
    channel_suffix = "?channel=internal" if channel == "internal" else ""

    for item in raw_assets:
        if not isinstance(item, dict):
            continue
        asset_id = item.get("id")
        name = str(item.get("name") or "").strip()
        size = int(item.get("size") or 0)
        content_type = str(item.get("content_type") or "application/octet-stream")
        if not isinstance(asset_id, int) or asset_id <= 0 or not name:
            continue
        lower_name = name.lower()
        if lower_name == "delta-manifest.json":
            manifest_asset_id = asset_id
            raw_updated = str(item.get("updated_at") or "").strip()
            manifest_asset_updated_at = raw_updated or None
        elif lower_name == "debug-manifest.json":
            debug_manifest_asset_id = asset_id
            raw_updated = str(item.get("updated_at") or "").strip()
            debug_manifest_updated_at = raw_updated or None
        normalized_assets.append(
            {
                "id": asset_id,
                "name": name,
                "size": size,
                "content_type": content_type,
                "download_path": f"/updates/laterbox/assets/{asset_id}/download-url{channel_suffix}",
            }
        )

    delta_manifest: Optional[Dict[str, Any]] = None
    delta_manifest_error: Optional[str] = None
    if manifest_asset_id is not None:
        delta_manifest, delta_manifest_error = _fetch_delta_manifest_for_asset(
            repo,
            manifest_asset_id,
            asset_updated_at=manifest_asset_updated_at,
            force_refresh=force_refresh_manifest,
        )

    debug_manifest: Optional[Dict[str, Any]] = None
    debug_manifest_error: Optional[str] = None
    if debug_manifest_asset_id is not None:
        debug_manifest, debug_manifest_error = _fetch_delta_manifest_for_asset(
            repo,
            debug_manifest_asset_id,
            asset_updated_at=debug_manifest_updated_at,
            force_refresh=force_refresh_manifest,
            require_target_version=False,
        )

    payload: Dict[str, Any] = {
        "repo": repo,
        "channel": channel,
        "release_id": release_json.get("id"),
        "tag_name": tag_name,
        "version": _clean_version(tag_name),
        "name": str(release_json.get("name") or tag_name),
        "body": str(release_json.get("body") or ""),
        "html_url": str(release_json.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag_name}"),
        "published_at": release_json.get("published_at"),
        "draft": bool(release_json.get("draft", False)),
        "prerelease": bool(release_json.get("prerelease", False)),
        "assets": normalized_assets,
        "delta_manifest": delta_manifest,
    }
    if debug_manifest is not None:
        payload["debug_manifest"] = debug_manifest
    if debug_manifest_error:
        payload["debug_manifest_error"] = debug_manifest_error
    if delta_manifest_error:
        payload["delta_manifest_error"] = delta_manifest_error
    return payload


_RELEASE_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,32}$")


def _get_latest_release_cached(
    repo: str,
    force_refresh: bool = False,
    *,
    tag: Optional[str] = None,
    channel: str = "public",
    include_prereleases: bool = False,
) -> Tuple[Dict[str, Any], str]:
    cache_ttl = _float_env("LATERBOX_RELEASE_CACHE_TTL_SEC", _DEFAULT_CACHE_TTL_SEC, 5.0, 3600.0)
    manual_cooldown = _float_env(
        "LATERBOX_RELEASE_MANUAL_REFRESH_COOLDOWN_SEC",
        _DEFAULT_MANUAL_REFRESH_COOLDOWN_SEC,
        0.0,
        300.0,
    )
    stale_max_age = _float_env(
        "LATERBOX_RELEASE_STALE_MAX_AGE_SEC",
        _DEFAULT_STALE_MAX_AGE_SEC,
        60.0,
        604800.0,
    )
    clean_tag = (tag or "").strip() or None
    if clean_tag:
        cache_key = f"{repo}::tag::{clean_tag}"
    elif include_prereleases:
        cache_key = f"{repo}::prereleases"
    else:
        cache_key = repo

    now = time.monotonic()
    with _state_lock:
        cached = _release_cache.get(cache_key)
        cooldown_entry = _rate_limit_until_by_repo.get(repo)

    if cached:
        age = now - cached["fetched_at"]
        since_last_check = now - cached["last_upstream_check_at"]
        if (not force_refresh and age < cache_ttl) or (force_refresh and since_last_check < manual_cooldown):
            return cached["payload"], "hit"

    if cooldown_entry and now < cooldown_entry[0]:
        retry_after = max(1, int(cooldown_entry[0] - now))
        if cached and (now - cached["fetched_at"]) <= stale_max_age:
            return cached["payload"], "stale"
        raise _UpdateUpstreamError(
            429,
            "github_rate_limited",
            "GitHub API rate limit cooldown active. Please try again shortly.",
            retry_after_seconds=retry_after,
        )

    def _fetch() -> Tuple[Dict[str, Any], str]:
        inner_now = time.monotonic()
        with _state_lock:
            inner_cached = _release_cache.get(cache_key)
            if inner_cached:
                inner_age = inner_now - inner_cached["fetched_at"]
                inner_since_check = inner_now - inner_cached["last_upstream_check_at"]
                if (not force_refresh and inner_age < cache_ttl) or (
                    force_refresh and inner_since_check < manual_cooldown
                ):
                    return inner_cached["payload"], "hit"

        extra_headers: Dict[str, str] = {}
        cached_etag = inner_cached.get("etag") if inner_cached else None
        if cached_etag:
            extra_headers["If-None-Match"] = cached_etag

        if clean_tag:
            url = f"{_GITHUB_API_BASE}/repos/{repo}/releases/tags/{clean_tag}"
        elif include_prereleases:
            url = f"{_GITHUB_API_BASE}/repos/{repo}/releases?per_page=10"
        else:
            url = f"{_GITHUB_API_BASE}/repos/{repo}/releases/latest"

        try:
            resp = _github_request("GET", url, repo=repo, extra_headers=extra_headers)
        except _UpdateUpstreamError as exc:
            # Never swallow auth errors into stale cache; surface misconfigured/revoked credentials immediately.
            if exc.code != "github_auth_failed" and inner_cached and (time.monotonic() - inner_cached["fetched_at"]) <= stale_max_age:
                logger.warning(
                    "Serving stale release cache for %s after upstream error (%s)",
                    cache_key,
                    exc.code,
                )
                return inner_cached["payload"], "stale"
            raise

        check_ts = time.monotonic()
        if resp.status_code == 304 and inner_cached:
            refreshed_payload = dict(inner_cached["payload"])
            manifest_asset = next(
                (
                    a
                    for a in refreshed_payload.get("assets") or []
                    if isinstance(a, dict) and str(a.get("name") or "").lower() == "delta-manifest.json"
                ),
                None,
            )
            if manifest_asset is not None and (
                force_refresh or (refreshed_payload.get("delta_manifest") is None and refreshed_payload.get("delta_manifest_error"))
            ):
                dm, dm_err = _fetch_delta_manifest_for_asset(
                    repo,
                    int(manifest_asset["id"]),
                    force_refresh=True,
                )
                refreshed_payload["delta_manifest"] = dm
                if dm_err:
                    refreshed_payload["delta_manifest_error"] = dm_err
                else:
                    refreshed_payload.pop("delta_manifest_error", None)

            debug_asset = next(
                (
                    a
                    for a in refreshed_payload.get("assets") or []
                    if isinstance(a, dict) and str(a.get("name") or "").lower() == "debug-manifest.json"
                ),
                None,
            )
            if debug_asset is not None and (
                force_refresh
                or (refreshed_payload.get("debug_manifest") is None and refreshed_payload.get("debug_manifest_error"))
            ):
                dbg_m, dbg_err = _fetch_delta_manifest_for_asset(
                    repo,
                    int(debug_asset["id"]),
                    force_refresh=True,
                    require_target_version=False,
                )
                if dbg_m is not None:
                    refreshed_payload["debug_manifest"] = dbg_m
                if dbg_err:
                    refreshed_payload["debug_manifest_error"] = dbg_err
                else:
                    refreshed_payload.pop("debug_manifest_error", None)

            with _state_lock:
                if cache_key in _release_cache:
                    _release_cache[cache_key]["payload"] = refreshed_payload
                    _release_cache[cache_key]["fetched_at"] = check_ts
                    _release_cache[cache_key]["last_upstream_check_at"] = check_ts
                    if resp.headers.get("ETag"):
                        _release_cache[cache_key]["etag"] = resp.headers["ETag"]
            return refreshed_payload, "revalidated"

        if resp.status_code == 404:
            if clean_tag:
                raise _UpdateUpstreamError(
                    404,
                    "release_not_found",
                    f"Release tag '{clean_tag}' was not found.",
                )
            _verify_repo_access_on_404(repo)

        if resp.status_code != 200:
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                f"GitHub release endpoint returned HTTP {resp.status_code}.",
            )

        try:
            raw_json = resp.json()
        except Exception as exc:
            raise _UpdateUpstreamError(
                502,
                "invalid_release_metadata",
                "GitHub release response contained invalid JSON.",
            ) from exc

        if include_prereleases and not clean_tag:
            if not isinstance(raw_json, list):
                raise _UpdateUpstreamError(
                    502,
                    "invalid_release_metadata",
                    "GitHub releases list response was not an array.",
                )
            non_drafts = [r for r in raw_json if isinstance(r, dict) and not r.get("draft", False)]
            release_json = next(
                (
                    r
                    for r in non_drafts
                    if any(
                        isinstance(a, dict) and str(a.get("name") or "") == "debug-manifest.json"
                        for a in (r.get("assets") or [])
                    )
                ),
                non_drafts[0] if non_drafts else None,
            )
            if release_json is None:
                raise _UpdateUpstreamError(
                    404,
                    "release_not_found",
                    "No published staging releases found in repository.",
                )
        else:
            release_json = raw_json

        normalized = _normalize_release_payload(
            repo,
            release_json,
            force_refresh_manifest=force_refresh,
            channel=channel,
        )
        etag = resp.headers.get("ETag", "").strip() or None
        with _state_lock:
            _release_cache[cache_key] = {
                "etag": etag,
                "payload": normalized,
                "fetched_at": check_ts,
                "last_upstream_check_at": check_ts,
                "cached_epoch": int(time.time()),
            }
        return normalized, "miss"

    return _single_flight.do(f"latest_release:{cache_key}:{'refresh' if force_refresh else 'std'}", _fetch)


def _require_invalidation_auth(request: Request, body_bytes: bytes) -> None:
    webhook_secret = os.environ.get("LATERBOX_GITHUB_WEBHOOK_SECRET", "").strip()
    sig_header = request.headers.get("x-hub-signature-256", "").strip()
    if webhook_secret and sig_header.startswith("sha256="):
        expected = "sha256=" + hmac.new(
            webhook_secret.encode("utf-8"),
            body_bytes,
            hashlib.sha256,
        ).hexdigest()
        if secrets.compare_digest(sig_header, expected):
            return
        raise HTTPException(status_code=401, detail="Invalid webhook signature")

    admin_token = security.get_admin_token()
    presented = security._extract_presented_token(request)
    if admin_token and presented and secrets.compare_digest(presented, admin_token):
        return
    raise HTTPException(status_code=401, detail="Unauthorized")


@router.get("/latest", dependencies=[Depends(security.require_api_auth)])
def get_latest_release(
    response: Response,
    refresh: bool = Query(False),
    tag: Optional[str] = Query(None),
    channel: str = Query("public"),
):
    clean_tag = (tag or "").strip() or None
    if clean_tag is not None and not _RELEASE_TAG_RE.fullmatch(clean_tag):
        raise HTTPException(status_code=400, detail="Invalid release tag parameter.")
    try:
        clean_channel = _normalize_channel(channel)
        repo = _get_repo_slug(clean_channel)
        include_prereleases = clean_channel == "internal"
        if clean_tag:
            cache_key = f"{repo}::tag::{clean_tag}"
        elif include_prereleases:
            cache_key = f"{repo}::prereleases"
        else:
            cache_key = repo
        if include_prereleases:
            payload, cache_status = _get_latest_release_cached(
                repo,
                force_refresh=refresh,
                tag=clean_tag,
                channel=clean_channel,
                include_prereleases=True,
            )
        else:
            payload, cache_status = _get_latest_release_cached(
                repo,
                force_refresh=refresh,
                tag=clean_tag,
            )
    except _UpdateUpstreamError as exc:
        raise exc.to_http_exception() from exc

    with _state_lock:
        entry = _release_cache.get(cache_key, {})
        cached_epoch = entry.get("cached_epoch") or int(time.time())

    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Laterbox-Cache"] = cache_status
    result = dict(payload)
    result["cache"] = {
        "status": cache_status,
        "cached_at": cached_epoch,
    }
    return result


@router.get("/assets/{asset_id}/download-url", dependencies=[Depends(security.require_api_auth)])
def get_release_asset_download_url(
    asset_id: int,
    response: Response,
    channel: str = Query("public"),
):
    if asset_id <= 0:
        raise HTTPException(status_code=400, detail="Invalid asset_id")

    try:
        clean_channel = _normalize_channel(channel)
        repo = _get_repo_slug(clean_channel)
        signed_url = _resolve_asset_redirect_url(repo, asset_id)
    except _UpdateUpstreamError as exc:
        raise exc.to_http_exception() from exc

    response.headers["Cache-Control"] = "no-store"
    return {
        "asset_id": asset_id,
        "download_url": signed_url,
        "expires_in_seconds": _DEFAULT_DOWNLOAD_URL_TTL_SEC,
        "supports_range": True,
    }


@router.post("/cache/invalidate")
async def invalidate_update_cache(request: Request):
    body_bytes = await request.body()
    _require_invalidation_auth(request, body_bytes)
    reset_update_caches()
    return {"status": "ok", "invalidated": True}


# Binary-verified Android versionCode values from immutable historical release APKs (v1.0.0–v1.0.34).
# Releases v1.0.35+ resolve targetVersionCode directly from delta-manifest.json or APK AndroidManifest.xml.
_VERIFIED_HISTORICAL_VERSION_CODES: Dict[str, int] = {
    "v1.0.0": 113,
    "v1.0.1": 114,
    "v1.0.2": 115,
    "v1.0.3": 116,
    "v1.0.4": 118,
    "v1.0.5": 119,
    "v1.0.6": 120,
    "v1.0.7": 121,
    "v1.0.8": 122,
    "v1.0.9": 123,
    "v1.0.10": 124,
    "v1.0.11": 125,
    "v1.0.12": 126,
    "v1.0.13": 127,
    "v1.0.14": 128,
    "v1.0.15": 129,
    "v1.0.16": 130,
    "v1.0.17": 131,
    "v1.0.18": 132,
    "v1.0.19": 133,
    "v1.0.20": 134,
    "v1.0.21": 135,
    "v1.0.22": 136,
    "v1.0.23": 137,
    "v1.0.24": 138,
    "v1.0.25": 139,
    "v1.0.26": 140,
    "v1.0.27": 141,
    "v1.0.28": 142,
    "v1.0.29": 143,
    "v1.0.32": 144,
    "v1.0.33": 145,
    "v1.0.34": 146,
}


def _semver_tuple(raw_version: str) -> Tuple[int, ...]:
    nums = [int(part) for part in re.findall(r"\d+", raw_version or "")]
    return tuple(nums) if nums else (0,)


def _parse_axml_version_code(axml: bytes) -> Optional[int]:
    import struct

    if len(axml) < 16:
        return None
    offset = 8
    res_ids: List[int] = []
    strings: List[str] = []
    while offset + 8 <= len(axml):
        ctype, hdr_size, csize = struct.unpack_from("<HHI", axml, offset)
        if ctype == 0x0001 and offset + 24 <= len(axml):
            str_count, _, flags, str_start = struct.unpack_from("<IIII", axml, offset + 8)
            is_utf8 = bool(flags & 256)
            pool_start = offset + str_start
            for i in range(str_count):
                so = struct.unpack_from("<I", axml, offset + hdr_size + 4 * i)[0]
                q = pool_start + so
                if q >= len(axml):
                    strings.append("")
                    continue
                if is_utf8:
                    q += 2 if (axml[q] & 0x80) else 1
                    q += 2 if (q < len(axml) and (axml[q] & 0x80)) else 1
                    end = axml.find(b"\x00", q)
                    if end < 0:
                        end = len(axml)
                    strings.append(axml[q:end].decode("utf-8", errors="replace"))
                else:
                    if q + 2 > len(axml):
                        strings.append("")
                        continue
                    u16 = struct.unpack_from("<H", axml, q)[0]
                    q += 2
                    strings.append(axml[q : q + 2 * u16].decode("utf-16-le", errors="replace"))
        elif ctype == 0x0180 and csize >= hdr_size:
            cnt = (csize - hdr_size) // 4
            res_ids = list(struct.unpack_from(f"<{cnt}I", axml, offset + hdr_size))
        elif ctype == 0x0102 and offset + hdr_size + 20 <= len(axml):
            name_idx = struct.unpack_from("<I", axml, offset + hdr_size + 4)[0]
            if name_idx < len(strings) and strings[name_idx] == "manifest":
                attr_start, attr_size, acnt = struct.unpack_from("<HHH", axml, offset + hdr_size + 8)
                if attr_size < 20:
                    return None
                apos = offset + hdr_size + attr_start
                for _ in range(acnt):
                    if apos + 20 > len(axml):
                        break
                    aname = struct.unpack_from("<I", axml, apos + 4)[0]
                    aval = struct.unpack_from("<I", axml, apos + 16)[0]
                    rid = res_ids[aname] if aname < len(res_ids) else None
                    sname = strings[aname] if aname < len(strings) else ""
                    if rid == 0x0101021B or sname == "versionCode":
                        return int(aval)
                    apos += attr_size
                return None
        if csize <= 0:
            break
        offset += csize
    return None


_APK_MAX_CD_BYTES = 8 * 1024 * 1024
_APK_MAX_MANIFEST_COMP_BYTES = 4 * 1024 * 1024
_APK_MAX_MANIFEST_DECOMP_BYTES = 4 * 1024 * 1024


def _read_apk_range_bytes(
    client: Any,
    url: str,
    start: int,
    end: int,
    *,
    max_bytes: int,
) -> Optional[bytes]:
    """Stream an HTTP 206 byte range, validating status and Content-Range before reading body bytes."""
    if start < 0 or end < start or max_bytes <= 0:
        return None
    expected_len = end - start + 1
    if expected_len > max_bytes:
        return None
    with client.stream("GET", url, headers={"Range": f"bytes={start}-{end}"}) as resp:
        if resp.status_code != 206:
            return None
        cr = str(resp.headers.get("Content-Range") or "").strip()
        m = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", cr, flags=re.IGNORECASE)
        if not m:
            return None
        cr_start = int(m.group(1))
        cr_end = int(m.group(2))
        if cr_start != start or cr_end < cr_start or (cr_end - cr_start + 1) > max_bytes:
            return None
        buf = bytearray()
        for chunk in resp.iter_bytes():
            if not chunk:
                continue
            if len(buf) + len(chunk) > max_bytes:
                return None
            buf.extend(chunk)
        return bytes(buf)


def _probe_apk_version_code(repo: str, asset_id: int) -> Optional[int]:
    import struct
    import zlib

    with _state_lock:
        if asset_id in _apk_version_cache:
            return _apk_version_cache[asset_id]

    try:
        signed_url = _resolve_asset_redirect_url(repo, asset_id)
        with _create_github_http_client(follow_redirects=True) as client:
            head_resp = client.head(signed_url)
            if head_resp.status_code != 200:
                return None
            total = int(head_resp.headers.get("Content-Length") or 0)
            if total <= 22:
                return None
            tail_start = max(0, total - 65536)
            tail = _read_apk_range_bytes(client, signed_url, tail_start, total - 1, max_bytes=65536)
            if not tail:
                return None
            eocd = tail.rfind(b"PK\x05\x06")
            if eocd < 0 or eocd + 20 > len(tail):
                return None
            cd_size, cd_offset = struct.unpack_from("<II", tail, eocd + 12)
            if cd_size <= 0 or cd_size > _APK_MAX_CD_BYTES:
                return None
            if cd_offset >= tail_start and (cd_offset - tail_start + cd_size) <= len(tail):
                cd = tail[cd_offset - tail_start : cd_offset - tail_start + cd_size]
            else:
                cd = _read_apk_range_bytes(
                    client,
                    signed_url,
                    cd_offset,
                    cd_offset + cd_size - 1,
                    max_bytes=cd_size,
                )
                if not cd or len(cd) < cd_size:
                    return None
            p = 0
            while p + 46 <= len(cd):
                if cd[p : p + 4] != b"PK\x01\x02":
                    break
                comp_method, _, _, _, comp_size, _, fn_len, ex_len, cm_len, _, _, _, lfh_off = struct.unpack_from(
                    "<HHHIIIHHHHHII", cd, p + 10
                )
                fn = cd[p + 46 : p + 46 + fn_len].decode("utf-8", errors="replace")
                if fn == "AndroidManifest.xml":
                    if comp_size > _APK_MAX_MANIFEST_COMP_BYTES:
                        return None
                    blob_end = lfh_off + 30 + fn_len + 512 + comp_size
                    blob_max = 30 + fn_len + 512 + comp_size + 1
                    blob = _read_apk_range_bytes(client, signed_url, lfh_off, blob_end, max_bytes=blob_max)
                    if not blob or len(blob) < 30:
                        return None
                    lfh_fn_len, lfh_ex_len = struct.unpack_from("<HH", blob, 26)
                    ds = 30 + lfh_fn_len + lfh_ex_len
                    if ds + comp_size <= len(blob):
                        raw = blob[ds : ds + comp_size]
                    else:
                        data_start = lfh_off + ds
                        data = _read_apk_range_bytes(
                            client,
                            signed_url,
                            data_start,
                            data_start + comp_size - 1,
                            max_bytes=max(1, comp_size),
                        )
                        if not data or len(data) < comp_size:
                            return None
                        raw = data[:comp_size]
                    if comp_method == 8:
                        decomp = zlib.decompressobj(-15)
                        axml = decomp.decompress(raw, _APK_MAX_MANIFEST_DECOMP_BYTES + 1)
                        if len(axml) > _APK_MAX_MANIFEST_DECOMP_BYTES or decomp.unconsumed_tail:
                            return None
                        tail_flush = decomp.flush(_APK_MAX_MANIFEST_DECOMP_BYTES + 1 - len(axml))
                        if len(axml) + len(tail_flush) > _APK_MAX_MANIFEST_DECOMP_BYTES:
                            return None
                        axml = axml + tail_flush
                    else:
                        if len(raw) > _APK_MAX_MANIFEST_DECOMP_BYTES:
                            return None
                        axml = raw
                    vc = _parse_axml_version_code(axml)
                    if vc is not None and vc > 0:
                        with _state_lock:
                            _apk_version_cache[asset_id] = vc
                    return vc
                p += 46 + fn_len + ex_len + cm_len
    except Exception:
        return None
    return None


def _resolve_release_version_code(
    repo: str,
    rel: Dict[str, Any],
    *,
    force_refresh: bool = False,
) -> Optional[int]:
    tag_name = str(rel.get("tag_name") or "").strip()
    if tag_name in _VERIFIED_HISTORICAL_VERSION_CODES:
        return _VERIFIED_HISTORICAL_VERSION_CODES[tag_name]

    assets = [a for a in (rel.get("assets") or []) if isinstance(a, dict)]
    release_manifest_asset = next(
        (a for a in assets if str(a.get("name") or "").lower() == "release-manifest.json"),
        None,
    )
    if release_manifest_asset and isinstance(release_manifest_asset.get("id"), int):
        rm, _ = _fetch_delta_manifest_for_asset(
            repo,
            int(release_manifest_asset["id"]),
            asset_updated_at=release_manifest_asset.get("updated_at"),
            force_refresh=force_refresh,
            require_target_version=False,
        )
        if rm:
            raw_code = rm.get("versionCode") or rm.get("targetVersionCode")
            if isinstance(raw_code, int) and not isinstance(raw_code, bool) and raw_code > 0:
                return int(raw_code)

    manifest_asset = next(
        (a for a in assets if str(a.get("name") or "").lower() == "delta-manifest.json"),
        None,
    )
    if manifest_asset and isinstance(manifest_asset.get("id"), int):
        dm, _ = _fetch_delta_manifest_for_asset(
            repo,
            int(manifest_asset["id"]),
            asset_updated_at=manifest_asset.get("updated_at"),
            force_refresh=force_refresh,
        )
        if dm and isinstance(dm.get("targetVersionCode"), int) and dm["targetVersionCode"] > 0:
            return int(dm["targetVersionCode"])

    apk_assets = [a for a in assets if str(a.get("name") or "").lower().endswith(".apk") and isinstance(a.get("id"), int)]
    preferred_apk = next(
        (a for a in apk_assets if "universal" in str(a.get("name") or "").lower()),
        apk_assets[0] if apk_assets else None,
    )
    if preferred_apk:
        return _probe_apk_version_code(repo, int(preferred_apk["id"]))
    return None


def get_latest_production_recommendation() -> Optional[Tuple[int, str]]:
    """Resolve the stable public release with the same version-code rules as the release catalogue."""
    try:
        repo = _get_repo_slug("public")
    except _UpdateUpstreamError:
        return None

    def load() -> Optional[Tuple[int, str]]:
        now = time.monotonic()
        with _state_lock:
            cached = _recommendation_cache.get(repo)
        if cached and now < cached[0]:
            return cached[1]
        last_good_at = cached[2] if cached else 0.0
        last_good = cached[3] if cached else None
        recommendation = None
        upstream_failed = False
        try:
            release, cache_status = _get_latest_release_cached(repo)
            if cache_status == "stale":
                upstream_failed = True
            else:
                tag = release["tag_name"]
                has_apk = any(asset["name"].lower().endswith(".apk") for asset in release["assets"])
                if has_apk and not release["draft"] and not release["prerelease"] and _RELEASE_TAG_RE.fullmatch(tag):
                    code = _resolve_release_version_code(repo, release)
                    if code and 0 < code <= 1_000_000:
                        recommendation = (code, tag)
                    else:
                        upstream_failed = True
        except _UpdateUpstreamError:
            upstream_failed = True
        if recommendation is not None:
            with _state_lock:
                _recommendation_cache[repo] = (now + 60.0, recommendation, now, recommendation)
            return recommendation
        if upstream_failed and last_good is not None and (now - last_good_at) < 3600.0:
            # Preserve last-known-good recommendation across transient GitHub/CDN errors
            with _state_lock:
                _recommendation_cache[repo] = (now + 30.0, last_good, last_good_at, last_good)
            return last_good
        if not upstream_failed:
            last_good_at, last_good = 0.0, None
        neg_ttl = 10.0 if upstream_failed else 60.0
        with _state_lock:
            _recommendation_cache[repo] = (now + neg_ttl, None, last_good_at, last_good)
        return None

    return _single_flight.do(f"recommend_latest:{repo}", load)


def get_latest_release_hint_from_cache() -> Dict[str, Any]:
    """Non-blocking helper for 426 Upgrade Required payloads reading only warm memory caches."""
    repo = _get_repo_slug()
    from security import get_public_site_url

    public_site_url = get_public_site_url()
    with _state_lock:
        cat = _catalogue_cache.get(repo)
        if cat:
            latest = (cat.get("payload") or {}).get("latest")
            if isinstance(latest, dict) and latest.get("tagName"):
                tag = str(latest["tagName"])
                return {
                    "latestStableTag": tag,
                    "latestStableVersion": str(latest.get("version") or _clean_version(tag)),
                    "latestVersionCode": int(latest.get("versionCode") or 0),
                    "updateUrl": f"{public_site_url}/releases/{tag}",
                }
        rel_entry = _release_cache.get(repo)
        if rel_entry:
            rel_payload = rel_entry.get("payload") or {}
            tag = str(rel_payload.get("tag_name") or "").strip()
            if tag:
                dm = rel_payload.get("delta_manifest") or {}
                vcode = dm.get("targetVersionCode") if isinstance(dm, dict) else 0
                return {
                    "latestStableTag": tag,
                    "latestStableVersion": str(rel_payload.get("version") or _clean_version(tag)),
                    "latestVersionCode": int(vcode or 0),
                    "updateUrl": f"{public_site_url}/releases/{tag}",
                }
    return {
        "latestStableTag": "",
        "latestStableVersion": "",
        "latestVersionCode": 0,
        "updateUrl": public_site_url,
    }


def get_release_catalogue(force_refresh: bool = False) -> Dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    repo = _get_repo_slug()
    cache_ttl = _float_env("LATERBOX_RELEASE_CACHE_TTL_SEC", _DEFAULT_CACHE_TTL_SEC, 5.0, 3600.0)
    stale_max_age = _float_env("LATERBOX_RELEASE_STALE_MAX_AGE_SEC", _DEFAULT_STALE_MAX_AGE_SEC, 60.0, 604800.0)

    now = time.monotonic()
    with _state_lock:
        cached = _catalogue_cache.get(repo)

    if cached and not force_refresh and (now - cached["fetched_at"]) < cache_ttl:
        return {**cached["payload"], "cache": {"status": "hit", "cachedAt": cached["cached_epoch"]}}

    def _load() -> Dict[str, Any]:
        with _state_lock:
            inner = _catalogue_cache.get(repo)
            if inner and not force_refresh and (time.monotonic() - inner["fetched_at"]) < cache_ttl:
                return {**inner["payload"], "cache": {"status": "hit", "cachedAt": inner["cached_epoch"]}}

        url = f"{_GITHUB_API_BASE}/repos/{repo}/releases?per_page=100"
        try:
            resp = _github_request("GET", url, repo=repo)
        except _UpdateUpstreamError:
            if inner and (time.monotonic() - inner["fetched_at"]) <= stale_max_age:
                return {**inner["payload"], "cache": {"status": "stale", "cachedAt": inner["cached_epoch"]}}
            raise

        if resp.status_code != 200:
            if inner and (time.monotonic() - inner["fetched_at"]) <= stale_max_age:
                return {**inner["payload"], "cache": {"status": "stale", "cachedAt": inner["cached_epoch"]}}
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                f"GitHub releases list returned HTTP {resp.status_code}.",
            )

        try:
            parsed_list = resp.json()
        except Exception:
            parsed_list = None
        if not isinstance(parsed_list, list):
            if inner and (time.monotonic() - inner["fetched_at"]) <= stale_max_age:
                return {**inner["payload"], "cache": {"status": "stale", "cachedAt": inner["cached_epoch"]}}
            raise _UpdateUpstreamError(
                502,
                "github_upstream_error",
                "GitHub releases list returned an invalid payload.",
            )

        raw_releases = [
            r
            for r in parsed_list
            if isinstance(r, dict)
            and not r.get("draft", False)
            and not r.get("prerelease", False)
            and str(r.get("tag_name") or "").strip()
        ]
        raw_releases.sort(
            key=lambda r: _semver_tuple(_clean_version(str(r.get("tag_name") or ""))),
            reverse=True,
        )

        def _build_entry(rel: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            tag_name = str(rel.get("tag_name") or "").strip()
            version = _clean_version(tag_name)
            vcode = _resolve_release_version_code(repo, rel, force_refresh=force_refresh)
            if vcode is None or vcode <= 0:
                return None
            return {
                "tagName": tag_name,
                "version": version,
                "versionCode": vcode,
                "publishedAt": rel.get("published_at") or "",
                "htmlUrl": str(rel.get("html_url") or f"https://github.com/{repo}/releases/tag/{tag_name}"),
                "supportsRemoteConfig": _semver_tuple(version) >= (1, 0, 62),
            }

        top_tag = str(raw_releases[0].get("tag_name") or "").strip() if raw_releases else ""
        with ThreadPoolExecutor(max_workers=8) as pool:
            resolved = [entry for entry in pool.map(_build_entry, raw_releases) if entry is not None]

        top_resolved = bool(resolved and top_tag and resolved[0]["tagName"] == top_tag)
        for idx, item in enumerate(resolved):
            is_latest = bool(top_resolved and idx == 0)
            item["isLatest"] = is_latest
            item["releaseStatus"] = "latest" if is_latest else "archived"

        payload = {
            "repo": repo,
            "releases": resolved,
            "latest": resolved[0] if top_resolved else None,
            "latestUnresolvedTag": top_tag if (top_tag and not top_resolved) else None,
        }
        cached_epoch = int(time.time())
        with _state_lock:
            _catalogue_cache[repo] = {
                "payload": payload,
                "fetched_at": time.monotonic(),
                "cached_epoch": cached_epoch,
            }
        return {**payload, "cache": {"status": "miss", "cachedAt": cached_epoch}}

    return _single_flight.do(f"release_catalogue:{repo}:{'refresh' if force_refresh else 'std'}", _load)
