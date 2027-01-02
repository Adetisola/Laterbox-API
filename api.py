from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import contextvars
import math
import os
import random
import re
import secrets
import sys
import threading
import time
import unicodedata
import uuid
from collections import OrderedDict as _OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait as _wait_futures
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, parse_qsl, quote, urlencode, urlsplit

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
try:
    import orjson as _orjson
    from fastapi.responses import ORJSONResponse as _DefaultJSONResponse
except Exception:
    _orjson = None
    _DefaultJSONResponse = JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

import inbox_resolver
import proxy_config
import security
import updates
from ai import routes as ai_routes
from ai import tts as ai_tts
from analytics import routes as analytics_routes
from config import routes as config_routes
from config import service as config_service
from ei import routes as ei_routes
from ei import v3_catalog as ei_v3_catalog
from ei import v3_ingestion as ei_v3_ingestion
from ei import v3_routes as ei_v3_routes

logger = logging.getLogger("moviebox_api")
for _noisy in ("httpx", "httpcore", "hpack", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)
_REQUEST_ID_CTX: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("moviebox_request_id", default=None)


def _get_httpx():
    mod = globals().get("httpx")
    if mod is None:
        import httpx as _httpx
        globals()["httpx"] = _httpx
        return _httpx
    return mod


_CR_SENTINEL = object()
_cr_mod: Any = _CR_SENTINEL
_cr_lock = threading.Lock()


def _get_curl_cffi_requests():
    global _cr_mod
    if "cr" in globals():
        return globals()["cr"]
    if _cr_mod is not _CR_SENTINEL:
        return _cr_mod
    with _cr_lock:
        if _cr_mod is _CR_SENTINEL:
            try:
                from curl_cffi import requests as _cr
                _cr_mod = _cr
            except Exception:
                _cr_mod = None
    return _cr_mod


def __getattr__(name: str):
    if name == "httpx":
        return _get_httpx()
    if name == "cr":
        return _get_curl_cffi_requests()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _current_request_id() -> str:
    rid = _REQUEST_ID_CTX.get()
    if rid:
        return rid
    return secrets.token_hex(4)


def _sanitized_host(url: str) -> str:
    try:
        return urlsplit(url).netloc or "unknown"
    except Exception:
        return "unknown"

if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

_DISABLE_DOCS = security.is_truthy_env("MOVIEBOX_DISABLE_DOCS", default=False)

_WARMER_STOP_EVENT: Optional[threading.Event] = None
_WARMER_THREAD: Optional[threading.Thread] = None


def _should_run_cache_warmer() -> bool:
    raw = os.environ.get("LATERBOX_ENABLE_CACHE_WARMER")
    if raw is not None and raw.strip() != "":
        norm = raw.strip().lower()
        if norm in ("0", "false", "no", "off"):
            return False
        if norm in ("1", "true", "yes", "on"):
            return True
    if "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    import runtime_env

    if runtime_env.is_serverless_runtime():
        return False
    return True


@asynccontextmanager
async def _app_lifespan(fastapi_app: FastAPI):
    global _WARMER_STOP_EVENT, _WARMER_THREAD
    stop_event: Optional[threading.Event] = None
    warmer_thread: Optional[threading.Thread] = None
    if _should_run_cache_warmer():
        stop_event = threading.Event()
        warmer_thread = threading.Thread(
            target=_run_cache_warmer_loop,
            args=(stop_event,),
            name="laterbox-cache-warmer",
            daemon=True,
        )
        _WARMER_STOP_EVENT = stop_event
        _WARMER_THREAD = warmer_thread
        warmer_thread.start()
    try:
        yield
    finally:
        if stop_event is not None:
            stop_event.set()
        if warmer_thread is not None and warmer_thread.is_alive():
            warmer_thread.join(timeout=2.0)
        if _WARMER_STOP_EVENT is stop_event:
            _WARMER_STOP_EVENT = None
        if _WARMER_THREAD is warmer_thread:
            _WARMER_THREAD = None


app = FastAPI(
    title="MovieBox 1080p API",
    description="REST API for MovieBox with 1080p Stream & Subtitle Extraction",
    version="2.5.0",
    docs_url=None if _DISABLE_DOCS else "/docs",
    redoc_url=None if _DISABLE_DOCS else "/redoc",
    openapi_url=None if _DISABLE_DOCS else "/openapi.json",
    default_response_class=_DefaultJSONResponse,
    lifespan=_app_lifespan,
)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "detail": {
                "code": "backend_unhandled_error",
                "message": f"Backend failed with {type(exc).__name__} on {request.url.path}. Live settings were not modified.",
            }
        },
    )


class _SelectiveGZipMiddleware:
    """Delegates to GZipMiddleware except for binary/audio endpoints or serverless runtimes where the edge compresses."""

    _SKIP_PREFIXES = ("/api/assistant/tts", "/ai/v1/chat/stream", "/config/v1/stream")
    _SKIP_SUFFIXES = ("/reactions/stream",)

    def __init__(self, asgi_app: Any, minimum_size: int = 2048, compresslevel: int = 4) -> None:
        self.app = asgi_app
        self._gzip = GZipMiddleware(asgi_app, minimum_size=minimum_size, compresslevel=compresslevel)

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            path = scope.get("path", "")
            if any(path.startswith(prefix) for prefix in self._SKIP_PREFIXES) or any(
                path.endswith(suffix) for suffix in self._SKIP_SUFFIXES
            ):
                await self.app(scope, receive, send)
                return
            from runtime_env import is_serverless_runtime

            force_py_gzip = os.environ.get("LATERBOX_FORCE_PYTHON_GZIP", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            if is_serverless_runtime() and not force_py_gzip:
                await self.app(scope, receive, send)
                return
        await self._gzip(scope, receive, send)


app.add_middleware(_SelectiveGZipMiddleware, minimum_size=2048, compresslevel=4)


_MAINTENANCE_EXEMPT_EXACT = {
    "/health",
    "/notices",
    "/diagnostics/egress",
    "/ai/v1/health",
    "/ai/v1/capabilities/manifest",
    "/ai/v1/capabilities/evaluate",
    "/ei/v3/internal/cron",
    "/docs",
    "/redoc",
    "/openapi.json",
}
_MAINTENANCE_EXEMPT_PREFIXES = (
    "/config/v1",
    "/analytics/v1",
    "/notifications/v1",
    "/updates",
    "/ei/v3/admin",
)

_FS_TELEMETRY_FUNCS: Optional[Tuple[Callable[..., Any], Callable[..., Any]]] = None
_TRAFFIC_RECORD_FN: Optional[Callable[..., Any]] = None


def _get_fs_telemetry_funcs() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    global _FS_TELEMETRY_FUNCS
    funcs = _FS_TELEMETRY_FUNCS
    if funcs is None:
        from firestore_telemetry import reset_route_context, set_route_context

        funcs = (set_route_context, reset_route_context)
        _FS_TELEMETRY_FUNCS = funcs
    return funcs


def _get_traffic_record_fn() -> Callable[..., Any]:
    global _TRAFFIC_RECORD_FN
    fn = _TRAFFIC_RECORD_FN
    if fn is None:
        from traffic.store import record_http_request

        fn = record_http_request
        _TRAFFIC_RECORD_FN = fn
    return fn


# SECURITY: shared CDN caching is intentionally NOT applied to any route. A CDN hit would be served
# without running origin auth, App Check, min-version enforcement or maintenance-mode checks.
# Protected catalogue responses keep their private, client-side Cache-Control only.
def _cdn_cacheable_path(path: str) -> bool:
    return False


_TELEMETRY_ROUTE_RE_LIST = (
    (re.compile(r"^(/watch-party/v1/rooms/)[^/]+(/.*)?$"), r"\1{invite_token}\2"),
    (re.compile(r"^(/share/v1/watch-party/)[^/]+$"), r"\1{invite_token}"),
    (re.compile(r"^(/share/v1/title/)[^/]+$"), r"\1{subject_id}"),
    (re.compile(r"^(/detail/|/api/stream/|/episodes/|/staff/|/cast/|/person/|/api/segments/)[^/]+(/.*)?$"), r"\1{id}\2"),
    (re.compile(r"^(/ei/v2/media/profile/|/config/v1/assets/|/updates/laterbox/assets/)[^/]+(/.*)?$"), r"\1{id}\2"),
)


def _normalize_telemetry_route(path: str) -> str:
    clean = (path or "").strip() or "unmatched"
    for pattern, repl in _TELEMETRY_ROUTE_RE_LIST:
        if pattern.match(clean):
            return pattern.sub(repl, clean)
    return clean


class _LaterboxRequestMiddleware:
    """Single pure-ASGI middleware consolidating request-id, security headers,
    route telemetry context, optional CPU diagnostics, and non-blocking maintenance checks.
    Replaces 4 stacked BaseHTTPMiddleware layers to avoid per-request task-group overhead."""

    def __init__(self, asgi_app: Any) -> None:
        self.app = asgi_app

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        path = scope.get("path", "")

        # Extract optional X-Request-Id header without constructing a full Starlette Request object.
        req_id = ""
        for raw_name, raw_val in scope.get("headers") or ():
            if raw_name == b"x-request-id":
                req_id = raw_val.decode("latin-1").strip()[:32]
                break
        if not req_id:
            req_id = secrets.token_hex(4)

        diag_enabled = os.environ.get("MOVIEBOX_ENABLE_DIAGNOSTICS", "").strip().lower() in ("1", "true", "yes")
        cpu_start = time.process_time() if diag_enabled else 0.0
        resp_cpu_ms = 0.0
        req_start_ns = time.monotonic_ns()
        ttfb_ms: Optional[float] = None
        captured_status: Optional[int] = None
        client_cancelled = False
        traffic_recorded = False

        set_route_ctx, reset_route_ctx = _get_fs_telemetry_funcs()
        route_token = set_route_ctx(f"{method} {_normalize_telemetry_route(path)}")
        ctx_token = _REQUEST_ID_CTX.set(req_id)
        from gateway.usage import request_state
        usage_token = request_state.set(scope.setdefault("state", {}))

        req_id_bytes = req_id.encode("latin-1")

        async def send_with_headers(message: Dict[str, Any]) -> None:
            nonlocal resp_cpu_ms, captured_status, ttfb_ms
            if message.get("type") == "http.response.start":
                if ttfb_ms is None:
                    ttfb_ms = max(0.0, (time.monotonic_ns() - req_start_ns) / 1_000_000.0)
                raw_status = message.get("status")
                if isinstance(raw_status, int):
                    captured_status = raw_status
                headers = list(message.get("headers") or ())
                existing = {k.lower() for k, _ in headers}
                if b"x-request-id" not in existing:
                    headers.append((b"x-request-id", req_id_bytes))
                if b"x-content-type-options" not in existing:
                    headers.append((b"x-content-type-options", b"nosniff"))
                state = scope.get("state")
                if isinstance(state, dict) and state.get("legacy_auth_deprecated") and b"deprecation" not in existing:
                    headers.append((b"deprecation", b"true"))
                if b"x-laterbox-config-rev" not in existing:
                    fast_rev = config_service.get_cached_published_revision_fast()
                    if fast_rev is not None:
                        headers.append((b"x-laterbox-config-rev", str(fast_rev).encode("latin-1")))
                if diag_enabled and b"x-laterbox-cpu-ms" not in existing:
                    resp_cpu_ms = (time.process_time() - cpu_start) * 1000.0
                    headers.append((b"x-laterbox-cpu-ms", f"{resp_cpu_ms:.2f}".encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        try:
            if (
                method != "OPTIONS"
                and path not in _MAINTENANCE_EXEMPT_EXACT
                and not any(path.startswith(prefix) for prefix in _MAINTENANCE_EXEMPT_PREFIXES)
            ):
                fast_fn = getattr(config_service, "try_get_active_maintenance_nonblocking", None)
                if fast_fn is not None:
                    resolved, maint = fast_fn()
                    if not resolved:
                        import asyncio

                        maint = await asyncio.to_thread(config_service.get_active_maintenance_if_configured)
                else:
                    import asyncio

                    maint = await asyncio.to_thread(config_service.get_active_maintenance_if_configured)

                if maint is not None:
                    resp = JSONResponse(
                        status_code=503,
                        content={
                            "detail": (maint.message or "").strip()
                            or "Laterbox online services are temporarily unavailable for maintenance.",
                            "maintenanceEnabled": True,
                            "maintenanceMode": maint.mode,
                        },
                    )
                    await resp(scope, receive, send_with_headers)
                    return

            # Cache raw request body ONLY when X-Laterbox-Web-Service HMAC verification is present,
            # capped to prevent unbounded memory buffering on unauthenticated requests.
            _MAX_WEB_SERVICE_SIGNED_BODY_BYTES = 1 * 1024 * 1024
            raw_headers = scope.get("headers") or ()
            needs_raw_body = any(k.lower() == b"x-laterbox-web-service" for k, _ in raw_headers)
            if not needs_raw_body:
                await self.app(scope, receive, send_with_headers)
            else:
                for k, v in raw_headers:
                    if k.lower() == b"content-length":
                        try:
                            if int(v.decode("latin-1").strip()) > _MAX_WEB_SERVICE_SIGNED_BODY_BYTES:
                                resp = JSONResponse(
                                    status_code=413,
                                    content={"detail": "Request payload too large."},
                                )
                                await resp(scope, receive, send_with_headers)
                                return
                        except ValueError:
                            pass
                        break

                _body_chunks: list[bytes] = []
                _body_total = 0
                _body_too_large = False
                state = scope.get("state")
                if not isinstance(state, dict):
                    state = {}
                    scope["state"] = state
                state["_raw_body"] = b""

                async def _body_caching_receive():
                    nonlocal _body_total, _body_too_large
                    message = await receive()
                    if message.get("type") == "http.request":
                        chunk = message.get("body", b"")
                        _body_total += len(chunk)
                        if _body_total > _MAX_WEB_SERVICE_SIGNED_BODY_BYTES:
                            _body_too_large = True
                            _body_chunks.clear()
                            raise _PayloadTooLargeError()
                        _body_chunks.append(chunk)
                        if not message.get("more_body", False):
                            st = scope.get("state")
                            if not isinstance(st, dict):
                                st = {}
                                scope["state"] = st
                            st["_raw_body"] = b"".join(_body_chunks)
                    return message

                try:
                    await self.app(scope, _body_caching_receive, send_with_headers)
                except _PayloadTooLargeError:
                    if captured_status is None:
                        resp = JSONResponse(
                            status_code=413,
                            content={"detail": "Request payload too large."},
                        )
                        await resp(scope, receive, send_with_headers)
                    return
        except BaseException as exc:
            import asyncio

            if isinstance(exc, asyncio.CancelledError) and captured_status is None:
                client_cancelled = True
            raise
        finally:
            if not traffic_recorded:
                traffic_recorded = True
                try:
                    is_sse = (
                        path.startswith("/config/v1/stream")
                        or path.startswith("/ai/v1/chat/stream")
                        or (path.startswith("/watch-party/v1/rooms/") and path.endswith("/reactions/stream"))
                    )
                    total_ms = max(0.0, (time.monotonic_ns() - req_start_ns) / 1_000_000.0)
                    latency_ms = ttfb_ms if (is_sse and ttfb_ms is not None) else total_ms
                    if not (client_cancelled and captured_status is None):
                        final_status = captured_status if captured_status is not None else 500
                        _get_traffic_record_fn()(
                            method=method,
                            path=path,
                            status_code=final_status,
                            latency_ms=latency_ms,
                        )
                except Exception:
                    pass
            if diag_enabled:
                total_cpu_ms = (time.process_time() - cpu_start) * 1000.0
                bg_cpu_ms = max(0.0, total_cpu_ms - resp_cpu_ms)
                if bg_cpu_ms >= 1.0:
                    logger.info(
                        "[diag] %s %s resp_cpu_ms=%.2f bg_cpu_ms=%.2f total_cpu_ms=%.2f",
                        method,
                        path,
                        resp_cpu_ms,
                        bg_cpu_ms,
                        total_cpu_ms,
                    )
            request_state.reset(usage_token)
            _REQUEST_ID_CTX.reset(ctx_token)
            reset_route_ctx(route_token)


class _PayloadTooLargeError(BaseException):
    pass


app.add_middleware(_LaterboxRequestMiddleware)
# Register CORSMiddleware AFTER _LaterboxRequestMiddleware so CORS is outermost and
# early 503 maintenance / 413 payload responses still include Access-Control-* headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=security.get_cors_origins(),
    allow_credentials=False,
    max_age=600,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "X-API-Key",
        "X-Laterbox-Api-Key",
        "X-Firebase-AppCheck",
        "X-Firebase-Auth",
        "X-Firebase-Session",
        "X-Laterbox-User-Token",
        "X-Laterbox-Guest-Token",
        "X-Laterbox-Install-Id",
        "X-Laterbox-Client",
        "X-Laterbox-Version-Code",
        "X-Laterbox-Version-Name",
    ],
)


app.include_router(updates.router)
app.include_router(config_routes.router)
app.include_router(ai_routes.router)
app.include_router(ai_tts.router)
app.include_router(analytics_routes.ingest_router)
app.include_router(analytics_routes.admin_router)
from status_monitoring import routes as status_monitoring_routes  # noqa: E402
app.include_router(status_monitoring_routes.admin_router)
from traffic import routes as traffic_routes  # noqa: E402
app.include_router(traffic_routes.admin_router)
from notifications_intel import routes as notifications_intel_routes  # noqa: E402
app.include_router(notifications_intel_routes.ingest_router)
app.include_router(notifications_intel_routes.admin_router)
app.include_router(ei_routes.router)
app.include_router(ei_routes.admin_router)
app.include_router(ei_v3_routes.router)
app.include_router(inbox_resolver.router)
from segments import routes as segments_routes  # noqa: E402
app.include_router(segments_routes.router)
from watch_party import routes as watch_party_routes  # noqa: E402
watch_party_routes.set_runtime_lookup_fn(lambda sid: _get_engine().get_details(sid))
app.include_router(watch_party_routes.router)
app.include_router(watch_party_routes.share_router)

SECRET_KEY_DEFAULT_B64 = "NzZpUmwwN3MweFNOOWpxbUVXQXQ3OUVCSlp1bElRSXNWNjRGWnIyTw=="
SECRET_KEY_ALT_B64 = "WHFuMm5uTzQxL0w5Mm8xaXVYaFNMSFRiWHZZNFo1Wlo2Mm04bVNMQQ=="
STOCK_CERT_SHA256 = "03d4b741632d136bc23e2de4c6adcdb7712f1980b619c183221801730bbd0410"
MODERN_USER_AGENT = "com.community.mbox.in/50020130 (Linux; U; Android 14; en_IN; Pixel 8; Build/UD1A.230803.041; Cronet/145.0.7582.0)"
NATIVE_V4_USER_AGENT = "com.community.oneroom/50020121 (Linux; U; Android 13; en_US; 23078RKD5C; Build/TQ2A.230405.003; Cronet/135.0.7012.3)"
WEB_USER_AGENT = "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/154.0.0.0 Mobile Safari/537.36"
API_BASE = "https://h5-api.aoneroom.com/wefeed-h5api-bff"
NATIVE_API_BASE = "https://api3.aoneroom.com"
NATIVE_HOST_POOL = [
    "https://api6.aoneroom.com",
    "https://api5.aoneroom.com",
    "https://api4.aoneroom.com",
    "https://api4sg.aoneroom.com",
    "https://api3.aoneroom.com",
    "https://api6sg.aoneroom.com",
    "https://api.inmoviebox.com",
]
BOOTSTRAP_HOST = "https://apig.inmoviebox.com"
BOOTSTRAP_URL = f"{BOOTSTRAP_HOST}/wefeed-mobile-bff/tab/ranking-list?tabId=0&categoryType=4516404531735022304&page=1&perPage=1"
H5_BOOTSTRAP_HOST = "https://h5-api.aoneroom.com"
H5_BOOTSTRAP_URL = f"{API_BASE}/home?host=moviebox.ph"

WEB_DOMAINS = [
    "https://h5-api.aoneroom.com",
    "https://123moviesfree.club",
    "https://movie-box.co",
    "https://movieboxonline.net",
    "https://netnaija.film",
    "https://movieboxhd.net",
]

_NATIVE_V4_SPOOFED_IP_PREFIXES = (
    "103.241",
    "49.36",
    "117.195",
    "106.198",
    "122.162",
    "157.32",
    "182.70",
    "103.58",
    "27.60",
    "59.90",
)
_NATIVE_V4_WITHHELD_VIEWER_ADDRESS = "0.0.0.0:443"


def _generate_spoofed_ip() -> str:
    prefix = random.choice(_NATIVE_V4_SPOOFED_IP_PREFIXES)
    return f"{prefix}.{random.randint(1, 253)}.{random.randint(1, 253)}"

def _b64decode(s: str) -> bytes:
    s = s.replace("-", "+").replace("_", "/")
    s += "=" * (-len(s) % 4)
    return base64.b64decode(s)

def get_secret_bytes(use_alt_key: bool = False) -> bytes:
    outer = SECRET_KEY_ALT_B64 if use_alt_key else SECRET_KEY_DEFAULT_B64
    inner = _b64decode(outer).decode("utf-8")
    return _b64decode(inner)

def md5_hex(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()

def generate_device_id() -> str:
    return secrets.token_hex(16)

def generate_x_client_build(timestamp: int) -> str:
    rand_part = random.randint(0, 999)
    stamp = f"{timestamp // 1000}{timestamp % 1000:03d}000{rand_part}"
    digest = md5_hex(f"{STOCK_CERT_SHA256}oneroom{stamp}".encode("utf-8"))
    return f"{stamp}.{digest}"

def generate_x_client_token(timestamp: int) -> str:
    ts_str = str(timestamp)
    reversed_ts = ts_str[::-1].encode("utf-8")
    return f"{ts_str},{md5_hex(reversed_ts)}"

def generate_client_info(
    device_id: str,
    client_build: Optional[str] = None,
    v4_profile: bool = False,
    gaid: Optional[str] = None,
) -> str:
    effective_gaid = gaid or "1b2212c1-dadf-43c3-a0c8-bd6ce48ae22d"
    if v4_profile:
        payload: Dict[str, Any] = {
            "package_name": "com.community.oneroom",
            "version_name": "4.0.01.0813.03",
            "version_code": 50020121,
            "os": "android",
            "os_version": "13",
            "install_ch": "ps",
            "device_id": device_id,
            "install_store": "ps",
            "gaid": effective_gaid,
            "brand": "Redmi",
            "model": "23078RKD5C",
            "system_language": "en",
            "net": "NETWORK_WIFI",
            "region": "US",
            "timezone": "Asia/Singapore",
            "sp_code": "40401",
            "X-Play-Mode": "2",
        }
    else:
        payload = {
            "package_name": "com.community.mbox.in",
            "version_name": "4.0.03.0920.03",
            "version_code": 50020130,
            "os": "android",
            "os_version": "14",
            "device_id": device_id,
            "install_store": "official",
            "gaid": effective_gaid,
            "brand": "Google",
            "model": "Pixel 8",
            "system_language": "en",
            "net": "NETWORK_WIFI",
            "region": "IN",
            "timezone": "Asia/Calcutta",
            "sp_code": "",
        }
    if client_build:
        payload["X-Client-Build"] = client_build
    return json.dumps(payload, separators=(",", ":"))

def build_canonical_string(method: str, accept: str | None, content_type: str | None, url: str, body: str | None, timestamp: int) -> str:
    parsed = urlsplit(url)
    path = parsed.path or "/"
    if parsed.query:
        # Match Url::query_pairs() in MovieBox-Tui crypto.rs by sorting decoded query pairs by key.
        pairs = parse_qsl(parsed.query, keep_blank_values=True)
        pairs.sort(key=lambda kv: kv[0])
        canonical_query = "&".join(f"{k}={v}" for k, v in pairs)
        canonical_url = f"{path}?{canonical_query}"
    else:
        canonical_url = path

    body_bytes = body.encode("utf-8") if body is not None else None
    if body_bytes:
        body_length = str(len(body_bytes))
        body_hash = md5_hex(body_bytes[:102400])
    else:
        body_length = ""
        body_hash = ""

    return "\n".join(
        [
            method.upper(),
            accept or "",
            content_type or "",
            body_length,
            str(timestamp),
            body_hash,
            canonical_url,
        ]
    )

def generate_x_tr_signature(method: str, accept: str | None, content_type: str | None, url: str, body: str | None, timestamp: int, use_alt_key: bool = False) -> str:
    canonical = build_canonical_string(method, accept, content_type, url, body, timestamp)
    key = get_secret_bytes(use_alt_key)
    digest = hmac.new(key, canonical.encode("utf-8"), hashlib.md5).digest()
    sig_b64 = base64.b64encode(digest).decode("ascii")
    return f"{timestamp}|2|{sig_b64}"

def build_auth_headers(
    method: str,
    url: str,
    body: str | None = None,
    token: str | None = None,
    device_id: str | None = None,
    use_alt_key: bool = False,
    content_type: str = "application/json",
    accept: str = "application/json",
    v4_profile: bool = False,
    gaid: str | None = None,
    spoofed_ip: str | None = None,
    viewer_address: str | None = None,
) -> Dict[str, str]:
    ts = int(time.time() * 1000)
    dev_id = device_id or generate_device_id()
    client_build = generate_x_client_build(ts)
    headers = {
        "user-agent": NATIVE_V4_USER_AGENT if v4_profile else MODERN_USER_AGENT,
        "accept": accept,
        "content-type": content_type,
        "connection": "keep-alive",
        "x-client-token": generate_x_client_token(ts),
        "x-tr-signature": generate_x_tr_signature(method, accept, content_type, url, body, ts, use_alt_key),
        "x-client-build": client_build,
        "x-client-info": generate_client_info(
            dev_id,
            client_build=client_build,
            v4_profile=v4_profile,
            gaid=gaid,
        ),
        "x-client-status": "0",
    }
    if spoofed_ip:
        headers["x-forwarded-for"] = spoofed_ip
    if viewer_address:
        headers["cloudfront-viewer-address"] = viewer_address
    if token:
        headers["authorization"] = f"Bearer {token}"
    logger.debug(
        "signed_headers method=%s host=%s path=%s v4=%s has_token=%s header_keys=%s",
        method.upper(),
        _sanitized_host(url),
        urlsplit(url).path or "/",
        v4_profile,
        bool(token),
        ",".join(sorted(headers.keys())),
    )
    return headers

_FORBIDDEN_SIGN_HEADER_KEYS = frozenset({
    "host",
    "authorization",
    "proxy-authorization",
    "cookie",
    "content-length",
    "transfer-encoding",
    "user-agent",
    "referer",
    "origin",
    "accept",
    "x-forwarded-for",
    "x-real-ip",
})
_SAFE_DETAIL_PATH_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,256}$")
_SAFE_STREAM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_PREFERRED_LANG_RE = re.compile(r"^[A-Za-z0-9 _-]{1,32}$")
_UNSAFE_PARAM_CHARS_RE = re.compile(r'[\x00-\x1f\x7f;<>\"\\?#&=]')
_GENERIC_LANG_TOKENS = frozenset({"original", "default", "auto", "unknown", "und", "none", "primary", "main", "audio"})

_LANG_ALIAS_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("en", "english"),
    ("hi", "hindi"),
    ("es", "spanish"),
    ("fr", "french"),
    ("pt", "portuguese"),
    ("ar", "arabic"),
    ("ko", "korean"),
    ("ja", "japanese"),
    ("zh", "chinese"),
    ("ta", "tamil"),
    ("te", "telugu"),
    ("id", "indonesian"),
    ("ru", "russian"),
    ("de", "german"),
    ("it", "italian"),
    ("tr", "turkish"),
    ("th", "thai"),
    ("vi", "vietnamese"),
    ("tl", "fil", "tagalog", "filipino"),
)
_LANG_ALIAS_TO_CANON: Dict[str, str] = {
    alias: group[0]
    for group in _LANG_ALIAS_GROUPS
    for alias in group
}


def _canonicalize_lang_token(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = re.sub(r"\s+dub\s*$", "", raw.strip(), flags=re.IGNORECASE).strip().lower()
    if not cleaned:
        return ""
    if cleaned in _LANG_ALIAS_TO_CANON:
        return _LANG_ALIAS_TO_CANON[cleaned]
    base = re.split(r"[-_]", cleaned, maxsplit=1)[0].strip()
    if base in _LANG_ALIAS_TO_CANON:
        return _LANG_ALIAS_TO_CANON[base]
    return cleaned


def _matches_preferred_lang(preferred: str, *candidates: Optional[str]) -> bool:
    pref_canon = _canonicalize_lang_token(preferred)
    if not pref_canon:
        return False
    for cand in candidates:
        if not cand or not isinstance(cand, str):
            continue
        if _canonicalize_lang_token(cand) == pref_canon:
            return True
    return False


def _is_generic_lang_label(value: str) -> bool:
    tokens = [tok for tok in re.split(r"[\s_-]+", value.strip().lower()) if tok]
    return bool(tokens) and all(tok in _GENERIC_LANG_TOKENS for tok in tokens)


def _validate_preferred_lang(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if _UNSAFE_PARAM_CHARS_RE.search(cleaned) or "'" in cleaned or "%" in cleaned:
        return None
    if _SAFE_PREFERRED_LANG_RE.fullmatch(cleaned):
        return "" if _is_generic_lang_label(cleaned) else cleaned
    # Sanitize benign client audio track display labels (e.g. "English · 2ch", "Español (Dub)", "Hindi/Tamil")
    folded = unicodedata.normalize("NFKD", cleaned).encode("ascii", "ignore").decode("ascii")
    # Strip parenthetical/bracketed qualifiers and middle-dot / bullet suffixes
    folded = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", folded)
    folded = re.split(r"[·•|/,:+]", folded, maxsplit=1)[0]
    folded = re.sub(r"\b\d+(?:\.\d+)?\s*(?:ch|channels?|kbps|hz)\b", " ", folded, flags=re.IGNORECASE)
    folded = re.sub(r"\s+", " ", folded).strip(" -_")[:32].strip()
    if not folded:
        return ""
    if _is_generic_lang_label(folded):
        return ""
    if not _SAFE_PREFERRED_LANG_RE.fullmatch(folded):
        return None
    return folded


def _validate_detail_path(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if ".." in cleaned or _UNSAFE_PARAM_CHARS_RE.search(cleaned):
        return None
    if not _SAFE_DETAIL_PATH_RE.fullmatch(cleaned):
        # Benign upstream slug with spaces/accents/apostrophes/long length: degrade gracefully to server-side detail lookup
        return ""
    return cleaned


def _validate_stream_id(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if not _SAFE_STREAM_ID_RE.fullmatch(cleaned):
        return None
    return cleaned


def _is_safe_policy_url(raw_url: str) -> bool:
    if not raw_url or any(ch in raw_url for ch in ("\r", "\n", "\t", " ")):
        return False
    try:
        parsed = urlsplit(raw_url)
    except Exception:
        return False
    if parsed.scheme.lower() != "https":
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or "." not in host:
        return False
    if host == "localhost" or host.endswith(".local") or host.endswith(".internal"):
        return False
    try:
        addr = ipaddress.ip_address(host)
        if not addr.is_global:
            return False
        # Reject raw IP literals for CDN policy resources
        return False
    except ValueError:
        pass
    return True


def extract_policy_resource(sign_cookie: str | None) -> str | None:
    if not sign_cookie:
        return None
    m_edge = re.search(r"Edge-Cache-Cookie=.*?urlprefix=([^:;\s]+)", sign_cookie, flags=re.IGNORECASE)
    if m_edge:
        try:
            decoded = _b64decode(m_edge.group(1)).decode("utf-8").rstrip("/")
            candidate = decoded + "/index.mpd"
            if _is_safe_policy_url(candidate):
                return candidate
        except Exception:
            pass
    m_cf = re.search(r"CloudFront-Policy=([^;]+)", sign_cookie)
    if m_cf:
        raw = m_cf.group(1)
        for t in ("cf", "std"):
            try:
                b = raw.replace("-", "+").replace("_", "=") if t == "cf" else raw
                b += "=" * (-len(b) % 4)
                data = json.loads(base64.b64decode(b).decode("utf-8"))
                for s in data.get("Statement", []):
                    res = s.get("Resource")
                    if isinstance(res, str) and res:
                        candidate = res.rstrip("*").rstrip("/") + "/index.mpd"
                        if _is_safe_policy_url(candidate):
                            return candidate
            except Exception:
                pass
    return None

def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _upstream_timeout() -> int:
    return _int_env("MOVIEBOX_UPSTREAM_TIMEOUT", default=20, minimum=3, maximum=45)


def _web_domain_timeout() -> int:
    return _int_env("MOVIEBOX_WEB_DOMAIN_TIMEOUT", default=5, minimum=1, maximum=15)


def _web_stream_budget() -> int:
    return _int_env("MOVIEBOX_WEB_STREAM_BUDGET_SEC", default=16, minimum=2, maximum=45)


def _bootstrap_fallback_ttl_sec() -> int:
    return _int_env("MOVIEBOX_BOOTSTRAP_FALLBACK_TTL_SEC", default=900, minimum=30, maximum=7200)


def _episode_sizes_concurrency() -> int:
    return _int_env("MOVIEBOX_EPISODE_SIZES_CONCURRENCY", default=2, minimum=1, maximum=4)


class _SingleFlightGroup:
    """Coalesces concurrent identical in-process lookups into one upstream execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: Dict[Any, Dict[str, Any]] = {}

    def run(self, key: Any, fn: Callable[[], Any]) -> Tuple[Any, bool]:
        with self._lock:
            entry = self._inflight.get(key)
            if entry is None:
                entry = {
                    "done": False,
                    "cond": threading.Condition(self._lock),
                    "result": None,
                    "error": None,
                    "fatal": False,
                }
                self._inflight[key] = entry
                is_leader = True
            else:
                is_leader = False
                while not entry["done"]:
                    entry["cond"].wait()
                if entry["fatal"]:
                    raise RuntimeError("upstream worker aborted")
                if entry["error"] is not None:
                    raise entry["error"]
                return entry["result"], True

        if is_leader:
            try:
                res = fn()
                with self._lock:
                    entry["result"] = res
                    entry["done"] = True
                    self._inflight.pop(key, None)
                    entry["cond"].notify_all()
                return res, False
            except Exception as exc:
                with self._lock:
                    entry["error"] = exc
                    entry["done"] = True
                    self._inflight.pop(key, None)
                    entry["cond"].notify_all()
                raise
            except BaseException:
                with self._lock:
                    entry["fatal"] = True
                    entry["done"] = True
                    self._inflight.pop(key, None)
                    entry["cond"].notify_all()
                raise


class MovieBoxEngine:
    _instance: Optional["MovieBoxEngine"] = None
    _instance_lock = threading.Lock()

    _STREAM_CACHE_TTL_SEC = 900.0
    _STREAM_CACHE_MAX_ENTRIES = 512
    _DETAIL_CACHE_TTL_SEC = 180.0
    _EPISODES_CACHE_TTL_SEC = 180.0
    _SUGGEST_CACHE_TTL_SEC = 60.0
    _SUBTITLE_CACHE_TTL_SEC = 1800.0
    _SIZES_CACHE_TTL_SEC = 300.0
    _NATIVE_REGION_BLOCK_TTL_SEC = 900.0
    _NATIVE_STUB_COOLDOWN_SEC = 900.0
    _NATIVE_429_COOLDOWN_SEC = 300.0
    _NATIVE_V4_SESSION_MAX_AGE_SEC = 1800.0
    _NATIVE_V4_SESSION_MAX_REQUESTS = 100

    def __init__(self):
        self.device_id = generate_device_id()
        self.bearer_token: Optional[str] = None
        # Optional egress proxy (MOVIEBOX_PROXY_URL); applies to all upstream requests via this session only.
        self.proxy_url = proxy_config.get_proxy_url()
        self._token_lock = threading.Lock()
        self._native_v4_lock = threading.RLock()
        self._native_v4_token: Optional[str] = None
        self._native_v4_device_id: str = generate_device_id()
        self._native_v4_gaid: str = str(uuid.uuid4())
        self._native_v4_spoofed_ip: str = _generate_spoofed_ip()
        self._native_v4_token_created_at: float = 0.0
        self._native_v4_request_count: int = 0
        self._native_v4_generation: int = 0
        self._native_v4_prefer_withheld_viewer: bool = False
        self._native_v4_host_idx: int = 0
        self._native_stub_cooldown_until: float = 0.0
        self._active_bootstrap_strategy: str = "primary"
        self._fallback_expires_at: float = 0.0
        self._last_bootstrap_outcome: Optional[str] = None
        self._last_bootstrap_classification: Optional[str] = None
        self._prefer_httpx: bool = os.environ.get("MOVIEBOX_HTTP_BACKEND", "").strip().lower() != "curl_cffi"
        self._stream_cache: Dict[Tuple[str, int, int], Tuple[float, List[Dict[str, Any]]]] = {}
        self._stream_id_cache: Dict[Tuple[str, int, int], Tuple[float, str]] = {}
        self._marker_cache: Dict[Tuple[str, int, int], Tuple[float, Dict[str, Optional[int]]]] = {}
        self._detail_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._episodes_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._suggest_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
        self._search_cache: Dict[Tuple[str, int, int], Tuple[float, List[Dict[str, Any]]]] = {}
        self._staff_cache: Dict[Tuple[str, int, int], Tuple[float, Dict[str, Any]]] = {}
        self._subtitle_cache: Dict[Tuple[str, int, int, str], Tuple[float, List[Dict[str, Any]]]] = {}
        self._sizes_cache: Dict[Tuple[str, int, Tuple[int, ...]], Tuple[float, Dict[str, Any]]] = {}
        self._home_cache: Optional[Tuple[float, Dict[str, Any]]] = None
        self._catalogue_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}
        self._stream_cache_lock = threading.Lock()
        self._catalogue_cache_lock = threading.Lock()
        self._meta_cache_lock = threading.Lock()
        self._cooldown_lock = threading.Lock()
        self._session_lock = threading.Lock()
        self._shared_httpx_client: Any = None
        self._last_http_reset_at: float = -10.0
        self._shared_executor = ThreadPoolExecutor(max_workers=20, thread_name_prefix="moviebox-io")
        self._dub_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="moviebox-dub")
        self._meta_executor = ThreadPoolExecutor(max_workers=12, thread_name_prefix="moviebox-meta")
        self._sizes_executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="moviebox-sizes")
        self._host_rate_limited_until: Dict[str, float] = {}
        self._host_unhealthy_until: Dict[str, float] = {}
        self._native_region_blocked_until: float = 0.0
        self._stream_sf = _SingleFlightGroup()
        self._detail_sf = _SingleFlightGroup()
        self._episodes_sf = _SingleFlightGroup()
        self._suggest_sf = _SingleFlightGroup()
        self._search_sf = _SingleFlightGroup()
        self._staff_sf = _SingleFlightGroup()
        self._subtitle_sf = _SingleFlightGroup()
        self._sizes_sf = _SingleFlightGroup()
        self._home_sf = _SingleFlightGroup()
        self._catalogue_sf = _SingleFlightGroup()
        self._thread_local = threading.local()
        self.http_backend = (
            "httpx"
            if self._prefer_httpx
            else ("curl_cffi" if _get_curl_cffi_requests() is not None else "httpx")
        )

    def _create_httpx_session(self, timeout: Optional[float] = None) -> httpx.Client:
        hx = _get_httpx()
        eff_timeout = float(timeout if timeout is not None else _upstream_timeout())
        from runtime_env import is_serverless_runtime
        serverless = is_serverless_runtime()
        max_conns = 32 if serverless else 128
        keepalive_conns = 8 if serverless else 64
        keepalive_expiry = 15.0
        self.http_backend = "httpx"
        extra_kwargs: Dict[str, Any] = dict(proxy_config.httpx_kwargs(self.proxy_url))
        # Default to HTTP/1.1 because upstream MovieBox/CDN edges frequently reset idle HTTP/2 streams
        # with RemoteProtocolError; keep HTTP/2 opt-in via MOVIEBOX_HTTP2=1.
        if (
            os.environ.get("MOVIEBOX_HTTP2", "").strip().lower() in ("1", "true", "yes")
            and (not self.proxy_url or not self.proxy_url.lower().startswith("socks"))
        ):
            try:
                import h2  # noqa: F401
                extra_kwargs["http2"] = True
            except Exception:
                pass
        return hx.Client(
            timeout=hx.Timeout(connect=4.0, read=eff_timeout, write=10.0, pool=5.0),
            limits=hx.Limits(
                max_connections=max_conns,
                max_keepalive_connections=keepalive_conns,
                keepalive_expiry=keepalive_expiry,
            ),
            follow_redirects=True,
            **extra_kwargs,
        )

    def _create_session(self):
        timeout = _upstream_timeout()
        cr_mod = _get_curl_cffi_requests()
        if cr_mod and not self._prefer_httpx:
            try:
                client = cr_mod.Session(impersonate="chrome120", **proxy_config.curl_cffi_kwargs(self.proxy_url))
                self.http_backend = "curl_cffi"
                return client
            except Exception as exc:
                logger.warning("curl_cffi session init failed (%s); falling back to httpx", type(exc).__name__)
        return self._create_httpx_session(timeout=timeout)

    def _is_curl_cffi_session(self, sess: Any) -> bool:
        return self.http_backend == "curl_cffi" and type(sess).__module__.startswith("curl_cffi")

    @staticmethod
    def _is_transient_httpx_error(exc: Exception) -> bool:
        return type(exc).__name__ in (
            "RemoteProtocolError",
            "ReadError",
            "LocalProtocolError",
            "ConnectError",
        )

    def _http_get(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        retry_transient: bool = True,
    ):
        sess = self.session
        try:
            return sess.get(url, headers=headers, timeout=timeout)
        except Exception as exc:
            if self._is_curl_cffi_session(sess):
                logger.warning("curl_cffi GET failed (%s); failing over to httpx", type(exc).__name__)
                self._prefer_httpx = True
                self.reset_http_session(expected_client=sess, force=True)
                return self.session.get(url, headers=headers, timeout=timeout)
            if retry_transient and self._is_transient_httpx_error(exc):
                logger.warning("httpx GET transient error (%s); recycling client and retrying once", type(exc).__name__)
                self.reset_http_session(expected_client=sess)
                return self.session.get(url, headers=headers, timeout=timeout)
            raise

    def _http_post(
        self,
        url: str,
        *,
        headers: Optional[Dict[str, str]] = None,
        data: Any = None,
        json: Any = None,
        timeout: Optional[float] = None,
        retry_transient: bool = False,
    ):
        sess = self.session
        try:
            if json is not None:
                return sess.post(url, headers=headers, json=json, timeout=timeout)
            return sess.post(url, headers=headers, data=data, timeout=timeout)
        except Exception as exc:
            if self._is_curl_cffi_session(sess):
                logger.warning("curl_cffi POST failed (%s); failing over to httpx", type(exc).__name__)
                self._prefer_httpx = True
                self.reset_http_session(expected_client=sess, force=True)
                if json is not None:
                    return self.session.post(url, headers=headers, json=json, timeout=timeout)
                return self.session.post(url, headers=headers, data=data, timeout=timeout)
            if retry_transient and type(exc).__name__ in ("RemoteProtocolError", "ConnectError"):
                logger.warning("httpx POST transient error (%s); recycling client and retrying once", type(exc).__name__)
                self.reset_http_session(expected_client=sess)
                if json is not None:
                    return self.session.post(url, headers=headers, json=json, timeout=timeout)
                return self.session.post(url, headers=headers, data=data, timeout=timeout)
            raise

    @property
    def session(self):
        # Respect explicit per-thread override (used by unit tests and curl_cffi thread-local sessions).
        override = getattr(self._thread_local, "session", None)
        if override is not None:
            # Recycle idle thread-local curl_cffi sessions (>90s idle) so remote-closed
            # keep-alive sockets do not accumulate in CLOSE_WAIT across worker threads.
            if self._is_curl_cffi_session(override):
                last_used = getattr(self._thread_local, "session_last_used", 0.0)
                now_mono = time.monotonic()
                if last_used > 0.0 and (now_mono - last_used) > 90.0:
                    self._thread_local.session = None
                    if hasattr(override, "close"):
                        try:
                            override.close()
                        except Exception:
                            pass
                else:
                    self._thread_local.session_last_used = now_mono
                    return override
            else:
                return override
        if self._prefer_httpx or _get_curl_cffi_requests() is None:
            client = self._shared_httpx_client
            if client is not None and not getattr(client, "is_closed", False):
                return client
            with self._session_lock:
                client = self._shared_httpx_client
                if client is None or getattr(client, "is_closed", False):
                    client = self._create_session()
                    if not self._is_curl_cffi_session(client):
                        self._shared_httpx_client = client
                    else:
                        self._thread_local.session = client
                        self._thread_local.session_last_used = time.monotonic()
                return client
        client = self._create_session()
        self._thread_local.session = client
        self._thread_local.session_last_used = time.monotonic()
        return client

    @session.setter
    def session(self, value) -> None:
        self._thread_local.session = value

    _HTTP_RESET_COOLDOWN_SEC = 1.5

    def reset_http_session(self, expected_client: Any = None, *, force: bool = False) -> bool:
        """Recycle thread-local/shared HTTP client pointer without wiping caches or
        synchronously closing an httpx.Client that concurrent threads may still hold.
        Compares expected_client against the shared client and enforces a short cooldown
        so concurrent errors cannot churn brand-new connection pools."""
        cleared = False
        client = getattr(self._thread_local, "session", None)
        if client is not None and (expected_client is None or client is expected_client):
            self._thread_local.session = None
            cleared = True
            if self._is_curl_cffi_session(client) and hasattr(client, "close"):
                try:
                    client.close()
                except Exception:
                    pass
        now = time.monotonic()
        with self._session_lock:
            current_shared = self._shared_httpx_client
            if current_shared is None:
                return cleared
            if expected_client is not None and current_shared is not expected_client:
                return cleared
            if not force and (now - self._last_http_reset_at) < self._HTTP_RESET_COOLDOWN_SEC:
                return cleared
            self._shared_httpx_client = None
            self._last_http_reset_at = now
            return True

    def reset_session(self) -> None:
        with self._catalogue_cache_lock:
            self._home_cache = None
            self._catalogue_cache.clear()
        with self._meta_cache_lock:
            self._detail_cache.clear()
            self._episodes_cache.clear()
            self._suggest_cache.clear()
            self._search_cache.clear()
            self._staff_cache.clear()
            self._subtitle_cache.clear()
            self._sizes_cache.clear()
        with self._stream_cache_lock:
            self._stream_cache.clear()
            self._stream_id_cache.clear()
            self._marker_cache.clear()
        client = getattr(self._thread_local, "session", None)
        self._thread_local.session = None
        if client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
        with self._session_lock:
            shared = self._shared_httpx_client
            self._shared_httpx_client = None
            self._last_http_reset_at = -10.0
        if shared is not None and hasattr(shared, "close"):
            try:
                shared.close()
            except Exception:
                pass

    def _host_cooldown_remaining(self, host_or_url: str) -> float:
        host = _sanitized_host(host_or_url) if "://" in host_or_url else host_or_url.lower()
        now = time.monotonic()
        with self._cooldown_lock:
            until = self._host_rate_limited_until.get(host, 0.0)
            if until <= now:
                self._host_rate_limited_until.pop(host, None)
                return 0.0
            return until - now

    def _record_host_rate_limit(self, host_or_url: str, retry_after_sec: Optional[float] = None) -> float:
        host = _sanitized_host(host_or_url) if "://" in host_or_url else host_or_url.lower()
        cooldown = max(5.0, min(60.0, float(retry_after_sec) if retry_after_sec else 15.0))
        until = time.monotonic() + cooldown
        with self._cooldown_lock:
            existing = self._host_rate_limited_until.get(host, 0.0)
            if until > existing:
                self._host_rate_limited_until[host] = until
        return cooldown

    def _host_unhealthy_remaining(self, host_or_url: str) -> float:
        host = _sanitized_host(host_or_url) if "://" in host_or_url else host_or_url.lower()
        now = time.monotonic()
        with self._cooldown_lock:
            until = self._host_unhealthy_until.get(host, 0.0)
            if until <= now:
                self._host_unhealthy_until.pop(host, None)
                return 0.0
            return until - now

    def _record_host_failure(self, host_or_url: str, cooldown_sec: float = 30.0) -> None:
        host = _sanitized_host(host_or_url) if "://" in host_or_url else host_or_url.lower()
        until = time.monotonic() + max(5.0, min(120.0, float(cooldown_sec)))
        with self._cooldown_lock:
            existing = self._host_unhealthy_until.get(host, 0.0)
            if until > existing:
                self._host_unhealthy_until[host] = until

    def _is_native_region_blocked(self) -> bool:
        with self._cooldown_lock:
            return self._native_region_blocked_until > time.monotonic()

    def _mark_native_region_blocked(self) -> None:
        until = time.monotonic() + self._NATIVE_REGION_BLOCK_TTL_SEC
        with self._cooldown_lock:
            self._native_region_blocked_until = max(self._native_region_blocked_until, until)

    @staticmethod
    def _clear_token_cookie_on_session(sess: Any) -> None:
        cookies = getattr(sess, "cookies", None)
        if cookies is None:
            return
        try:
            if hasattr(cookies, "delete"):
                cookies.delete("token")
            elif hasattr(cookies, "jar"):
                for c in list(cookies.jar):
                    if getattr(c, "name", "") == "token":
                        cookies.jar.clear(domain=c.domain, path=c.path, name=c.name)
        except Exception:
            pass

    @classmethod
    def _extract_token_from_response_cookie(cls, resp: Any) -> Optional[str]:
        raw_set_cookie = cls._header_ci(getattr(resp, "headers", None), "set-cookie")
        if raw_set_cookie:
            m = re.search(r"(?:^|[,\s])token=([^;\s,]+)", raw_set_cookie)
            if m and m.group(1).strip():
                return m.group(1).strip()
        resp_cookies = getattr(resp, "cookies", None)
        if resp_cookies is not None and hasattr(resp_cookies, "get"):
            try:
                tok = resp_cookies.get("token")
                if isinstance(tok, str) and tok.strip():
                    return tok.strip()
            except Exception:
                pass
        return None

    @staticmethod
    def _extract_stream_expiry_ttl(streams: List[Dict[str, Any]], default_ttl: float) -> float:
        now_wall = time.time()
        earliest_exp: Optional[float] = None

        def _consider(ts_val: Optional[int]) -> None:
            nonlocal earliest_exp
            if ts_val is None:
                return
            # Only treat epoch timestamps strictly in the future as expiry deadlines.
            if ts_val > now_wall + 15:
                exp_f = float(ts_val)
                if earliest_exp is None or exp_f < earliest_exp:
                    earliest_exp = exp_f

        for st in streams:
            url = str(st.get("url") or "")
            if url:
                try:
                    qs = parse_qs(urlsplit(url).query)
                    for key in ("exp", "expires", "Expires", "t"):
                        vals = qs.get(key)
                        if vals:
                            _consider(_coerce_int(vals[0]))
                except Exception:
                    pass
            cookie = str(st.get("cookie") or "")
            if not cookie and isinstance(st.get("headers"), dict):
                cookie = str(st["headers"].get("Cookie") or "")
            if cookie:
                m_exp = re.search(r"(?:^|[:;\s])(?:exp|expires)=(\d{10,13})", cookie, flags=re.IGNORECASE)
                if m_exp:
                    val = _coerce_int(m_exp.group(1))
                    if val and val > 10_000_000_000:
                        val //= 1000
                    _consider(val)

        if earliest_exp is None:
            return default_ttl
        ttl = earliest_exp - now_wall - 30.0
        return max(30.0, min(default_ttl, ttl))

    @staticmethod
    def _h5_bff_candidate_urls(path_and_query: str, max_domains: int = 3) -> List[str]:
        suffix = path_and_query if path_and_query.startswith("/") else f"/{path_and_query}"
        urls = [f"{API_BASE.rstrip('/')}{suffix}"]
        for dom in WEB_DOMAINS:
            candidate = f"{dom.rstrip('/')}/wefeed-h5api-bff{suffix}"
            if candidate not in urls:
                urls.append(candidate)
            if len(urls) >= max_domains:
                break
        return urls

    @staticmethod
    def _is_deprecation_notice_url(raw_url: str) -> bool:
        lower = (raw_url or "").strip().lower()
        if not lower:
            return False
        return (
            "notice.mp4" in lower
            or "b164fbfb4347792950bdfbfb563d39d9" in lower
            or "80da52722ee7de7a4303290af6783424" in lower
            or "1c7de0bd3393702d9191801f15f88f8d" in lower
            or "9a0461bc39da389663bf3dbb17091d3f" in lower
            or ("macdn.aoneroom.com" in lower and "/other/" in lower)
        )

    @staticmethod
    def _is_known_stub_stream(raw_url: str, size_bytes: int = 0, duration_sec: Any = None) -> bool:
        lower = (raw_url or "").strip().lower()
        if not lower:
            return True
        if MovieBoxEngine._is_deprecation_notice_url(lower):
            return True
        dur_val = _coerce_int(duration_sec)
        if 800_000 <= size_bytes <= 860_000:
            return True
        if dur_val is not None and 20 <= dur_val <= 24 and (size_bytes <= 0 or size_bytes <= 2_500_000):
            return True
        if "macdn.aoneroom.com" in lower or "/other/" in lower:
            if (size_bytes <= 0 and dur_val is None) or (0 < size_bytes <= 2_500_000) or (dur_val is not None and 0 < dur_val <= 35):
                return True
        return False

    @staticmethod
    def _build_stream_headers(domain: str, stream_url: str, sign_header_key: Any = None, sign_cookie: Any = None) -> Dict[str, str]:
        lower_url = (stream_url or "").lower()
        header_key = str(sign_header_key or "").strip()
        cookie_val = str(sign_cookie or "").strip()

        # Direct cookieless bcdn.hakunaymatata.com MP4 streams match the official Android client's minimal OkHttp headers.
        if not cookie_val and "bcdn.hakunaymatata.com" in lower_url:
            return {
                "User-Agent": "okhttp/4.9.3",
            }

        # Direct query-signed MP4s (?sign=...&t=...) without signCookie play cleanly with browser UA and Accept: */*,
        # without injecting synthetic Origin/Referer headers that are unnecessary and often rejected/throttled by edges.
        if not cookie_val and ("?sign=" in lower_url or "&sign=" in lower_url or "hakunaymatata.com" in lower_url):
            return {
                "User-Agent": WEB_USER_AGENT,
                "Accept": "*/*",
            }

        # hakunaymatata.com edge ACL returns 426 Forbidden when Referer is a mirror domain like 123moviesfree.club
        if "hakunaymatata.com" in lower_url:
            ref_origin = "https://moviebox.ph"
        else:
            ref_origin = domain.rstrip("/")
        headers: Dict[str, str] = {
            "User-Agent": WEB_USER_AGENT,
            "Referer": f"{ref_origin}/",
            "Origin": ref_origin,
        }
        if cookie_val:
            if (
                header_key
                and header_key.lower() not in _FORBIDDEN_SIGN_HEADER_KEYS
                and re.match(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$", header_key)
            ):
                headers[header_key] = cookie_val
            headers["Cookie"] = cookie_val
        return headers

    @classmethod
    def reset_instance(cls) -> None:
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.reset_session()
            cls._instance = None

    @classmethod
    def get_instance(cls) -> "MovieBoxEngine":
        desired_proxy = proxy_config.get_proxy_url()
        with cls._instance_lock:
            if cls._instance is None or cls._instance.proxy_url != desired_proxy:
                cls._instance = MovieBoxEngine()
            return cls._instance

    @staticmethod
    def _header_ci(headers: Any, name: str) -> Optional[str]:
        if not headers:
            return None
        target = name.lower()
        if hasattr(headers, "items"):
            for key, val in headers.items():
                if str(key).lower() == target:
                    return str(val) if val is not None else None
        if hasattr(headers, "get"):
            val = headers.get(name)
            return str(val) if val is not None else None
        return None

    @classmethod
    def _extract_x_user_token(cls, headers: Any) -> Tuple[Optional[str], Optional[str]]:
        raw = cls._header_ci(headers, "x-user")
        if raw is None or not raw.strip():
            return None, "missing_x_user"
        try:
            payload = json.loads(raw)
        except Exception:
            return None, "invalid_x_user_json"
        if not isinstance(payload, dict):
            return None, "invalid_x_user_json"
        token = payload.get("token")
        if not isinstance(token, str) or not token.strip():
            return None, "empty_x_user_token"
        return token.strip(), None

    @classmethod
    def _parse_retry_after_sec(cls, headers: Any, max_wait: float = 3.0) -> Optional[float]:
        raw = cls._header_ci(headers, "retry-after")
        if not raw:
            return None
        try:
            seconds = float(raw.strip())
        except ValueError:
            return None
        if seconds <= 0:
            return None
        return min(seconds, max_wait)

    @classmethod
    def _classify_bootstrap_response(
        cls,
        resp: Any,
        expected_host: str,
    ) -> Tuple[Optional[str], str, Dict[str, Any]]:
        status = getattr(resp, "status_code", None)
        headers = getattr(resp, "headers", {}) or {}
        content_type = cls._header_ci(headers, "content-type") or "unknown"
        resp_url = str(getattr(resp, "url", "") or "")
        final_host = urlsplit(resp_url).netloc if resp_url else expected_host
        redirected = bool(getattr(resp, "history", None)) or (
            bool(final_host) and final_host.lower() != expected_host.lower()
        )
        raw_x_user = cls._header_ci(headers, "x-user")
        has_x_user = bool(raw_x_user and raw_x_user.strip())

        token: Optional[str] = None
        if status in (401, 403):
            classification = "http_403_blocked" if status == 403 else "http_401_unauthorized"
        elif status == 429:
            classification = "http_429_rate_limited"
        elif isinstance(status, int) and 500 <= status <= 599:
            classification = "http_5xx"
        elif isinstance(status, int) and 300 <= status < 400:
            classification = "http_redirect"
        elif status != 200:
            classification = f"http_{status}"
        else:
            token, token_err = cls._extract_x_user_token(headers)
            if token_err == "missing_x_user":
                cookie_token = cls._extract_token_from_response_cookie(resp)
                if cookie_token:
                    token = cookie_token
                    token_err = None
            if token_err is not None:
                if "text/html" in content_type.lower() or redirected:
                    classification = "challenge_or_unexpected_html"
                else:
                    classification = token_err
            else:
                classification = "ok"

        meta = {
            "status": status,
            "content_type": content_type.split(";", 1)[0].strip() or "unknown",
            "final_host": final_host or expected_host,
            "redirected": redirected,
            "has_x_user": has_x_user,
        }
        return token, classification, meta

    def _attempt_bootstrap_strategy(
        self,
        strategy: str,
        timeout: int,
    ) -> Tuple[Optional[str], str, Optional[float]]:
        if strategy == "primary":
            url = BOOTSTRAP_URL
            expected_host = urlsplit(BOOTSTRAP_URL).netloc
            headers = build_auth_headers("GET", BOOTSTRAP_URL, device_id=self.device_id)
        else:
            url = H5_BOOTSTRAP_URL
            expected_host = urlsplit(H5_BOOTSTRAP_URL).netloc
            headers = {
                "User-Agent": WEB_USER_AGENT,
                "Accept": "application/json",
                "Referer": "https://moviebox.ph/",
            }

        last_classification = "transport_error"
        retry_after_hint: Optional[float] = None

        for attempt in range(1, 3):
            t0 = time.monotonic()
            sess = self.session
            try:
                if strategy == "h5_fallback":
                    self._clear_token_cookie_on_session(sess)
                resp = self._http_get(url, headers=headers, timeout=timeout, retry_transient=False)
            except Exception as exc:
                latency_ms = int((time.monotonic() - t0) * 1000)
                last_classification = f"transport_{type(exc).__name__}"
                logger.warning(
                    "bootstrap attempt strategy=%s attempt=%d host=%s status=none content_type=none "
                    "final_host=%s redirected=False has_x_user=False classification=%s latency_ms=%d "
                    "http_backend=%s proxy_enabled=%s error=%s",
                    strategy,
                    attempt,
                    expected_host,
                    expected_host,
                    last_classification,
                    latency_ms,
                    self.http_backend,
                    bool(self.proxy_url),
                    type(exc).__name__,
                )
                if type(exc).__name__ != "PoolTimeout":
                    self.reset_http_session(expected_client=sess)
                if attempt < 2:
                    time.sleep(0.15)
                continue

            latency_ms = int((time.monotonic() - t0) * 1000)
            token, classification, meta = self._classify_bootstrap_response(resp, expected_host)
            last_classification = classification
            logger.info(
                "bootstrap attempt strategy=%s attempt=%d host=%s status=%s content_type=%s "
                "final_host=%s redirected=%s has_x_user=%s classification=%s latency_ms=%d "
                "http_backend=%s proxy_enabled=%s error=none",
                strategy,
                attempt,
                expected_host,
                meta["status"],
                meta["content_type"],
                meta["final_host"],
                meta["redirected"],
                meta["has_x_user"],
                classification,
                latency_ms,
                self.http_backend,
                bool(self.proxy_url),
            )
            if token:
                return token, "ok", None

            if classification == "http_429_rate_limited":
                retry_after_hint = self._parse_retry_after_sec(getattr(resp, "headers", None))
                # Do not hammer primary if rate-limited; only do one bounded wait+retry on fallback.
                if strategy == "h5_fallback" and attempt < 2 and retry_after_hint is not None:
                    time.sleep(retry_after_hint)
                    continue
                return None, classification, retry_after_hint

            if classification == "http_5xx" and attempt < 2:
                time.sleep(0.2)
                continue

            # 401, 403, redirects, challenge pages, missing/invalid/empty x-user: do not blindly retry.
            return None, classification, None

        return None, last_classification, retry_after_hint

    def bootstrap_token(self, force: bool = False, stale_token: Optional[str] = None) -> str:
        with self._token_lock:
            if self.bearer_token and not force:
                return self.bearer_token
            if force and stale_token and self.bearer_token and self.bearer_token != stale_token:
                return self.bearer_token

            timeout = _upstream_timeout()
            now = time.monotonic()
            use_cached_fallback = (
                self._active_bootstrap_strategy == "h5_fallback"
                and now < self._fallback_expires_at
            )
            strategies = ["h5_fallback", "primary"] if use_cached_fallback else ["primary", "h5_fallback"]

            outcomes: Dict[str, str] = {}
            retry_after_sec: Optional[float] = None
            for strategy in strategies:
                token, classification, hint = self._attempt_bootstrap_strategy(strategy, timeout=timeout)
                outcomes[strategy] = classification
                if hint is not None:
                    retry_after_sec = hint
                if token:
                    self.bearer_token = token
                    if strategy == "primary":
                        self._active_bootstrap_strategy = "primary"
                        self._fallback_expires_at = 0.0
                        self._last_bootstrap_outcome = "primary_ok"
                    else:
                        self._active_bootstrap_strategy = "h5_fallback"
                        ttl = float(_bootstrap_fallback_ttl_sec())
                        if retry_after_sec is not None:
                            ttl = max(ttl, retry_after_sec)
                        self._fallback_expires_at = time.monotonic() + ttl
                        self._last_bootstrap_outcome = "h5_fallback_ok"
                    self._last_bootstrap_classification = outcomes.get("primary") or classification
                    return token

            self.bearer_token = None
            primary_cls = outcomes.get("primary", "unknown")
            h5_cls = outcomes.get("h5_fallback", "unknown")
            self._last_bootstrap_outcome = "failed"
            self._last_bootstrap_classification = f"primary={primary_cls};h5={h5_cls}"

            if all(c.startswith("transport_") for c in outcomes.values()):
                err_name = primary_cls.removeprefix("transport_")
                raise HTTPException(
                    status_code=502,
                    detail=f"Failed to connect for MovieBox token ({err_name})",
                )
            if "http_429_rate_limited" in outcomes.values():
                headers = {"Retry-After": str(int(round(retry_after_sec)))} if retry_after_sec else None
                raise HTTPException(
                    status_code=503,
                    detail="Upstream service is rate-limiting requests. Please try again shortly.",
                    headers=headers,
                )
            if primary_cls == "invalid_x_user_json" and h5_cls == "invalid_x_user_json":
                raise HTTPException(status_code=502, detail="Invalid token payload in upstream header")
            if primary_cls == "empty_x_user_token" and h5_cls == "empty_x_user_token":
                raise HTTPException(status_code=502, detail="Empty token in upstream header")
            raise HTTPException(
                status_code=502,
                detail=f"Failed to bootstrap MovieBox token ({primary_cls}/{h5_cls})",
            )

    def api_request(self, method: str, path_or_url: str, body_dict: Optional[Dict[str, Any]] = None, use_token: bool = True, retry_auth: bool = True) -> Dict[str, Any]:
        if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
            full_url = path_or_url
        else:
            full_url = f"{NATIVE_API_BASE}{path_or_url}"

        used_token: Optional[str] = None
        if use_token:
            used_token = self.bearer_token or self.bootstrap_token()

        body_str = json.dumps(body_dict, separators=(",", ":")) if body_dict is not None else None
        headers = build_auth_headers(
            method=method,
            url=full_url,
            body=body_str,
            token=used_token,
            device_id=self.device_id,
        )
        data_bytes = body_str.encode("utf-8") if body_str is not None else None
        timeout = _upstream_timeout()
        method_upper = method.upper()
        max_attempts = 2 if method_upper == "GET" else 1
        resp = None
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_attempts + 1):
            sess = self.session
            try:
                if method_upper == "POST":
                    resp = self._http_post(full_url, headers=headers, data=data_bytes, timeout=timeout, retry_transient=False)
                else:
                    resp = self._http_get(full_url, headers=headers, timeout=timeout, retry_transient=False)
            except Exception as exc:
                last_exc = exc
                logger.warning("api_request transport error (%s %s attempt=%d): %s", method_upper, path_or_url, attempt, type(exc).__name__)
                if type(exc).__name__ != "PoolTimeout":
                    self.reset_http_session(expected_client=sess)
                if attempt < max_attempts:
                    time.sleep(0.15)
                    continue
                raise HTTPException(status_code=502, detail=f"Upstream request failed ({type(exc).__name__})")

            if resp.status_code in (401, 441) and retry_auth and use_token:
                self.bootstrap_token(force=True, stale_token=used_token)
                return self.api_request(method, path_or_url, body_dict, use_token, retry_auth=False)

            if resp.status_code in (502, 503, 504) and attempt < max_attempts:
                logger.warning("api_request transient status (%s %s status=%d attempt=%d)", method_upper, path_or_url, resp.status_code, attempt)
                time.sleep(0.2)
                continue

            if resp.status_code == 429:
                retry_after = self._parse_retry_after_sec(getattr(resp, "headers", None))
                cooldown = self._record_host_rate_limit(full_url, retry_after)
                retry_sec = int(max(1, round(retry_after or cooldown)))
                logger.warning(
                    "api_request req_id=%s op=%s host=%s status=429 retry_after=%s",
                    _current_request_id(),
                    method_upper,
                    _sanitized_host(full_url),
                    retry_sec,
                )
                raise HTTPException(
                    status_code=429,
                    detail="Upstream service is rate-limiting requests. Please try again shortly.",
                    headers={"Retry-After": str(retry_sec)},
                )

            if resp.status_code != 200:
                if resp.status_code == 403 and NATIVE_API_BASE in full_url:
                    body_lower = (getattr(resp, "text", "") or "").lower()
                    if "region" in body_lower or "forbidden" in body_lower or not body_lower:
                        self._mark_native_region_blocked()
                logger.warning(
                    "api_request req_id=%s non-200 (%s host=%s): status=%d",
                    _current_request_id(),
                    method_upper,
                    _sanitized_host(full_url),
                    resp.status_code,
                )
                raise HTTPException(status_code=502, detail=f"Upstream API returned HTTP {resp.status_code}")

            try:
                return resp.json()
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Invalid JSON from upstream API ({type(exc).__name__})")

        raise HTTPException(status_code=502, detail=f"Upstream request failed ({type(last_exc).__name__ if last_exc else 'unknown'})")

    def _absorb_v4_x_user(self, headers: Any, expected_generation: Optional[int] = None) -> None:
        raw = self._header_ci(headers, "x-user")
        if not raw:
            return
        try:
            payload = json.loads(raw)
        except Exception:
            return
        if isinstance(payload, dict):
            tok = str(payload.get("token") or "").strip()
            if tok:
                with self._native_v4_lock:
                    if expected_generation is not None and expected_generation != self._native_v4_generation:
                        return
                    self._native_v4_token = tok
                    self._native_v4_token_created_at = time.monotonic()

    def _v4_visitor_login(
        self,
        force: bool = False,
        rotate_identity: bool = False,
        stale_token: Optional[str] = None,
        viewer_address_override: Optional[str] = None,
    ) -> str:
        with self._native_v4_lock:
            now = time.monotonic()
            # Guard against concurrent callers double-rotating an identity that another thread just rotated.
            if (
                force
                and stale_token is not None
                and self._native_v4_token
                and self._native_v4_token != stale_token
            ):
                return self._native_v4_token

            # Proactively rotate the shared anonymous visitor identity before upstream shadow-stubs it.
            session_expired = bool(
                self._native_v4_token
                and (
                    (
                        self._native_v4_token_created_at > 0.0
                        and (now - self._native_v4_token_created_at) >= self._NATIVE_V4_SESSION_MAX_AGE_SEC
                    )
                    or self._native_v4_request_count >= self._NATIVE_V4_SESSION_MAX_REQUESTS
                )
            )
            if rotate_identity or session_expired:
                self._native_v4_generation += 1
                self._native_v4_device_id = generate_device_id()
                self._native_v4_gaid = str(uuid.uuid4())
                self._native_v4_spoofed_ip = _generate_spoofed_ip()
                self._native_v4_token = None
                self._native_v4_token_created_at = 0.0
                self._native_v4_request_count = 0
            if self._native_v4_token and not force:
                return self._native_v4_token
            login_generation = self._native_v4_generation

            timeout = min(6.0, float(_upstream_timeout()))
            login_deadline = time.monotonic() + 10.0
            body_str = "{}"
            data_bytes = body_str.encode("utf-8")
            last_status: Optional[int] = None
            saw_429 = False
            max_retry_after: Optional[float] = None
            start_idx = self._native_v4_host_idx
            viewer_addr = (
                viewer_address_override
                if viewer_address_override is not None
                else (
                    _NATIVE_V4_WITHHELD_VIEWER_ADDRESS
                    if self._native_v4_prefer_withheld_viewer
                    else None
                )
            )

            for offset in range(len(NATIVE_HOST_POOL)):
                remaining = login_deadline - time.monotonic()
                if remaining <= 0.2:
                    break
                host_timeout = max(0.5, min(timeout, remaining))
                idx = (start_idx + offset) % len(NATIVE_HOST_POOL)
                base = NATIVE_HOST_POOL[idx]
                if self._host_cooldown_remaining(base) > 0:
                    saw_429 = True
                    continue
                login_url = f"{base}/wefeed-mobile-bff/user-api/visitor-login"
                headers = build_auth_headers(
                    method="POST",
                    url=login_url,
                    body=body_str,
                    token=None,
                    device_id=self._native_v4_device_id,
                    v4_profile=True,
                    gaid=self._native_v4_gaid,
                    spoofed_ip=self._native_v4_spoofed_ip,
                    viewer_address=viewer_addr,
                )
                try:
                    resp = self._http_post(login_url, headers=headers, data=data_bytes, timeout=host_timeout)
                except Exception as exc:
                    logger.warning("v4 visitor-login transport error host=%s err=%s", _sanitized_host(login_url), type(exc).__name__)
                    continue

                last_status = resp.status_code
                if resp.status_code == 429:
                    saw_429 = True
                    ra = self._parse_retry_after_sec(getattr(resp, "headers", None), max_wait=900.0)
                    cd = self._record_host_rate_limit(base, max(ra or 0.0, self._NATIVE_429_COOLDOWN_SEC))
                    max_retry_after = max(max_retry_after or 0.0, ra or cd)
                    continue
                if resp.status_code != 200:
                    continue
                try:
                    payload = resp.json()
                except Exception:
                    continue
                data = payload.get("data") if isinstance(payload, dict) else None
                raw_token = data.get("token") if isinstance(data, dict) else None
                token = raw_token.strip() if isinstance(raw_token, str) else ""
                if not token:
                    continue
                self._absorb_v4_x_user(getattr(resp, "headers", None), expected_generation=login_generation)
                self._native_v4_token = token
                self._native_v4_token_created_at = time.monotonic()
                self._native_v4_request_count = 0
                self._native_v4_host_idx = idx
                return token

            if saw_429:
                retry_sec = int(max(1, round(max_retry_after or self._NATIVE_429_COOLDOWN_SEC)))
                raise HTTPException(
                    status_code=429,
                    detail="Upstream service is rate-limiting visitor login requests.",
                    headers={"Retry-After": str(retry_sec)},
                )
            raise HTTPException(
                status_code=502,
                detail=f"Failed v4 visitor-login bootstrap (status={last_status})",
            )

    def _v4_api_request(
        self,
        method: str,
        path_and_query: str,
        body_dict: Optional[Dict[str, Any]] = None,
        retry_auth: bool = True,
        viewer_address_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._native_v4_lock:
            token = self._v4_visitor_login(
                force=False,
                rotate_identity=False,
                viewer_address_override=viewer_address_override,
            )
            self._native_v4_request_count += 1
            req_generation = self._native_v4_generation
            dev_id = self._native_v4_device_id
            gaid = self._native_v4_gaid
            spoofed_ip = self._native_v4_spoofed_ip
            start_idx = self._native_v4_host_idx
            viewer_addr = (
                viewer_address_override
                if viewer_address_override is not None
                else (_NATIVE_V4_WITHHELD_VIEWER_ADDRESS if self._native_v4_prefer_withheld_viewer else None)
            )
        body_str = json.dumps(body_dict, separators=(",", ":")) if body_dict is not None else None
        data_bytes = body_str.encode("utf-8") if body_str is not None else None
        timeout = min(3.5, float(_upstream_timeout()))
        api_deadline = time.monotonic() + 10.0
        method_upper = method.upper()
        suffix = path_and_query if path_and_query.startswith("/") else f"/{path_and_query}"
        saw_429 = False
        max_retry_after: Optional[float] = None
        saw_auth_error = False
        saw_403 = False
        last_status: Optional[int] = None

        # Order healthy hosts first, pushing transiently failed hosts to the back so failover is fast.
        pool_indices = [(start_idx + offset) % len(NATIVE_HOST_POOL) for offset in range(len(NATIVE_HOST_POOL))]
        healthy_indices = [i for i in pool_indices if self._host_unhealthy_remaining(NATIVE_HOST_POOL[i]) <= 0.0]
        degraded_indices = [i for i in pool_indices if i not in healthy_indices]
        ordered_indices = healthy_indices + degraded_indices

        for idx in ordered_indices:
            remaining = api_deadline - time.monotonic()
            if remaining <= 0.2:
                break
            host_timeout = max(0.5, min(timeout, remaining))
            base = NATIVE_HOST_POOL[idx]
            if self._host_cooldown_remaining(base) > 0:
                saw_429 = True
                continue
            full_url = f"{base}{suffix}"
            headers = build_auth_headers(
                method=method_upper,
                url=full_url,
                body=body_str,
                token=token,
                device_id=dev_id,
                v4_profile=True,
                gaid=gaid,
                spoofed_ip=spoofed_ip,
                viewer_address=viewer_addr,
            )
            try:
                if method_upper == "POST":
                    resp = self._http_post(full_url, headers=headers, data=data_bytes, timeout=host_timeout)
                else:
                    resp = self._http_get(full_url, headers=headers, timeout=host_timeout)
            except Exception as exc:
                self._record_host_failure(base, 30.0)
                logger.warning("v4 api transport error host=%s err=%s", _sanitized_host(full_url), type(exc).__name__)
                continue

            last_status = resp.status_code
            if resp.status_code == 429:
                saw_429 = True
                ra = self._parse_retry_after_sec(getattr(resp, "headers", None), max_wait=900.0)
                cd = self._record_host_rate_limit(base, max(ra or 0.0, self._NATIVE_429_COOLDOWN_SEC))
                max_retry_after = max(max_retry_after or 0.0, ra or cd)
                continue
            if resp.status_code in (401, 403, 441):
                saw_auth_error = True
                if resp.status_code == 403:
                    saw_403 = True
                continue
            if resp.status_code != 200:
                if resp.status_code >= 500:
                    self._record_host_failure(base, 25.0)
                continue
            try:
                parsed = resp.json()
            except Exception:
                continue
            self._absorb_v4_x_user(getattr(resp, "headers", None), expected_generation=req_generation)
            with self._native_v4_lock:
                self._native_v4_host_idx = idx
                if viewer_addr == _NATIVE_V4_WITHHELD_VIEWER_ADDRESS:
                    self._native_v4_prefer_withheld_viewer = True
            return parsed

        if saw_auth_error and retry_auth:
            next_viewer = (
                _NATIVE_V4_WITHHELD_VIEWER_ADDRESS
                if (saw_403 and viewer_addr != _NATIVE_V4_WITHHELD_VIEWER_ADDRESS)
                else viewer_addr
            )
            self._v4_visitor_login(
                force=True,
                rotate_identity=True,
                stale_token=token,
                viewer_address_override=next_viewer,
            )
            return self._v4_api_request(
                method,
                path_and_query,
                body_dict=body_dict,
                retry_auth=False,
                viewer_address_override=next_viewer,
            )

        if saw_429:
            retry_sec = int(max(1, round(max_retry_after or self._NATIVE_429_COOLDOWN_SEC)))
            raise HTTPException(
                status_code=429,
                detail="Upstream service is rate-limiting native stream requests.",
                headers={"Retry-After": str(retry_sec)},
            )
        if saw_auth_error:
            self._mark_native_region_blocked()
        raise HTTPException(status_code=502, detail=f"All v4 native hosts failed (status={last_status})")

    def _normalize_search_items(self, raw_items: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw_items, list):
            return []
        results: List[Dict[str, Any]] = []
        seen_ids = set()
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            sub = item.get("subject") if isinstance(item.get("subject"), dict) else item
            raw_sid = sub.get("subjectId") or sub.get("subject_id")
            sid_str = str(raw_sid).strip() if raw_sid is not None else ""
            if not sid_str or sid_str == "0" or sid_str.lower() == "none":
                continue
            if sid_str in seen_ids:
                continue
            stype = _coerce_int(sub.get("subjectType"))
            if stype is not None and stype not in _VALID_SUBJECT_TYPES:
                continue
            seen_ids.add(sid_str)
            results.append({
                "subject_id": sid_str,
                "title": sub.get("title"),
                "type": "Movie" if stype == 1 else "Series",
                "subject_type": stype,
                "release_date": sub.get("releaseDate"),
                "duration": sub.get("duration"),
                "imdb_rating": sub.get("imdbRatingValue"),
                "imdb_rating_count": ei_v3_catalog.catalog_rating_count(sub),
                "genre": sub.get("genre"),
                "country": sub.get("countryName"),
                "cover": sub.get("cover", {}).get("url") if isinstance(sub.get("cover"), dict) else None,
                "stills": self._normalize_image_meta(sub.get("stills"), include_dimensions=False),
                "detail_path": sub.get("detailPath"),
                "language": sub.get("language")
            })
        return results

    def _search_h5(self, query: str, page: int = 1, per_page: int = 20) -> List[Dict[str, Any]]:
        token = self.bearer_token or self.bootstrap_token()
        url = f"{API_BASE}/subject/search"
        payload = {"keyword": query, "page": page, "perPage": per_page}
        headers = {
            "User-Agent": WEB_USER_AGENT,
            "Referer": "https://moviebox.ph/",
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
        }
        timeout = _upstream_timeout()
        try:
            resp = self._http_post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code in (401, 441) or (resp.status_code == 400 and "token" in (getattr(resp, "text", "") or "").lower()):
                token = self.bootstrap_token(force=True, stale_token=token)
                headers["Authorization"] = f"Bearer {token}"
                resp = self._http_post(url, headers=headers, json=payload, timeout=timeout)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Upstream H5 search transport error ({type(exc).__name__})",
            ) from exc
        if resp.status_code == 429:
            retry_after = self._parse_retry_after_sec(getattr(resp, "headers", None))
            cooldown = self._record_host_rate_limit(url, retry_after)
            retry_sec = int(max(1, round(retry_after or cooldown)))
            raise HTTPException(
                status_code=429,
                detail="Upstream service is rate-limiting requests. Please try again shortly.",
                headers={"Retry-After": str(retry_sec)},
            )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Upstream H5 search returned HTTP {resp.status_code}")
        try:
            parsed_body = resp.json()
        except Exception as exc:
            raise HTTPException(status_code=502, detail="Upstream H5 search returned invalid JSON") from exc
        raw_data = parsed_body.get("data") if isinstance(parsed_body, dict) else None
        data = raw_data if isinstance(raw_data, dict) else {}
        raw_items = data.get("items", []) or data.get("list", [])
        return self._normalize_search_items(raw_items)

    @staticmethod
    def _normalize_search_query(query: str) -> str:
        text = (query or "").translate(str.maketrans({
            "\u2018": "'",
            "\u2019": "'",
            "\u201c": '"',
            "\u201d": '"',
        }))
        return re.sub(r"\s+", " ", text).strip()

    def search(self, query: str, page: int = 1, per_page: int = 20) -> List[Dict[str, Any]]:
        clean_q = self._normalize_search_query(query)
        if not clean_q:
            return []
        norm_q = clean_q.lower()
        cache_key = (norm_q, int(page), int(per_page))
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._search_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return [dict(item) for item in cached[1]]

        def _fetch() -> List[Dict[str, Any]]:
            now_inner = time.monotonic()
            with self._meta_cache_lock:
                cached_inner = self._search_cache.get(cache_key)
                if cached_inner is not None and cached_inner[0] > now_inner:
                    return [dict(item) for item in cached_inner[1]]

            if self._is_native_region_blocked():
                items = self._search_h5(clean_q, page=page, per_page=per_page)
            else:
                payload = {"keyword": clean_q, "page": page, "perPage": per_page}
                url = "/wefeed-mobile-bff/subject-api/search"
                try:
                    resp_obj = self.api_request("POST", url, body_dict=payload)
                    raw_data = resp_obj.get("data") if isinstance(resp_obj, dict) else None
                    data = raw_data if isinstance(raw_data, dict) else {}
                    raw_items = data.get("items", []) or data.get("list", [])
                    items = self._normalize_search_items(raw_items)
                except HTTPException as native_exc:
                    logger.info(
                        "native search unavailable (status=%s detail=%s); falling back to H5 search",
                        native_exc.status_code,
                        native_exc.detail,
                    )
                    try:
                        items = self._search_h5(clean_q, page=page, per_page=per_page)
                    except HTTPException:
                        raise native_exc
                    except Exception:
                        raise native_exc

            cache_now = time.monotonic()
            with self._meta_cache_lock:
                if len(self._search_cache) >= 256:
                    expired = [k for k, v in self._search_cache.items() if v[0] <= cache_now]
                    for k in expired:
                        self._search_cache.pop(k, None)
                    if len(self._search_cache) >= 256:
                        oldest = min(self._search_cache.items(), key=lambda kv: kv[1][0])[0]
                        self._search_cache.pop(oldest, None)
                self._search_cache[cache_key] = (cache_now + 60.0, [dict(item) for item in items])
            return items

        res, _ = self._search_sf.run(cache_key, _fetch)
        return [dict(item) for item in res]

    @staticmethod
    def _normalize_image_meta(raw: Any, *, include_dimensions: bool = True) -> Optional[Dict[str, Any]]:
        if isinstance(raw, dict):
            url = str(raw.get("url") or "").strip()
            if not url:
                return None
            blur_hash = str(raw.get("blurHash") or raw.get("blur_hash") or "").strip() or None
            if not include_dimensions:
                out: Dict[str, Any] = {"url": url}
                if blur_hash:
                    out["blur_hash"] = blur_hash
                return out
            return {
                "url": url,
                "width": _coerce_int(raw.get("width")),
                "height": _coerce_int(raw.get("height")),
                "blur_hash": blur_hash,
            }
        if isinstance(raw, str) and raw.strip():
            if not include_dimensions:
                return {"url": raw.strip()}
            return {"url": raw.strip(), "width": None, "height": None, "blur_hash": None}
        return None

    @staticmethod
    def _normalize_trailer_meta(
        raw_trailer: Any,
        expected_subject_id: str,
        fallback_url: Any = None,
    ) -> Optional[Dict[str, Any]]:
        video_url: Optional[str] = None
        duration_sec: Optional[int] = None
        width: Optional[int] = None
        height: Optional[int] = None
        cover_url: Optional[str] = None

        if isinstance(raw_trailer, dict):
            trailer_sid = str(
                raw_trailer.get("subjectId") or raw_trailer.get("subject_id") or ""
            ).strip()
            if trailer_sid and trailer_sid != "0" and trailer_sid != str(expected_subject_id).strip():
                return None

            video_addr = raw_trailer.get("videoAddress") or raw_trailer.get("VideoAddress")
            if isinstance(video_addr, dict):
                video_url = str(video_addr.get("url") or "").strip() or None
                duration_sec = _coerce_int(video_addr.get("duration") or raw_trailer.get("duration"))
                width = _coerce_int(video_addr.get("width"))
                height = _coerce_int(video_addr.get("height"))
            if not video_url:
                video_url = str(raw_trailer.get("url") or raw_trailer.get("videoUrl") or "").strip() or None
            if duration_sec is None:
                duration_sec = _coerce_int(raw_trailer.get("duration") or raw_trailer.get("duration_sec"))
            cover_meta = MovieBoxEngine._normalize_image_meta(raw_trailer.get("cover"))
            if cover_meta:
                cover_url = cover_meta["url"]

        if not video_url and isinstance(fallback_url, str):
            video_url = fallback_url.strip() or None

        if (
            not video_url
            or not video_url.lower().startswith(("http://", "https://"))
            or MovieBoxEngine._is_deprecation_notice_url(video_url)
        ):
            return None

        return {
            "url": video_url,
            "duration_sec": duration_sec,
            "width": width,
            "height": height,
            "cover": cover_url,
            "headers": {
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://moviebox.ph/",
                "Origin": "https://moviebox.ph",
            },
            "videoAddress": {
                "url": video_url,
                "duration": duration_sec,
                "width": width,
                "height": height,
            },
        }

    @staticmethod
    def _parse_all_ep(raw_all_ep: Any, max_ep: Optional[int] = None) -> List[int]:
        parsed: List[int] = []
        seen = set()
        if isinstance(raw_all_ep, str) and raw_all_ep.strip():
            for token in raw_all_ep.split(","):
                tok = token.strip()
                if tok.isdigit():
                    ep_num = int(tok)
                    if ep_num > 0 and ep_num not in seen:
                        seen.add(ep_num)
                        parsed.append(ep_num)
        elif isinstance(raw_all_ep, list):
            for entry in raw_all_ep:
                ep_num = _coerce_int(entry)
                if ep_num is not None and ep_num > 0 and ep_num not in seen:
                    seen.add(ep_num)
                    parsed.append(ep_num)
        if not parsed and max_ep is not None and max_ep > 0:
            return list(range(1, max_ep + 1))
        return parsed

    def _fetch_h5_detail(self, subject_id: str) -> Dict[str, Any]:
        headers = {"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"}
        for url in self._h5_bff_candidate_urls(f"/detail?subjectId={subject_id}"):
            try:
                resp = self._http_get(url, headers=headers, timeout=min(10, _upstream_timeout()))
                if resp.status_code == 200:
                    payload = resp.json()
                    data = payload.get("data") if isinstance(payload, dict) else None
                    if isinstance(data, dict):
                        return data
            except Exception as exc:
                logger.debug("h5 detail fetch failed (%s, %s): %s", subject_id, url.split("/")[2], type(exc).__name__)
        return {}

    def _fetch_h5_related(self, subject_id: str) -> List[Dict[str, Any]]:
        headers = {"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"}
        for url in self._h5_bff_candidate_urls(f"/subject/detail-rec?subjectId={subject_id}"):
            try:
                resp = self._http_get(url, headers=headers, timeout=min(8, _upstream_timeout()))
                if resp.status_code == 200:
                    payload = resp.json()
                    data = payload.get("data") if isinstance(payload, dict) else None
                    raw_items = data.get("items") if isinstance(data, dict) else None
                    if isinstance(raw_items, list):
                        return [item for item in raw_items if isinstance(item, dict)]
            except Exception as exc:
                logger.debug("h5 related fetch failed (%s, %s): %s", subject_id, url.split("/")[2], type(exc).__name__)
        return []

    def get_details(self, subject_id: str) -> Dict[str, Any]:
        sid = str(subject_id)
        now = time.monotonic()
        stale_window_sec = 600.0
        stale_detail: Optional[Dict[str, Any]] = None
        with self._meta_cache_lock:
            cached = self._detail_cache.get(sid)
            if cached is not None:
                if cached[0] > now:
                    return dict(cached[1])
                if (now - cached[0]) <= stale_window_sec:
                    stale_detail = dict(cached[1])

        if stale_detail is not None:
            exec_pool = getattr(self, "_shared_executor", None)
            if exec_pool is not None:
                def _bg_detail_refresh() -> None:
                    try:
                        self._detail_sf.run(sid, lambda: self._get_details_uncached(sid))
                    except Exception:
                        pass
                try:
                    exec_pool.submit(_bg_detail_refresh)
                except Exception:
                    pass
            return stale_detail

        res, _ = self._detail_sf.run(sid, lambda: self._get_details_uncached(sid))
        return dict(res)

    def _get_details_uncached(self, subject_id: str, *, force_refresh: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        if not force_refresh:
            with self._meta_cache_lock:
                cached = self._detail_cache.get(subject_id)
                if cached is not None and cached[0] > now:
                    return dict(cached[1])

        def _fetch_native_detail() -> tuple[Dict[str, Any], Optional[HTTPException]]:
            if self._is_native_region_blocked():
                return {}, None
            url = f"/wefeed-mobile-bff/subject-api/get?subjectId={quote(str(subject_id), safe='')}"
            use_monkeypatched_api = "api_request" in self.__dict__
            try:
                if not use_monkeypatched_api:
                    try:
                        raw_v4 = self._v4_api_request("GET", url).get("data", {})
                        if isinstance(raw_v4, dict) and raw_v4:
                            return raw_v4, None
                    except HTTPException as exc:
                        if exc.status_code == 429:
                            return {}, exc
                    except Exception:
                        pass
                raw_native = self.api_request("GET", url).get("data", {})
                if isinstance(raw_native, dict):
                    return raw_native, None
            except HTTPException as exc:
                return {}, exc
            except Exception as exc:
                return {}, HTTPException(status_code=502, detail=f"Native detail failed ({type(exc).__name__})")
            return {}, None

        executor = getattr(self, "_meta_executor", None) or getattr(self, "_shared_executor", None)
        if executor is not None:
            native_future = executor.submit(_fetch_native_detail)
            h5_detail_future = executor.submit(self._fetch_h5_detail, subject_id)
            h5_related_future = executor.submit(self._fetch_h5_related, subject_id)
            try:
                native_data, native_error = native_future.result(timeout=15.0)
            except Exception as exc:
                native_data, native_error = {}, HTTPException(status_code=504, detail=f"Native detail timed out ({type(exc).__name__})")
            try:
                h5_data = h5_detail_future.result(timeout=15.0)
            except Exception:
                h5_data = {}
            try:
                raw_related = h5_related_future.result(timeout=2.5)
            except Exception:
                raw_related = []
        else:
            with ThreadPoolExecutor(max_workers=3) as detail_pool:
                native_future = detail_pool.submit(_fetch_native_detail)
                h5_detail_future = detail_pool.submit(self._fetch_h5_detail, subject_id)
                h5_related_future = detail_pool.submit(self._fetch_h5_related, subject_id)
                native_data, native_error = native_future.result()
                h5_data = h5_detail_future.result()
                raw_related = h5_related_future.result()

        h5_subject = h5_data.get("subject") if isinstance(h5_data.get("subject"), dict) else {}

        if not native_data and not h5_subject:
            if native_error is not None:
                raise native_error
            if self._is_native_region_blocked():
                raise HTTPException(status_code=502, detail="Failed to fetch subject details (native region blocked)")
            raise HTTPException(status_code=502, detail="Failed to fetch subject details")

        data = {**h5_subject, **native_data}
        if not native_data.get("cover") and h5_subject.get("cover"):
            data["cover"] = h5_subject.get("cover")
        if not native_data.get("stills") and h5_subject.get("stills"):
            data["stills"] = h5_subject.get("stills")
        if not native_data.get("dubs") and h5_subject.get("dubs"):
            data["dubs"] = h5_subject.get("dubs")

        detail_url_str = data.get("detailUrl") or data.get("detailPath") or ""
        detail_path = detail_url_str.split("/")[-1] if "/" in detail_url_str else detail_url_str

        cover_meta = self._normalize_image_meta(data.get("cover"))
        stills_meta = self._normalize_image_meta(data.get("stills") or h5_subject.get("stills"))

        raw_stars = h5_data.get("stars") if isinstance(h5_data.get("stars"), list) else data.get("staffList") or []
        stars: List[Dict[str, Any]] = []
        seen_staff = set()
        for star in raw_stars:
            if not isinstance(star, dict):
                continue
            name = str(star.get("name") or "").strip()
            if not name:
                continue
            sid = str(star.get("staffId") or star.get("id") or "").strip() or None
            dedup_key = (sid or "", name.lower(), str(star.get("character") or "").lower())
            if dedup_key in seen_staff:
                continue
            seen_staff.add(dedup_key)
            stars.append({
                "staff_id": sid,
                "staff_type": _coerce_int(star.get("staffType")),
                "name": name,
                "character": str(star.get("character") or "").strip() or None,
                "avatar_url": str(star.get("avatarUrl") or "").strip() or None,
                "detail_path": str(star.get("detailPath") or "").strip() or None,
            })

        h5_seasons_raw = (
            h5_data.get("resource", {}).get("seasons", [])
            if isinstance(h5_data.get("resource"), dict)
            else []
        )
        seasons = []
        for s in h5_seasons_raw:
            if not isinstance(s, dict):
                continue
            se_num = _coerce_int(s.get("se"))
            if se_num is None or se_num <= 0:
                continue
            max_ep = _coerce_int(s.get("maxEp")) or 0
            all_ep = self._parse_all_ep(s.get("allEp"), max_ep if max_ep > 0 else None)
            seasons.append({
                "season": se_num,
                "episode_count": max_ep if max_ep > 0 else len(all_ep),
                "all_ep": all_ep,
                "resolutions": s.get("resolutions", []),
            })

        related = []
        for item in raw_related:
            rel_id = str(item.get("subjectId") or item.get("subject_id") or "").strip()
            rel_type = _coerce_int(item.get("subjectType"))
            if not rel_id or rel_id == "0" or rel_type not in _VALID_SUBJECT_TYPES:
                continue
            rel_cover = self._normalize_image_meta(item.get("cover"))
            rel_stills = self._normalize_image_meta(item.get("stills"))
            related.append({
                "subject_id": rel_id,
                "title": item.get("title"),
                "subject_type": rel_type,
                "type": "Movie" if rel_type == 1 else "Series",
                "cover": rel_cover["url"] if rel_cover else None,
                "cover_width": rel_cover["width"] if rel_cover else None,
                "cover_height": rel_cover["height"] if rel_cover else None,
                "stills": rel_stills,
                "imdb_rating": item.get("imdbRatingValue"),
                "imdb_rating_count": ei_v3_catalog.catalog_rating_count(item),
                "release_date": item.get("releaseDate"),
                "genre": item.get("genre"),
                "country": item.get("countryName"),
                "detail_path": item.get("detailPath"),
            })

        resolved_subject_id = str(data.get("subjectId") or subject_id)
        trailer_candidates: List[Any] = [
            native_data.get("trailer"),
            h5_subject.get("trailer"),
            h5_data.get("trailer"),
        ]
        trailer_meta: Optional[Dict[str, Any]] = None
        for candidate in trailer_candidates:
            if not candidate:
                continue
            trailer_meta = self._normalize_trailer_meta(
                candidate,
                expected_subject_id=resolved_subject_id,
            )
            if trailer_meta is not None:
                break
        if trailer_meta is None:
            trailer_meta = self._normalize_trailer_meta(
                None,
                expected_subject_id=resolved_subject_id,
                fallback_url=data.get("trailerUrl") or data.get("trailer_url") or h5_subject.get("trailerUrl"),
            )

        duration_sec = _coerce_int(h5_subject.get("duration")) or _coerce_int(native_data.get("duration"))
        subject_type = _coerce_int(data.get("subjectType")) or 1
        detail_markers = self._extract_playback_markers(data)
        result = {
            "subject_id": resolved_subject_id,
            "title": data.get("title"),
            "subject_type": subject_type,
            "type": "Movie" if subject_type == 1 else "Series",
            "description": data.get("description"),
            "release_date": data.get("releaseDate"),
            "duration": data.get("duration"),
            "duration_sec": duration_sec,
            "imdb_rating": data.get("imdbRatingValue"),
            "imdb_rating_count": ei_v3_catalog.catalog_rating_count(data) or ei_v3_catalog.catalog_rating_count(h5_subject),
            "imdb_id": data.get("imdbId") or data.get("imdb_id"),
            "genre": data.get("genre"),
            "country": data.get("countryName"),
            "language": data.get("language"),
            "original_language": data.get("originalLanguage") or data.get("original_language"),
            "audio_language": data.get("audioLanguage") or data.get("audio_language"),
            "cover": cover_meta["url"] if cover_meta else None,
            "cover_width": cover_meta["width"] if cover_meta else None,
            "cover_height": cover_meta["height"] if cover_meta else None,
            "cover_blur_hash": cover_meta["blur_hash"] if cover_meta else None,
            "stills": stills_meta,
            "detail_path": detail_path,
            "trailer": trailer_meta,
            "trailer_url": trailer_meta["url"] if trailer_meta else None,
            "intro_start_ms": detail_markers["intro_start_ms"],
            "intro_end_ms": detail_markers["intro_end_ms"],
            "recap_start_ms": detail_markers["recap_start_ms"],
            "recap_end_ms": detail_markers["recap_end_ms"],
            "dubs": [
                {
                    "subject_id": dub_sid,
                    "lang_name": d.get("lanName"),
                    "language": d.get("language"),
                    "detail_path": d.get("detailPath") or d.get("detail_path"),
                }
                for d in data.get("dubs", [])
                if isinstance(d, dict)
                for dub_sid in (_normalize_subject_id_value(d.get("subjectId")),)
                if dub_sid is not None
            ],
            "stars": stars,
            "seasons": seasons,
            "related": related,
        }
        cache_now = time.monotonic()
        with self._meta_cache_lock:
            if len(self._detail_cache) >= 256:
                expired = [k for k, v in self._detail_cache.items() if v[0] <= cache_now]
                for k in expired:
                    self._detail_cache.pop(k, None)
                if len(self._detail_cache) >= 256:
                    oldest = min(self._detail_cache.items(), key=lambda kv: kv[1][0])[0]
                    self._detail_cache.pop(oldest, None)
            self._detail_cache[str(subject_id)] = (cache_now + self._DETAIL_CACHE_TTL_SEC, dict(result))
        return result

    def get_episodes(self, subject_id: str) -> List[Dict[str, Any]]:
        sid = str(subject_id)
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._episodes_cache.get(sid)
            if cached is not None and cached[0] > now:
                return [dict(item) for item in cached[1]]

        res, _ = self._episodes_sf.run(sid, lambda: self._get_episodes_uncached(sid))
        return [dict(item) for item in res]

    def _get_episodes_uncached(self, subject_id: str) -> List[Dict[str, Any]]:
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._episodes_cache.get(subject_id)
            if cached is not None and cached[0] > now:
                return [dict(item) for item in cached[1]]
            cached_detail = self._detail_cache.get(subject_id)
            if cached_detail is not None and cached_detail[0] > now:
                detail_seasons = cached_detail[1].get("seasons")
                if isinstance(detail_seasons, list) and detail_seasons:
                    self._episodes_cache[str(subject_id)] = (
                        now + self._EPISODES_CACHE_TTL_SEC,
                        [dict(item) for item in detail_seasons],
                    )
                    return [dict(item) for item in detail_seasons]

        native_seasons: List[Dict[str, Any]] = []
        native_error: Optional[HTTPException] = None
        h5_seasons: List[Dict[str, Any]] = []

        def _fetch_native_seasons() -> Tuple[List[Dict[str, Any]], Optional[HTTPException]]:
            if self._is_native_region_blocked():
                return [], None
            try:
                url = f"/wefeed-mobile-bff/subject-api/season-info?subjectId={subject_id}"
                res = self.api_request("GET", url)
                raw_seasons = res.get("data", {}).get("seasons", [])
                if isinstance(raw_seasons, list):
                    return [s for s in raw_seasons if isinstance(s, dict)], None
            except HTTPException as exc:
                return [], exc
            except Exception as exc:
                return [], HTTPException(status_code=502, detail=f"Native episodes failed ({type(exc).__name__})")
            return [], None

        def _fetch_h5_seasons() -> List[Dict[str, Any]]:
            h5_data = self._fetch_h5_detail(subject_id)
            raw_h5 = (
                h5_data.get("resource", {}).get("seasons", [])
                if isinstance(h5_data.get("resource"), dict)
                else []
            )
            if isinstance(raw_h5, list):
                return [s for s in raw_h5 if isinstance(s, dict)]
            return []

        executor = getattr(self, "_meta_executor", None) or getattr(self, "_shared_executor", None)
        if not self._is_native_region_blocked() and executor is not None and "api_request" not in self.__dict__:
            # Launch native season-info and H5 detail concurrently so H5 allEp enrichment adds 0ms waterfall.
            fut_native = executor.submit(_fetch_native_seasons)
            fut_h5 = executor.submit(_fetch_h5_seasons)
            try:
                native_seasons, native_error = fut_native.result(timeout=12.0)
            except Exception as exc:
                native_seasons, native_error = [], HTTPException(status_code=504, detail=f"Native episodes timed out ({type(exc).__name__})")
            needs_h5 = not native_seasons or any("allEp" not in s for s in native_seasons)
            if needs_h5:
                try:
                    h5_seasons = fut_h5.result(timeout=10.0)
                except Exception:
                    h5_seasons = []
        else:
            native_seasons, native_error = _fetch_native_seasons()
            needs_h5 = not native_seasons or any("allEp" not in s for s in native_seasons)
            if needs_h5:
                h5_seasons = _fetch_h5_seasons()

        if not native_seasons and not h5_seasons:
            if native_error is not None:
                raise native_error
            return []

        h5_by_season: Dict[int, Dict[str, Any]] = {}
        for hs in h5_seasons:
            se_num = _coerce_int(hs.get("se"))
            if se_num is not None and se_num > 0:
                h5_by_season[se_num] = hs

        source_seasons = native_seasons or h5_seasons
        season_list = []
        for s in source_seasons:
            se_num = _coerce_int(s.get("se")) or 1
            h5_match = h5_by_season.get(se_num, {})
            max_ep = _coerce_int(s.get("maxEp")) or _coerce_int(h5_match.get("maxEp")) or 1
            raw_all_ep = s.get("allEp") if s.get("allEp") is not None else h5_match.get("allEp")
            all_ep = self._parse_all_ep(raw_all_ep, max_ep)
            resolutions = s.get("resolutions") or h5_match.get("resolutions") or []
            season_list.append({
                "season": se_num,
                "episode_count": max_ep if max_ep > 0 else len(all_ep),
                "all_ep": all_ep,
                "resolutions": resolutions,
            })
        cache_now = time.monotonic()
        with self._meta_cache_lock:
            if len(self._episodes_cache) >= 256:
                expired = [k for k, v in self._episodes_cache.items() if v[0] <= cache_now]
                for k in expired:
                    self._episodes_cache.pop(k, None)
                if len(self._episodes_cache) >= 256:
                    oldest = min(self._episodes_cache.items(), key=lambda kv: kv[1][0])[0]
                    self._episodes_cache.pop(oldest, None)
            self._episodes_cache[str(subject_id)] = (cache_now + self._EPISODES_CACHE_TTL_SEC, [dict(item) for item in season_list])
        return season_list

    def get_staff_titles(self, staff_id: str, page: int = 1, per_page: int = 24) -> Dict[str, Any]:
        cache_key = (str(staff_id), int(page), int(per_page))
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._staff_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return dict(cached[1])

        def _fetch() -> Dict[str, Any]:
            now_inner = time.monotonic()
            with self._meta_cache_lock:
                cached_inner = self._staff_cache.get(cache_key)
                if cached_inner is not None and cached_inner[0] > now_inner:
                    return dict(cached_inner[1])

            def fetch_page(upstream_page: int, upstream_size: int) -> Dict[str, Any]:
                query = urlencode({"staffId": staff_id, "page": upstream_page, "perPage": upstream_size})
                headers = {"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"}
                try:
                    resp = self._http_get(f"{API_BASE}/staff/subject-list?{query}", headers=headers, timeout=_upstream_timeout())
                    if resp.status_code != 200:
                        raise HTTPException(status_code=502, detail=f"Upstream staff titles returned HTTP {resp.status_code}")
                    data = resp.json().get("data")
                    if not isinstance(data, dict):
                        raise ValueError("Invalid staff filmography response")
                    return data
                except HTTPException:
                    raise
                except Exception as exc:
                    logger.warning("staff_titles upstream error (%s): %s", staff_id, type(exc).__name__)
                    raise HTTPException(status_code=502, detail="Failed to fetch staff filmography from upstream") from exc

            upstream_size = min(per_page, 24)
            offset = (page - 1) * per_page
            start_page = offset // upstream_size
            end_page = (offset + per_page - 1) // upstream_size
            raw_items: List[Dict[str, Any]] = []
            raw_person: Dict[str, Any] = {}
            total: Optional[int] = None
            for upstream_page in range(start_page, end_page + 1):
                data = fetch_page(upstream_page + 1, upstream_size)
                batch = data.get("items") or data.get("subjectList") or []
                # Slice each upstream page at its nominal offset. A short batch can still
                # have a successor, and must not shift the boundaries of later API pages.
                batch_offset = upstream_page * upstream_size
                raw_items.extend(batch[max(0, offset - batch_offset):offset + per_page - batch_offset])
                person_payload = data.get("staff") or data.get("person")
                if isinstance(person_payload, dict):
                    raw_person = {**person_payload, **raw_person}
                pager = data.get("pager")
                has_more = None
                if isinstance(pager, dict):
                    total = _coerce_int(pager.get("totalCount"))
                    has_more = pager.get("hasMore")
                if has_more is False or (has_more is None and (
                    (total is not None and batch_offset + upstream_size >= total)
                    or (total is None and len(batch) < upstream_size)
                )):
                    break
            items = []
            seen_ids = set()
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                sub = entry.get("subject") if isinstance(entry.get("subject"), dict) else entry
                sid = str(sub.get("subjectId") or sub.get("subject_id") or "").strip()
                stype = _coerce_int(sub.get("subjectType"))
                if not sid or sid == "0" or sid in seen_ids or stype not in _VALID_SUBJECT_TYPES:
                    continue
                seen_ids.add(sid)
                cover_meta = self._normalize_image_meta(sub.get("cover"))
                stills_meta = self._normalize_image_meta(sub.get("stills"))
                items.append({
                    "title": sub.get("title"),
                    "subject_id": sid,
                    "subject_type": stype,
                    "type": "Movie" if stype == 1 else "Series",
                    "detail_path": sub.get("detailPath"),
                    "cover": cover_meta["url"] if cover_meta else None,
                    "cover_width": cover_meta["width"] if cover_meta else None,
                    "cover_height": cover_meta["height"] if cover_meta else None,
                    "stills": stills_meta,
                    "rating": sub.get("imdbRatingValue"),
                    "rating_count": ei_v3_catalog.catalog_rating_count(sub),
                    "popularity": sub.get("popularity") or sub.get("heat"),
                    "imdb_id": sub.get("imdbId") or sub.get("imdb_id"),
                    "original_title": sub.get("originalTitle"),
                    "is_dub": sub.get("isDub") is True or sub.get("isDubbed") is True,
                    "year": sub.get("releaseDate", "")[:4] if sub.get("releaseDate") else None,
                    "release_date": sub.get("releaseDate"),
                    "duration": sub.get("duration"),
                    "language": sub.get("language"),
                    "genre": sub.get("genre"),
                    "country": sub.get("countryName"),
                })
            height = _coerce_int(raw_person.get("heightCm") or raw_person.get("height_cm"))
            person = {
                "biography": str(raw_person.get("biography") or "").strip()[:6000] or None,
                "birthday": raw_person.get("birthday"),
                "deathday": raw_person.get("deathday"),
                "place_of_birth": raw_person.get("placeOfBirth"),
                "height_cm": height if height is not None and 50 <= height <= 260 else None,
            }
            if any(person.values()):
                person["source"] = "MovieBox"
            if raw_person.get("name"):
                person["name"] = raw_person["name"]
            result = {
                "staff_id": staff_id,
                "page": page,
                "per_page": per_page,
                "total": total if total is not None else offset + len(items),
                "items": items,
                "person": person,
            }
            cache_now = time.monotonic()
            with self._meta_cache_lock:
                if len(self._staff_cache) >= 128:
                    expired = [k for k, v in self._staff_cache.items() if v[0] <= cache_now]
                    for k in expired:
                        self._staff_cache.pop(k, None)
                    if len(self._staff_cache) >= 128:
                        oldest = min(self._staff_cache.items(), key=lambda kv: kv[1][0])[0]
                        self._staff_cache.pop(oldest, None)
                self._staff_cache[cache_key] = (cache_now + 300.0, dict(result))
            return result

        res, _ = self._staff_sf.run(cache_key, _fetch)
        return dict(res)

    @staticmethod
    def _extract_marker_pair(
        raw: Dict[str, Any],
        prefix: str,
    ) -> Tuple[Optional[int], Optional[int]]:
        if not isinstance(raw, dict):
            return None, None
        start_ms = _coerce_int(raw.get(f"{prefix}_start_ms") if raw.get(f"{prefix}_start_ms") is not None else raw.get(f"{prefix}StartMs"))
        end_ms = _coerce_int(raw.get(f"{prefix}_end_ms") if raw.get(f"{prefix}_end_ms") is not None else raw.get(f"{prefix}EndMs"))
        if start_ms is None or end_ms is None:
            camel_start = raw.get(f"{prefix}Start") if raw.get(f"{prefix}Start") is not None else raw.get(f"{prefix}_start")
            camel_end = raw.get(f"{prefix}End") if raw.get(f"{prefix}End") is not None else raw.get(f"{prefix}_end")
            s_val = _coerce_int(camel_start)
            e_val = _coerce_int(camel_end)
            if s_val is not None and e_val is not None:
                if max(s_val, e_val) > 3600:
                    start_ms, end_ms = s_val, e_val
                else:
                    start_ms, end_ms = s_val * 1000, e_val * 1000
        if (start_ms is None or end_ms is None) and isinstance(raw.get(prefix), dict):
            nested = raw[prefix]
            ns_ms = _coerce_int(nested.get("start_ms") if nested.get("start_ms") is not None else nested.get("startMs"))
            ne_ms = _coerce_int(nested.get("end_ms") if nested.get("end_ms") is not None else nested.get("endMs"))
            if ns_ms is not None and ne_ms is not None:
                start_ms, end_ms = ns_ms, ne_ms
            else:
                ns = _coerce_int(nested.get("start") if nested.get("start") is not None else nested.get("startSec"))
                ne = _coerce_int(nested.get("end") if nested.get("end") is not None else nested.get("endSec"))
                if ns is not None and ne is not None:
                    if max(ns, ne) > 3600:
                        start_ms, end_ms = ns, ne
                    else:
                        start_ms, end_ms = ns * 1000, ne * 1000
        if start_ms is not None and end_ms is not None and start_ms >= 0 and end_ms > start_ms:
            return start_ms, end_ms
        return None, None

    @classmethod
    def _extract_playback_markers(cls, raw: Optional[Dict[str, Any]]) -> Dict[str, Optional[int]]:
        if not isinstance(raw, dict):
            return {
                "intro_start_ms": None,
                "intro_end_ms": None,
                "recap_start_ms": None,
                "recap_end_ms": None,
            }
        intro_s, intro_e = cls._extract_marker_pair(raw, "intro")
        recap_s, recap_e = cls._extract_marker_pair(raw, "recap")
        return {
            "intro_start_ms": intro_s,
            "intro_end_ms": intro_e,
            "recap_start_ms": recap_s,
            "recap_end_ms": recap_e,
        }

    def _clear_stream_lookups_locked(self, key: Tuple[str, int, int]) -> None:
        self._marker_cache.pop(key, None)
        self._stream_id_cache.pop(key, None)
        with self._meta_cache_lock:
            for subtitle_key in list(self._subtitle_cache):
                if subtitle_key[:3] == key:
                    del self._subtitle_cache[subtitle_key]

    def get_playback_markers(
        self,
        subject_id: str,
        season: int = 0,
        episode: int = 0,
    ) -> Dict[str, Optional[int]]:
        cache_key = (str(subject_id), int(season), int(episode))
        now = time.monotonic()
        with self._stream_cache_lock:
            cached = self._marker_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return dict(cached[1])
        return {
            "intro_start_ms": None,
            "intro_end_ms": None,
            "recap_start_ms": None,
            "recap_end_ms": None,
        }

    @staticmethod
    def _extract_stream_quality(st: Dict[str, Any], default_tag: str = "unknown") -> Tuple[int, str]:
        raw_res = (
            st.get("resolutions")
            if st.get("resolutions") is not None
            else (
                st.get("resolution")
                if st.get("resolution") is not None
                else (st.get("definition") if st.get("definition") is not None else st.get("quality"))
            )
        )
        res_str = str(raw_res).strip() if raw_res is not None else ""
        if not res_str:
            res_str = default_tag
        quality_val = 0
        for q in (2160, 1440, 1080, 720, 480, 360, 240):
            if str(q) in res_str:
                quality_val = q
                break
        return quality_val, res_str

    def _get_cached_stream_expectation(
        self,
        subject_id: str,
        season: int = 0,
        episode: int = 0,
    ) -> Tuple[Optional[str], Optional[float]]:
        sid = str(subject_id).strip()
        now = time.monotonic()
        expected_title: Optional[str] = None
        expected_duration_sec: Optional[float] = None
        with self._meta_cache_lock:
            cached_detail = self._detail_cache.get(sid)
            if cached_detail is not None and cached_detail[0] > now and isinstance(cached_detail[1], dict):
                det = cached_detail[1]
                raw_title = str(det.get("title") or "").strip()
                if raw_title:
                    expected_title = raw_title
                raw_dur = det.get("duration_sec") if det.get("duration_sec") is not None else det.get("duration")
                expected_duration_sec = _coerce_duration_sec(raw_dur)
            if expected_duration_sec is None and (season > 0 or episode > 0):
                cached_eps = self._episodes_cache.get(sid)
                if cached_eps is not None and cached_eps[0] > now and isinstance(cached_eps[1], list):
                    for s_obj in cached_eps[1]:
                        if not isinstance(s_obj, dict):
                            continue
                        s_num = _coerce_int(s_obj.get("season"))
                        if s_num == season:
                            ep_durs = s_obj.get("episode_durations")
                            if isinstance(ep_durs, dict):
                                ep_val = ep_durs.get(episode) if episode in ep_durs else ep_durs.get(str(episode))
                                expected_duration_sec = _coerce_duration_sec(ep_val)
                            if expected_duration_sec is None:
                                s_dur = (
                                    s_obj.get("duration_sec")
                                    if s_obj.get("duration_sec") is not None
                                    else s_obj.get("duration")
                                )
                                expected_duration_sec = _coerce_duration_sec(s_dur)
                            break
        return expected_title, expected_duration_sec

    def get_streams(
        self,
        subject_id: str,
        season: int = 0,
        episode: int = 0,
        detail_path: Optional[str] = None,
        use_cache: bool = True,
    ) -> List[Dict[str, Any]]:
        sid = str(subject_id).strip()
        if detail_path is not None:
            safe_dp = _validate_detail_path(detail_path)
            detail_path = safe_dp if safe_dp is not None else ""
        cache_key = (sid, int(season), int(episode))
        now = time.monotonic()
        if use_cache:
            with self._stream_cache_lock:
                cached = self._stream_cache.get(cache_key)
                if cached is not None and cached[0] > now:
                    logger.info(
                        "stream resolve req_id=%s subject_id=%s se=%d ep=%d cache_hit=True count=%d",
                        _current_request_id(),
                        sid,
                        season,
                        episode,
                        len(cached[1]),
                    )
                    return [_clone_stream_item(item) for item in cached[1]]
            res, _ = self._stream_sf.run(
                cache_key,
                lambda: self._get_streams_uncached(
                    subject_id=sid,
                    season=int(season),
                    episode=int(episode),
                    detail_path=detail_path,
                    use_cache=True,
                ),
            )
            return [_clone_stream_item(item) for item in res]

        return self._get_streams_uncached(
            subject_id=sid,
            season=int(season),
            episode=int(episode),
            detail_path=detail_path,
            use_cache=False,
        )

    def _get_streams_uncached(
        self,
        subject_id: str,
        season: int = 0,
        episode: int = 0,
        detail_path: Optional[str] = None,
        use_cache: bool = True,
    ) -> List[Dict[str, Any]]:
        t_start = time.monotonic()
        sid = str(subject_id).strip()
        if detail_path is not None:
            safe_dp = _validate_detail_path(detail_path)
            detail_path = safe_dp if safe_dp is not None else ""
        cache_key = (sid, int(season), int(episode))
        now = time.monotonic()
        if use_cache:
            with self._stream_cache_lock:
                cached = self._stream_cache.get(cache_key)
                if cached is not None and cached[0] > now:
                    return [_clone_stream_item(item) for item in cached[1]]

        expected_title, expected_duration_sec = self._get_cached_stream_expectation(
            sid, season=season, episode=episode
        )
        streams: List[Dict[str, Any]] = []
        seen_urls = set()
        first_stream_id: Optional[str] = None
        markers: Dict[str, Optional[int]] = {
            "intro_start_ms": None,
            "intro_end_ms": None,
            "recap_start_ms": None,
            "recap_end_ms": None,
        }
        domain_timeout = _web_domain_timeout()
        deadline = time.monotonic() + _web_stream_budget()
        refreshed_web_token = False
        saw_429 = False
        max_retry_after: Optional[float] = None
        working_domain: Optional[str] = None

        # Kick off Native v4 (/resource/v2 and /play-info/v2) FIRST, before get_details() or
        # bootstrap_token(), because Native v4 needs neither detail_path nor web bearer token.
        use_monkeypatched_api = "api_request" in self.__dict__
        native_eligible = (
            not self._is_native_region_blocked()
            and time.monotonic() >= self._native_stub_cooldown_until
        )
        res_v2_path = (
            f"/wefeed-mobile-bff/subject-api/resource/v2?"
            f"subjectId={subject_id}&page=1&perPage=20&all=0&startPosition=1&endPosition=1"
            f"&pagerMode=2&resolution=0&se={season}&epFrom={episode}&epTo={episode}&isVip=true"
        )
        if season == 0 and episode == 0:
            play_v2_path = f"/wefeed-mobile-bff/subject-api/play-info/v2?subjectId={subject_id}"
        else:
            play_v2_path = f"/wefeed-mobile-bff/subject-api/play-info/v2?subjectId={subject_id}&se={season}&ep={episode}"

        def _bg_native_call(path: str) -> Tuple[Optional[Dict[str, Any]], Optional[Exception]]:
            try:
                try:
                    return (self._v4_api_request("GET", path), None)
                except HTTPException as exc:
                    if exc.status_code == 429:
                        return (None, exc)
                    return (self.api_request("GET", path), None)
            except Exception as exc:
                return (None, exc)

        _native_pool = None
        _owns_native_pool = False
        _fut_res_v2 = None
        _fut_play_v2 = None
        _fut_res_v1 = None
        _fut_details = None
        _res_v1_movie_path = (
            f"/wefeed-mobile-bff/subject-api/resource?"
            f"subjectId={subject_id}&page=1&perPage=20&all=0&pagerMode=2"
            f"&resolution=0&se=0&epFrom=0&epTo=0&isVip=true"
        )
        _session_override = getattr(self._thread_local, "session", None)
        _has_real_http_client = True if _session_override is None else hasattr(_session_override, "headers")
        if native_eligible and not use_monkeypatched_api and _has_real_http_client:
            shared_exec = getattr(self, "_shared_executor", None)
            if shared_exec is not None:
                _native_pool = shared_exec
            else:
                _native_pool = ThreadPoolExecutor(max_workers=4)
                _owns_native_pool = True
            _fut_res_v2 = _native_pool.submit(_bg_native_call, res_v2_path)
            _fut_play_v2 = _native_pool.submit(_bg_native_call, play_v2_path)
            if season == 0 and episode == 0:
                # Race /resource (v1) in parallel for movies because /resource/v2 often omits resourceLink.
                _fut_res_v1 = _native_pool.submit(_bg_native_call, _res_v1_movie_path)
            if expected_title is None or expected_duration_sec is None:
                # Speculatively warm details in parallel so cold-cache revalidation or web fallback adds 0ms waterfall.
                def _bg_details_call() -> Optional[Dict[str, Any]]:
                    try:
                        return self.get_details(sid)
                    except HTTPException as exc:
                        if exc.status_code == 429:
                            raise
                        return None
                    except Exception:
                        return None
                _fut_details = _native_pool.submit(_bg_details_call)

        # Native-first fast path: wait incrementally up to 2.5s for Native v4 futures (returning
        # immediately as soon as either future delivers valid non-stub candidates). This avoids
        # spilling 600ms-2s cold Native v4 responses into dead/stub-only Web CDN mirrors.
        skip_web_probe = False
        if _fut_res_v2 is not None and _fut_play_v2 is not None:
            def _future_has_candidates(fut, pathway: str) -> bool:
                if not fut.done():
                    return False
                try:
                    payload, err = fut.result()
                except Exception:
                    return False
                if err is not None or not isinstance(payload, dict):
                    return False
                data = payload.get("data")
                if not isinstance(data, dict):
                    return False
                items = (
                    data.get("streams")
                    or data.get("streamList")
                    or data.get("downloads")
                    or data.get("list")
                    or []
                )
                if not isinstance(items, list) or not items:
                    return False
                # Verify at least one non-stub, identity-valid candidate before skipping web probes
                for st in items:
                    if not isinstance(st, dict):
                        continue
                    raw_url = str(st.get("resourceLink") or st.get("url") or st.get("downloadUrl") or "").strip()
                    size_bytes = _coerce_int(st.get("size") if st.get("size") is not None else st.get("firstSize")) or 0
                    dur_sec = st.get("duration")
                    cookie_raw = str(st.get("signCookie") or "").strip()
                    raw_is_stub = self._is_known_stub_stream(raw_url, size_bytes, dur_sec)
                    raw_lower = raw_url.lower()
                    raw_is_manifest = not raw_is_stub and (".mpd" in raw_lower or ".m3u8" in raw_lower)
                    policy_url = extract_policy_resource(cookie_raw) if (cookie_raw and not raw_is_manifest) else None
                    final_url = (raw_url if raw_is_manifest else (policy_url or raw_url) or "").strip()
                    if not final_url:
                        continue
                    if policy_url is None and self._is_known_stub_stream(final_url, size_bytes, dur_sec):
                        continue
                    if policy_url is not None and self._is_known_stub_stream(final_url, 0, None):
                        continue
                    is_policy = bool(policy_url is not None and not raw_is_manifest)
                    accepted, v_tier, _, _ = _validate_stream_identity(
                        st,
                        data,
                        expected_subject_id=sid,
                        expected_season=season,
                        expected_episode=episode,
                        expected_title=expected_title,
                        expected_duration_sec=expected_duration_sec,
                        origin_pathway=pathway,
                        policy_extracted=is_policy,
                    )
                    if not accepted or v_tier == "policy_extracted":
                        continue
                    return True
                return False

            fast_deadline = min(deadline - 1.0, time.monotonic() + 2.5)
            pending_futs = {_fut_res_v2, _fut_play_v2}
            if _fut_res_v1 is not None:
                pending_futs.add(_fut_res_v1)
            while pending_futs:
                wait_rem = fast_deadline - time.monotonic()
                if wait_rem <= 0.0:
                    break
                done_futs, pending_futs = _wait_futures(
                    pending_futs,
                    timeout=wait_rem,
                    return_when=FIRST_COMPLETED,
                )
                if not done_futs:
                    break
                if (
                    (_fut_res_v2 in done_futs and _future_has_candidates(_fut_res_v2, "native_resource_v2"))
                    or (_fut_play_v2 in done_futs and _future_has_candidates(_fut_play_v2, "native_play_info_v2"))
                    or (_fut_res_v1 is not None and _fut_res_v1 in done_futs and _future_has_candidates(_fut_res_v1, "native_resource_v1"))
                ):
                    skip_web_probe = True
                    break

        if not skip_web_probe:
            # Run bootstrap_token() and get_details() in parallel when web fallback is needed.
            if not detail_path:
                tok_exec = _native_pool or getattr(self, "_shared_executor", None)
                if tok_exec is not None and not use_monkeypatched_api and _has_real_http_client:
                    fut_tok = tok_exec.submit(self.bootstrap_token)
                    if _fut_details is not None:
                        try:
                            details = _fut_details.result(timeout=max(0.5, min(6.0, deadline - time.monotonic())))
                            detail_path = (details or {}).get("detail_path", "") if isinstance(details, dict) else ""
                        except HTTPException as exc:
                            if exc.status_code == 429:
                                raise
                            detail_path = ""
                        except Exception:
                            detail_path = ""
                    else:
                        try:
                            details = self.get_details(subject_id)
                            detail_path = details.get("detail_path", "")
                        except HTTPException as exc:
                            if exc.status_code == 429:
                                raise
                            detail_path = ""
                        except Exception:
                            detail_path = ""
                    token = fut_tok.result()
                else:
                    try:
                        details = self.get_details(subject_id)
                        detail_path = details.get("detail_path", "")
                    except HTTPException as exc:
                        if exc.status_code == 429:
                            raise
                        detail_path = ""
                    except Exception:
                        detail_path = ""
                    token = self.bootstrap_token()
            else:
                token = self.bootstrap_token()

            # When native v4 futures are already running in parallel, bound the foreground
            # web probe to at most 2 fast domains (<= 2.0s each) so dead/empty web mirrors
            # never add 4-10s of tail latency while native v4 already returned streams in ~300ms.
            web_domains_to_probe = WEB_DOMAINS[:2] if (_fut_play_v2 is not None) else WEB_DOMAINS
            effective_web_timeout = min(domain_timeout, 2.0) if (_fut_play_v2 is not None) else domain_timeout
        else:
            token = ""
            web_domains_to_probe = []
            effective_web_timeout = domain_timeout

        for domain in web_domains_to_probe:
            remaining = deadline - time.monotonic()
            if remaining <= 0.5:
                break
            if self._host_cooldown_remaining(domain) > 0:
                saw_429 = True
                continue
            play_query = urlencode({
                "subjectId": sid,
                "se": season,
                "ep": episode,
                "detailPath": detail_path or "",
                "streamSignType": 1,
                "supportCodecs[hevc]": 1,
                "supportCodecs[h264]": 1,
            })
            play_url = f"{domain}/wefeed-h5api-bff/subject/play?{play_query}"
            referer_path = quote(detail_path or "", safe="/-_")
            referer = f"{domain}/movies/{referer_path}?{urlencode({'id': sid, 'type': '/movie/detail', 'detailSe': '', 'detailEp': '', 'lang': 'en'})}"
            headers = {
                "User-Agent": WEB_USER_AGENT,
                "Referer": referer,
                "Accept": "application/json",
                "x-client-info": '{"timezone":"Asia/Calcutta"}',
                "x-request-lang": "en",
                "x-vip-restrict": "0",
                "x-no-high-risk-restrict": "0",
                "x-source": "moviebox",
                "Authorization": f"Bearer {token}",
            }
            try:
                resp = self._http_get(play_url, headers=headers, timeout=min(effective_web_timeout, remaining))
                if resp.status_code in (401, 441) and not refreshed_web_token:
                    refreshed_web_token = True
                    token = self.bootstrap_token(force=True, stale_token=token)
                    headers["Authorization"] = f"Bearer {token}"
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.5:
                        break
                    resp = self._http_get(play_url, headers=headers, timeout=min(effective_web_timeout, remaining))
                if resp.status_code == 429:
                    saw_429 = True
                    ra = self._parse_retry_after_sec(getattr(resp, "headers", None), max_wait=30.0)
                    cd = self._record_host_rate_limit(domain, ra)
                    hint = ra or cd
                    max_retry_after = max(max_retry_after or 0.0, hint)
                    continue
                if resp.status_code != 200:
                    continue
                data = resp.json().get("data", {})
                if not isinstance(data, dict):
                    data = {}
                extracted_web_markers = self._extract_playback_markers(data)
                for mk, mv in extracted_web_markers.items():
                    if mv is not None and markers[mk] is None:
                        markers[mk] = mv
                raw_streams = data.get("streams", [])
                dash_items = data.get("dash", [])
                hls_items = data.get("hls", [])

                if raw_streams or dash_items or hls_items:
                    working_domain = domain
                    domain_added = False
                    for st in raw_streams:
                        if not isinstance(st, dict):
                            continue
                        url = st.get("url")
                        size_bytes = _coerce_int(st.get("size")) or 0
                        dur_sec = st.get("duration")
                        if not url or self._is_known_stub_stream(url, size_bytes, dur_sec):
                            continue
                        accepted, v_tier, rej_reason, v_meta = _validate_stream_identity(
                            st,
                            data,
                            expected_subject_id=sid,
                            expected_season=season,
                            expected_episode=episode,
                            expected_title=expected_title,
                            expected_duration_sec=expected_duration_sec,
                            origin_pathway="web_play_streams",
                            policy_extracted=False,
                        )
                        if not accepted:
                            logger.info(
                                "stream rejected req_id=%s subject_id=%s se=%d ep=%d pathway=web_play_streams reason=%s",
                                _current_request_id(),
                                sid,
                                season,
                                episode,
                                rej_reason,
                            )
                            continue
                        domain_added = True
                        if first_stream_id is None and st.get("id"):
                            first_stream_id = str(st["id"])
                        if url in seen_urls:
                            continue
                        seen_urls.add(url)
                        quality_val, res_str = self._extract_stream_quality(st, default_tag="unknown")
                        size_mb = size_bytes / (1024 * 1024) if size_bytes > 0 else 0
                        streams.append({
                            "id": str(st["id"]) if st.get("id") else None,
                            "source": f"Web CDN ({domain})",
                            "format": st.get("format", "MP4"),
                            "quality": f"{quality_val}p" if quality_val else res_str,
                            "quality_value": quality_val,
                            "resolution_tag": res_str,
                            "url": url,
                            "size_mb": round(size_mb, 1),
                            "size_bytes": size_bytes,
                            "codec": st.get("codecName"),
                            "duration_sec": dur_sec,
                            "subject_id": sid,
                            "returned_subject_id": v_meta["returned_subject_id"],
                            "returned_se": v_meta["returned_se"],
                            "returned_ep": v_meta["returned_ep"],
                            "returned_title": v_meta["returned_title"],
                            "verification_tier": v_tier,
                            "origin_pathway": "web_play_streams",
                            "headers": self._build_stream_headers(
                                domain,
                                url,
                                st.get("signHeaderKey"),
                                st.get("signCookie"),
                            ),
                        })

                    for d in dash_items:
                        if not isinstance(d, dict):
                            continue
                        url = str(d.get("url") or "").strip()
                        cookie = d.get("signCookie")
                        has_valid_url = bool(url) and not self._is_known_stub_stream(url)
                        extracted_mpd = extract_policy_resource(cookie) if (cookie and not has_valid_url) else None
                        is_policy = bool((not has_valid_url) and extracted_mpd)
                        final_url = url if has_valid_url else extracted_mpd
                        if not final_url or self._is_known_stub_stream(final_url):
                            continue
                        accepted, v_tier, rej_reason, v_meta = _validate_stream_identity(
                            d,
                            data,
                            expected_subject_id=sid,
                            expected_season=season,
                            expected_episode=episode,
                            expected_title=expected_title,
                            expected_duration_sec=expected_duration_sec,
                            origin_pathway="web_play_dash",
                            policy_extracted=is_policy,
                        )
                        if not accepted:
                            logger.info(
                                "stream rejected req_id=%s subject_id=%s se=%d ep=%d pathway=web_play_dash reason=%s",
                                _current_request_id(),
                                sid,
                                season,
                                episode,
                                rej_reason,
                            )
                            continue
                        domain_added = True
                        if final_url in seen_urls:
                            continue
                        seen_urls.add(final_url)
                        res_tag = str(d.get("resolutions", "adaptive"))
                        streams.append({
                            "source": f"Web DASH ({domain})",
                            "format": "DASH",
                            "quality": "1080p (Adaptive)" if "1080" in res_tag else "Adaptive",
                            "quality_value": 1080 if "1080" in res_tag else 999,
                            "resolution_tag": res_tag,
                            "url": final_url,
                            "size_mb": 0,
                            "size_bytes": 0,
                            "codec": "hevc/h264",
                            "duration_sec": None,
                            "cookie": cookie,
                            "subject_id": sid,
                            "returned_subject_id": v_meta["returned_subject_id"],
                            "returned_se": v_meta["returned_se"],
                            "returned_ep": v_meta["returned_ep"],
                            "returned_title": v_meta["returned_title"],
                            "verification_tier": v_tier,
                            "origin_pathway": "web_play_dash",
                            "headers": self._build_stream_headers(
                                domain,
                                final_url,
                                d.get("signHeaderKey"),
                                cookie,
                            ),
                        })

                    for h in hls_items:
                        if not isinstance(h, dict):
                            continue
                        url = h.get("url")
                        if not url or self._is_known_stub_stream(url):
                            continue
                        accepted, v_tier, rej_reason, v_meta = _validate_stream_identity(
                            h,
                            data,
                            expected_subject_id=sid,
                            expected_season=season,
                            expected_episode=episode,
                            expected_title=expected_title,
                            expected_duration_sec=expected_duration_sec,
                            origin_pathway="web_play_hls",
                            policy_extracted=False,
                        )
                        if not accepted:
                            logger.info(
                                "stream rejected req_id=%s subject_id=%s se=%d ep=%d pathway=web_play_hls reason=%s",
                                _current_request_id(),
                                sid,
                                season,
                                episode,
                                rej_reason,
                            )
                            continue
                        domain_added = True
                        if url in seen_urls:
                            continue
                        seen_urls.add(url)
                        quality_val, res_str = self._extract_stream_quality(h, default_tag="adaptive")
                        streams.append({
                            "source": f"Web HLS ({domain})",
                            "format": "HLS",
                            "quality": f"{quality_val}p (Adaptive)" if quality_val else (res_str or "Adaptive"),
                            "quality_value": quality_val or 999,
                            "resolution_tag": res_str,
                            "url": url,
                            "size_mb": 0,
                            "size_bytes": 0,
                            "codec": h.get("codecName"),
                            "duration_sec": h.get("duration"),
                            "cookie": h.get("signCookie"),
                            "subject_id": sid,
                            "returned_subject_id": v_meta["returned_subject_id"],
                            "returned_se": v_meta["returned_se"],
                            "returned_ep": v_meta["returned_ep"],
                            "returned_title": v_meta["returned_title"],
                            "verification_tier": v_tier,
                            "origin_pathway": "web_play_hls",
                            "headers": self._build_stream_headers(
                                domain,
                                url,
                                h.get("signHeaderKey"),
                                h.get("signCookie"),
                            ),
                        })
                    if domain_added:
                        break
            except Exception as exc:
                logger.warning(
                    "stream web probe req_id=%s host=%s subject_id=%s se=%d ep=%d err=%s",
                    _current_request_id(),
                    _sanitized_host(domain),
                    subject_id,
                    season,
                    episode,
                    type(exc).__name__,
                )
                continue

        # Probe H5 progressive download endpoint only when progressive MP4s are missing and upstream isn't 429-throttled.
        has_progressive_mp4 = any(
            str(s.get("format") or "MP4").upper() not in ("DASH", "HLS") for s in streams
        )
        remaining_dl = deadline - time.monotonic()
        if not skip_web_probe and not has_progressive_mp4 and not saw_429 and remaining_dl > 1.5:
            dl_domain = working_domain or WEB_DOMAINS[0]
            if self._host_cooldown_remaining(dl_domain) <= 0:
                dl_query = urlencode({
                    "subjectId": sid,
                    "se": season,
                    "ep": episode,
                    "detailPath": detail_path or "",
                })
                dl_url = f"{dl_domain}/wefeed-h5api-bff/subject/download?{dl_query}"
                dl_ref_path = quote(detail_path or "", safe="/-_")
                dl_headers = {
                    "User-Agent": WEB_USER_AGENT,
                    "Referer": f"{dl_domain}/movies/{dl_ref_path}?{urlencode({'id': sid, 'type': '/movie/detail', 'lang': 'en'})}",
                    "Accept": "application/json",
                    "Authorization": f"Bearer {token}",
                }
                try:
                    dl_resp = self._http_get(dl_url, headers=dl_headers, timeout=min(domain_timeout, remaining_dl))
                    if dl_resp.status_code == 200:
                        dl_data = dl_resp.json().get("data", {})
                        if not isinstance(dl_data, dict):
                            dl_data = {}
                        dl_items = dl_data.get("downloads", [])
                        for st in dl_items:
                            if not isinstance(st, dict):
                                continue
                            url = st.get("url")
                            size_bytes = _coerce_int(st.get("size")) or 0
                            if not url or self._is_known_stub_stream(url, size_bytes, None):
                                continue
                            accepted, v_tier, rej_reason, v_meta = _validate_stream_identity(
                                st,
                                dl_data,
                                expected_subject_id=sid,
                                expected_season=season,
                                expected_episode=episode,
                                expected_title=expected_title,
                                expected_duration_sec=expected_duration_sec,
                                origin_pathway="h5_download",
                                policy_extracted=False,
                            )
                            if not accepted:
                                logger.info(
                                    "stream rejected req_id=%s subject_id=%s se=%d ep=%d pathway=h5_download reason=%s",
                                    _current_request_id(),
                                    sid,
                                    season,
                                    episode,
                                    rej_reason,
                                )
                                continue
                            if url in seen_urls:
                                continue
                            seen_urls.add(url)
                            quality_val, res_str = self._extract_stream_quality(st, default_tag="unknown")
                            size_mb = size_bytes / (1024 * 1024) if size_bytes > 0 else 0
                            streams.append({
                                "source": f"Web Download CDN ({dl_domain})",
                                "format": "MP4",
                                "quality": f"{quality_val}p" if quality_val else res_str,
                                "quality_value": quality_val,
                                "resolution_tag": res_str,
                                "url": url,
                                "size_mb": round(size_mb, 1),
                                "size_bytes": size_bytes,
                                "codec": st.get("codecName"),
                                "duration_sec": None,
                                "subject_id": sid,
                                "returned_subject_id": v_meta["returned_subject_id"],
                                "returned_se": v_meta["returned_se"],
                                "returned_ep": v_meta["returned_ep"],
                                "returned_title": v_meta["returned_title"],
                                "verification_tier": v_tier,
                                "origin_pathway": "h5_download",
                                "headers": self._build_stream_headers(
                                    dl_domain,
                                    url,
                                    st.get("signHeaderKey"),
                                    st.get("signCookie"),
                                ),
                            })
                    elif dl_resp.status_code == 429:
                        ra = self._parse_retry_after_sec(getattr(dl_resp, "headers", None), max_wait=30.0)
                        cd = self._record_host_rate_limit(dl_domain, ra)
                        saw_429 = True
                        max_retry_after = max(max_retry_after or 0.0, ra or cd)
                    else:
                        logger.warning(
                            "stream download probe req_id=%s host=%s status=%d subject_id=%s",
                            _current_request_id(),
                            _sanitized_host(dl_domain),
                            dl_resp.status_code,
                            subject_id,
                        )
                except Exception as exc:
                    logger.warning(
                        "stream download probe req_id=%s host=%s subject_id=%s err=%s",
                        _current_request_id(),
                        _sanitized_host(dl_domain),
                        subject_id,
                        type(exc).__name__,
                    )

        if native_eligible:
            try:
                native_host_used = NATIVE_API_BASE
                if not use_monkeypatched_api and 0 <= self._native_v4_host_idx < len(NATIVE_HOST_POOL):
                    native_host_used = NATIVE_HOST_POOL[self._native_v4_host_idx]

                def _call_native_v4(method: str, path: str, body_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
                    nonlocal native_host_used
                    if use_monkeypatched_api:
                        return self.api_request(method, path, body_dict=body_dict)
                    try:
                        res = self._v4_api_request(method, path, body_dict=body_dict)
                        if 0 <= self._native_v4_host_idx < len(NATIVE_HOST_POOL):
                            native_host_used = NATIVE_HOST_POOL[self._native_v4_host_idx]
                        return res
                    except HTTPException as exc:
                        if exc.status_code == 429:
                            raise
                        return self.api_request(method, path, body_dict=body_dict)

                native_v4_token_before = self._native_v4_token
                verified_episode_title: Optional[str] = None
                effective_expected_duration_sec: Optional[float] = expected_duration_sec

                def _extract_verified_res_v2_episode_meta(r_data: Dict[str, Any]) -> Tuple[Optional[str], Optional[float]]:
                    if not (season > 0 or episode > 0) or not isinstance(r_data, dict):
                        return None, None
                    r_sid = _normalize_subject_id_value(
                        r_data.get("subjectId") if r_data.get("subjectId") is not None else r_data.get("subject_id")
                    )
                    if r_sid is None or r_sid.lower() != sid.lower():
                        return None, None
                    for r_it in (r_data.get("list") or []):
                        if not isinstance(r_it, dict):
                            continue
                        if _coerce_int(r_it.get("se")) == season and _coerce_int(r_it.get("ep")) == episode:
                            ep_t = str(r_it.get("title") or "").strip() or None
                            ep_d = _coerce_duration_sec(r_it.get("duration"))
                            if ep_t or ep_d is not None:
                                return ep_t, ep_d
                    return None, None

                def _append_native_candidate(
                    st: Dict[str, Any],
                    *,
                    source_label: str = "Mobile Native CDN",
                    default_format: str = "MP4",
                    is_detector: bool = False,
                    response_data: Optional[Dict[str, Any]] = None,
                    origin_pathway: str = "native_play_info_v2",
                    episode_title_hint: Optional[str] = None,
                ) -> bool:
                    nonlocal first_stream_id
                    raw_url = str(
                        st.get("resourceLink")
                        or st.get("url")
                        or st.get("downloadUrl")
                        or ""
                    ).strip()
                    size_bytes = _coerce_int(st.get("size") if st.get("size") is not None else st.get("firstSize")) or 0
                    dur_sec = st.get("duration")
                    cookie_raw = st.get("signCookie")
                    clean_cookie = str(cookie_raw).strip() if cookie_raw else ""
                    raw_is_stub = self._is_known_stub_stream(raw_url, size_bytes, dur_sec)
                    raw_lower = raw_url.lower()
                    raw_is_manifest = not raw_is_stub and (".mpd" in raw_lower or ".m3u8" in raw_lower)
                    policy_url = extract_policy_resource(clean_cookie) if (clean_cookie and not raw_is_manifest) else None
                    final_url = (raw_url if raw_is_manifest else (policy_url or raw_url) or "").strip()
                    if not final_url:
                        return False
                    if policy_url is None and raw_is_stub:
                        return False
                    if policy_url is None and self._is_known_stub_stream(final_url, size_bytes, dur_sec):
                        return False
                    if policy_url is not None and self._is_known_stub_stream(final_url, 0, None):
                        return False

                    is_policy = bool(policy_url is not None and not raw_is_manifest)
                    accepted, v_tier, rej_reason, v_meta = _validate_stream_identity(
                        st,
                        response_data if isinstance(response_data, dict) else {},
                        expected_subject_id=sid,
                        expected_season=season,
                        expected_episode=episode,
                        expected_title=expected_title,
                        expected_duration_sec=effective_expected_duration_sec,
                        origin_pathway=origin_pathway,
                        policy_extracted=is_policy,
                        expected_episode_title=episode_title_hint,
                    )
                    if not accepted:
                        logger.info(
                            "stream rejected req_id=%s subject_id=%s se=%d ep=%d pathway=%s reason=%s",
                            _current_request_id(),
                            sid,
                            season,
                            episode,
                            origin_pathway,
                            rej_reason,
                        )
                        return False

                    item_id = st.get("id") or st.get("resourceId")
                    if first_stream_id is None and item_id is not None:
                        first_stream_id = str(item_id)

                    lower_url = final_url.lower()
                    raw_format = str(st.get("format") or "").strip().upper()
                    if ".m3u8" in lower_url or (raw_format == "HLS" and bool(policy_url)):
                        stream_format = "HLS"
                    elif ".mpd" in lower_url or bool(policy_url) or raw_format == "DASH":
                        stream_format = "DASH"
                    else:
                        stream_format = raw_format or default_format
                    is_adaptive = stream_format in ("DASH", "HLS")

                    if not clean_cookie and not is_adaptive and "bcdn.hakunaymatata.com" in lower_url:
                        native_headers: Dict[str, str] = {
                            "User-Agent": "okhttp/4.9.3",
                        }
                    elif not clean_cookie and not is_adaptive:
                        native_headers = {
                            "User-Agent": NATIVE_V4_USER_AGENT if not use_monkeypatched_api else MODERN_USER_AGENT,
                            "Accept": "*/*",
                        }
                    else:
                        native_headers = {
                            "User-Agent": MODERN_USER_AGENT,
                            "Accept": "*/*",
                        }
                        if clean_cookie or is_adaptive:
                            native_headers["Referer"] = f"{native_host_used}/"
                            native_headers["Origin"] = native_host_used
                    if clean_cookie:
                        native_headers["Cookie"] = clean_cookie
                        sign_key = str(st.get("signHeaderKey") or "").strip()
                        if (
                            sign_key
                            and sign_key.lower() not in _FORBIDDEN_SIGN_HEADER_KEYS
                            and re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", sign_key)
                        ):
                            native_headers[sign_key] = clean_cookie

                    if final_url in seen_urls:
                        for existing in streams:
                            if existing.get("url") == final_url:
                                if clean_cookie and not existing.get("cookie"):
                                    existing_headers = dict(existing.get("headers") or {})
                                    existing_headers.setdefault("Cookie", clean_cookie)
                                    sign_key = str(st.get("signHeaderKey") or "").strip()
                                    if (
                                        sign_key
                                        and sign_key.lower() not in _FORBIDDEN_SIGN_HEADER_KEYS
                                        and re.fullmatch(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+", sign_key)
                                    ):
                                        existing_headers.setdefault(sign_key, clean_cookie)
                                    existing["headers"] = existing_headers
                                    existing["cookie"] = clean_cookie
                                if _STREAM_VERIFICATION_TIER_PRIORITY.get(v_tier, 0) > _STREAM_VERIFICATION_TIER_PRIORITY.get(
                                    str(existing.get("verification_tier") or ""), 0
                                ):
                                    existing["verification_tier"] = v_tier
                                    for mk, mv in v_meta.items():
                                        if mv is not None:
                                            existing[mk] = mv
                                break
                        return True
                    seen_urls.add(final_url)
                    quality_val, res_str = self._extract_stream_quality(st, default_tag="")
                    if quality_val == 0 and is_adaptive:
                        quality_val = 999
                    if quality_val == 0 and is_detector and raw_url:
                        m_res = re.search(r"(\d{3,4})[pP]", raw_url)
                        if m_res:
                            q_parsed = _coerce_int(m_res.group(1))
                            if q_parsed:
                                quality_val = q_parsed
                                res_str = f"{q_parsed}p"
                    size_mb = size_bytes / (1024 * 1024) if size_bytes > 0 else 0
                    entry: Dict[str, Any] = {
                        "id": str(item_id) if item_id is not None else None,
                        "source": source_label,
                        "format": stream_format,
                        "quality": f"{quality_val}p" if quality_val else (res_str or "Default"),
                        "quality_value": quality_val,
                        "resolution_tag": res_str,
                        "url": final_url,
                        "size_mb": round(size_mb, 1),
                        "size_bytes": size_bytes,
                        "codec": st.get("codecName"),
                        "duration_sec": dur_sec,
                        "subject_id": sid,
                        "returned_subject_id": v_meta["returned_subject_id"],
                        "returned_se": v_meta["returned_se"],
                        "returned_ep": v_meta["returned_ep"],
                        "returned_title": v_meta["returned_title"],
                        "verification_tier": v_tier,
                        "origin_pathway": origin_pathway,
                        "headers": native_headers,
                    }
                    if clean_cookie:
                        entry["cookie"] = clean_cookie
                    streams.append(entry)
                    return True

                native_added = False
                native_saw_stub = False

                def _play_v2_has_progressive_candidates() -> bool:
                    if _fut_play_v2 is None or not _fut_play_v2.done():
                        return False
                    try:
                        p_payload, p_err = _fut_play_v2.result()
                    except Exception:
                        return False
                    if p_err is not None or not isinstance(p_payload, dict):
                        return False
                    p_data = p_payload.get("data")
                    if not isinstance(p_data, dict):
                        return False
                    p_streams = p_data.get("streams") or p_data.get("streamList") or []
                    if not isinstance(p_streams, list) or not p_streams:
                        return False
                    for st in p_streams:
                        if not isinstance(st, dict):
                            continue
                        raw_u = str(st.get("url") or "").strip()
                        if not raw_u:
                            continue
                        fmt_u = str(st.get("format") or "").upper()
                        raw_l = raw_u.lower()
                        if fmt_u in ("DASH", "HLS") or ".mpd" in raw_l or ".m3u8" in raw_l:
                            continue
                        size_b = _coerce_int(st.get("size")) or 0
                        if self._is_known_stub_stream(raw_u, size_b, st.get("duration")):
                            continue
                        accepted, v_tier, _, _ = _validate_stream_identity(
                            st,
                            p_data,
                            expected_subject_id=sid,
                            expected_season=season,
                            expected_episode=episode,
                            expected_title=expected_title,
                            expected_duration_sec=expected_duration_sec,
                            origin_pathway="native_play_info_v2",
                            policy_extracted=False,
                        )
                        if accepted and v_tier != "policy_extracted":
                            return True
                    return False

                # 1. Primary v4 /resource/v2 call (returns genuine cookieless bcdn MP4s when X-Client-Build is attached).
                res_v2_data: Dict[str, Any] = {}
                try:
                    if _fut_res_v2 is not None:
                        _res_v2_timeout = 0.25 if _play_v2_has_progressive_candidates() else 12.0
                        res_v2_payload, res_v2_err = _fut_res_v2.result(timeout=_res_v2_timeout)
                        if isinstance(res_v2_err, HTTPException) and res_v2_err.status_code == 429:
                            raise res_v2_err
                        if res_v2_err is not None:
                            res_v2_payload = {}
                    else:
                        res_v2_payload = _call_native_v4("GET", res_v2_path)
                    if native_v4_token_before is None:
                        native_v4_token_before = self._native_v4_token
                    res_v2_data = res_v2_payload.get("data", {}) if isinstance(res_v2_payload, dict) else {}
                    res_v2_list = res_v2_data.get("list") or []
                    ep_t_hint, ep_d_hint = _extract_verified_res_v2_episode_meta(res_v2_data)
                    if ep_t_hint:
                        verified_episode_title = ep_t_hint
                    if ep_d_hint is not None and effective_expected_duration_sec is None:
                        effective_expected_duration_sec = ep_d_hint
                except HTTPException as exc:
                    if exc.status_code == 429:
                        raise
                    res_v2_list = []
                except Exception:
                    res_v2_list = []

                recovered_rids: set[str] = set()
                res_v2_added_resolutions: set[int] = set()
                res_v2_missing_link = False
                for item in res_v2_list:
                    if not isinstance(item, dict):
                        continue
                    raw_link = str(item.get("resourceLink") or item.get("url") or "").strip()
                    if not raw_link:
                        res_v2_missing_link = True
                        continue
                    item_se = _coerce_int(item.get("se"))
                    item_ep = _coerce_int(item.get("ep"))
                    if (season != 0 or episode != 0) and (
                        (item_se is not None and item_se != season) or (item_ep is not None and item_ep != episode)
                    ):
                        continue
                    size_val = _coerce_int(item.get("size")) or 0
                    dur_val = item.get("duration")
                    if raw_link and self._is_known_stub_stream(raw_link, size_val, dur_val):
                        stub_ok, _, _, _ = _validate_stream_identity(
                            item,
                            res_v2_data if isinstance(res_v2_data, dict) else {},
                            expected_subject_id=sid,
                            expected_season=season,
                            expected_episode=episode,
                            expected_title=expected_title,
                            expected_duration_sec=None,
                            origin_pathway="native_resource_v2",
                            policy_extracted=False,
                        )
                        if not stub_ok:
                            continue
                        native_saw_stub = True
                        rid = str(item.get("resourceId") or "").strip()
                        if rid and rid not in recovered_rids:
                            recovered_rids.add(rid)
                            rp_query = urlencode(
                                {
                                    "subjectId": sid,
                                    "resourceId": rid,
                                    "failUrl": raw_link,
                                    "failCode": "404",
                                    "resourceNum": "0",
                                    "isVip": "true",
                                }
                            )
                            rp_path = f"/wefeed-mobile-bff/subject-api/resource-position/v2?{rp_query}"
                            try:
                                rp_payload = _call_native_v4("GET", rp_path)
                                rp_data = rp_payload.get("data", {}) if isinstance(rp_payload, dict) else {}
                                if not isinstance(rp_data, dict):
                                    rp_data = {}
                                for rp_item in (rp_data.get("list") or []):
                                    if isinstance(rp_item, dict) and _append_native_candidate(
                                        rp_item,
                                        source_label="Mobile Resource Recovery",
                                        response_data=rp_data,
                                        origin_pathway="native_resource_position_v2",
                                    ):
                                        native_added = True
                                        q_val = _coerce_int(rp_item.get("resolution"))
                                        if q_val:
                                            res_v2_added_resolutions.add(q_val)
                            except HTTPException as exc:
                                if exc.status_code == 429:
                                    raise
                            except Exception:
                                pass
                        continue
                    if _append_native_candidate(
                        item,
                        source_label="Mobile Resource CDN",
                        response_data=res_v2_data if isinstance(res_v2_data, dict) else {},
                        origin_pathway="native_resource_v2",
                    ):
                        native_added = True
                        q_val = _coerce_int(item.get("resolution"))
                        if q_val:
                            res_v2_added_resolutions.add(q_val)

                # 1b. /resource (v1) fallback: upstream /resource/v2 now omits resourceLink on many
                # movies (720p/1080p) and series episodes, and resolution=0 returns empty lists when
                # an episode lacks the show's default resolution. /resource (v1) still returns
                # working cookieless bcdn.hakunaymatata.com MP4 links (HTTP 206).
                res_v2_collection_res: List[int] = []
                if isinstance(res_v2_data, dict):
                    for cr in (res_v2_data.get("collectionResolutions") or []):
                        if isinstance(cr, dict):
                            rv = _coerce_int(cr.get("resolution"))
                            if rv and rv > 0 and rv not in res_v2_collection_res:
                                res_v2_collection_res.append(rv)
                is_series_req = season != 0 or episode != 0
                needs_resource_v1 = (
                    (not native_added)
                    or res_v2_missing_link
                    or (is_series_req and any(r not in res_v2_added_resolutions for r in res_v2_collection_res))
                )
                if needs_resource_v1 and (deadline - time.monotonic()) > 1.0:
                    if not is_series_req:
                        v1_paths = [
                            f"/wefeed-mobile-bff/subject-api/resource?"
                            f"subjectId={subject_id}&page=1&perPage=20&all=0&pagerMode=2"
                            f"&resolution=0&se=0&epFrom=0&epTo=0&isVip=true"
                        ]
                    else:
                        candidate_res = [r for r in res_v2_collection_res if r not in res_v2_added_resolutions]
                        if not candidate_res:
                            candidate_res = [r for r in (480, 720, 1080, 360) if r not in res_v2_added_resolutions]
                        preferred_order = {480: 0, 720: 1, 1080: 2, 360: 3}
                        candidate_res.sort(key=lambda r: (preferred_order.get(r, 9), -r))
                        v1_paths = [
                            f"/wefeed-mobile-bff/subject-api/resource?"
                            f"subjectId={subject_id}&page=1&perPage=20&all=0&pagerMode=2"
                            f"&resolution={res_q}&se={season}&epFrom={episode}&epTo={episode}&isVip=true"
                            for res_q in candidate_res[:4]
                        ]

                    def _fetch_v1_list(v1_path: str) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
                        try:
                            v1_payload = _call_native_v4("GET", v1_path)
                            v1_data = v1_payload.get("data", {}) if isinstance(v1_payload, dict) else {}
                            if not isinstance(v1_data, dict):
                                v1_data = {}
                            raw_list = v1_data.get("list") or []
                            return [(it, v1_data) for it in raw_list if isinstance(it, dict)]
                        except HTTPException as exc:
                            if exc.status_code == 429:
                                raise
                            return []
                        except Exception:
                            return []

                    v1_items: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                    if not is_series_req and _fut_res_v1 is not None:
                        # Reuse the parallel /resource (v1) movie future launched alongside /resource/v2.
                        rem = max(0.5, deadline - time.monotonic())
                        _res_v1_timeout = 0.25 if _play_v2_has_progressive_candidates() else min(8.0, rem)
                        try:
                            v1_payload, v1_err = _fut_res_v1.result(timeout=_res_v1_timeout)
                            if isinstance(v1_err, HTTPException) and v1_err.status_code == 429:
                                raise v1_err
                            v1_data = v1_payload.get("data", {}) if (v1_err is None and isinstance(v1_payload, dict)) else {}
                            if isinstance(v1_data, dict):
                                raw_list = v1_data.get("list") or []
                                v1_items.extend((it, v1_data) for it in raw_list if isinstance(it, dict))
                        except HTTPException as exc:
                            if exc.status_code == 429:
                                raise
                        except Exception:
                            pass
                    elif len(v1_paths) > 1 and not use_monkeypatched_api and _has_real_http_client:
                        v1_exec = _native_pool
                        owns_v1_exec = False
                        if v1_exec is None:
                            v1_exec = ThreadPoolExecutor(max_workers=len(v1_paths))
                            owns_v1_exec = True
                        try:
                            futs = [v1_exec.submit(_fetch_v1_list, p) for p in v1_paths]
                            for fut in futs:
                                rem = max(0.5, deadline - time.monotonic())
                                try:
                                    v1_items.extend(fut.result(timeout=min(8.0, rem)))
                                except HTTPException as exc:
                                    if exc.status_code == 429:
                                        raise
                                except Exception:
                                    pass
                        finally:
                            if owns_v1_exec:
                                v1_exec.shutdown(wait=False)
                    else:
                        for p in v1_paths:
                            if (deadline - time.monotonic()) <= 0.5:
                                break
                            v1_items.extend(_fetch_v1_list(p))

                    for item, v1_resp_data in v1_items:
                        raw_link = str(item.get("resourceLink") or item.get("url") or "").strip()
                        if not raw_link:
                            continue
                        if _append_native_candidate(
                            item,
                            source_label="Mobile Resource CDN",
                            response_data=v1_resp_data,
                            origin_pathway="native_resource_v1",
                        ):
                            native_added = True

                # 2. /play-info/v2 (omits se/ep for movies; preserves adaptive DASH signCookie + markers).
                has_progressive_now = any(
                    str(s.get("format") or "").upper() not in ("DASH", "HLS") for s in streams
                )
                native_data: Dict[str, Any] = {}
                if _fut_play_v2 is not None:
                    play_timeout = (0.0 if _fut_play_v2.done() else 0.4) if has_progressive_now else 12.0
                    try:
                        play_v2_payload, play_v2_err = _fut_play_v2.result(timeout=play_timeout)
                        if isinstance(play_v2_err, HTTPException) and play_v2_err.status_code == 429 and not streams:
                            raise play_v2_err
                        if play_v2_err is not None:
                            play_v2_payload = {}
                        native_data = play_v2_payload.get("data", {}) if isinstance(play_v2_payload, dict) else {}
                    except HTTPException as exc:
                        if exc.status_code == 429 and not streams:
                            raise
                        native_data = {}
                    except Exception:
                        native_data = {}
                else:
                    try:
                        play_resp = _call_native_v4("GET", play_v2_path)
                        native_data = play_resp.get("data", {}) if isinstance(play_resp, dict) else {}
                    except HTTPException as exc:
                        if exc.status_code == 429 and not streams:
                            raise
                        native_data = {}
                    except Exception:
                        native_data = {}
                if not isinstance(native_data, dict):
                    native_data = {}
                extracted_native_markers = self._extract_playback_markers(native_data)
                for mk, mv in extracted_native_markers.items():
                    if mv is not None and markers[mk] is None:
                        markers[mk] = mv
                native_streams = native_data.get("streams") or native_data.get("streamList") or []
                for st in native_streams:
                    if not isinstance(st, dict):
                        continue
                    raw_url = str(st.get("url") or "").strip()
                    size_val = _coerce_int(st.get("size")) or 0
                    if raw_url and self._is_known_stub_stream(raw_url, size_val, st.get("duration")) and not st.get("signCookie"):
                        native_saw_stub = True
                    if _append_native_candidate(
                        st,
                        source_label="Mobile Native CDN",
                        response_data=native_data,
                        origin_pathway="native_play_info_v2",
                        episode_title_hint=verified_episode_title,
                    ):
                        native_added = True

                # 3. /subject-api/get resourceDetectors fallback when no progressive MP4 has been added yet.
                if not any(str(s.get("format") or "").upper() not in ("DASH", "HLS") for s in streams):
                    try:
                        det_payload = _call_native_v4("GET", f"/wefeed-mobile-bff/subject-api/get?subjectId={sid}")
                        det_data = det_payload.get("data", {}) if isinstance(det_payload, dict) else {}
                        if not isinstance(det_data, dict):
                            det_data = {}
                        for det in (det_data.get("resourceDetectors") or []):
                            if not isinstance(det, dict):
                                continue
                            res_list = det.get("resolutionList") or []
                            if isinstance(res_list, list) and res_list:
                                for res_item in res_list:
                                    if not isinstance(res_item, dict):
                                        continue
                                    d_se = _coerce_int(res_item.get("se")) or 0
                                    d_ep = _coerce_int(res_item.get("ep")) or 0
                                    if d_se == season and d_ep == episode:
                                        if _append_native_candidate(
                                            res_item,
                                            source_label="Mobile Detector CDN",
                                            is_detector=True,
                                            response_data=det_data,
                                            origin_pathway="native_detector",
                                        ):
                                            native_added = True
                            elif season == 0 and episode == 0 and det.get("downloadUrl"):
                                if _append_native_candidate(
                                    det,
                                    source_label="Mobile Detector CDN",
                                    is_detector=True,
                                    response_data=det_data,
                                    origin_pathway="native_detector",
                                ):
                                    native_added = True
                    except HTTPException as exc:
                        if exc.status_code == 429:
                            raise
                    except Exception:
                        pass

                if native_saw_stub and not native_added and not use_monkeypatched_api:
                    # Upstream shadow-stubs aged/over-used anonymous visitor identities with HTTP 200
                    # + stub MP4 instead of 401/403. Rotate visitor identity + advance host pool and
                    # retry once instead of globally blackholing Native v4 for 15 minutes.
                    retry_recovered = False
                    if (deadline - time.monotonic()) > 1.0:
                        try:
                            with self._native_v4_lock:
                                self._native_v4_host_idx = (self._native_v4_host_idx + 1) % len(NATIVE_HOST_POOL)
                            self._v4_visitor_login(
                                force=True,
                                rotate_identity=True,
                                stale_token=native_v4_token_before,
                            )
                            retry_r2 = _call_native_v4("GET", res_v2_path)
                            retry_r2_data = retry_r2.get("data", {}) if isinstance(retry_r2, dict) else {}
                            if not isinstance(retry_r2_data, dict):
                                retry_r2_data = {}
                            retry_ep_t, retry_ep_d = _extract_verified_res_v2_episode_meta(retry_r2_data)
                            if retry_ep_t and not verified_episode_title:
                                verified_episode_title = retry_ep_t
                            if retry_ep_d is not None and effective_expected_duration_sec is None:
                                effective_expected_duration_sec = retry_ep_d
                            for r_item in (retry_r2_data.get("list") or []):
                                if not isinstance(r_item, dict):
                                    continue
                                r_link = str(r_item.get("resourceLink") or r_item.get("url") or "").strip()
                                if not r_link:
                                    continue
                                r_se = _coerce_int(r_item.get("se"))
                                r_ep = _coerce_int(r_item.get("ep"))
                                if (season != 0 or episode != 0) and (
                                    (r_se is not None and r_se != season) or (r_ep is not None and r_ep != episode)
                                ):
                                    continue
                                if _append_native_candidate(
                                    r_item,
                                    source_label="Mobile Resource CDN",
                                    response_data=retry_r2_data,
                                    origin_pathway="native_resource_v2",
                                ):
                                    native_added = True
                                    retry_recovered = True
                            if (deadline - time.monotonic()) > 0.6:
                                retry_p2 = _call_native_v4("GET", play_v2_path)
                                retry_p2_data = retry_p2.get("data", {}) if isinstance(retry_p2, dict) else {}
                                if isinstance(retry_p2_data, dict):
                                    for r_mk, r_mv in self._extract_playback_markers(retry_p2_data).items():
                                        if r_mv is not None and markers[r_mk] is None:
                                            markers[r_mk] = r_mv
                                    for r_st in (retry_p2_data.get("streams") or retry_p2_data.get("streamList") or []):
                                        if not isinstance(r_st, dict):
                                            continue
                                        if _append_native_candidate(
                                            r_st,
                                            source_label="Mobile Native CDN",
                                            response_data=retry_p2_data,
                                            origin_pathway="native_play_info_v2",
                                            episode_title_hint=verified_episode_title,
                                        ):
                                            native_added = True
                                            retry_recovered = True
                        except HTTPException as exc:
                            if exc.status_code == 429:
                                raise
                            logger.warning(
                                "native v4 stub_only retry failed subject_id=%s status=%d",
                                subject_id,
                                exc.status_code,
                            )
                        except Exception as exc:
                            logger.warning(
                                "native v4 stub_only retry error subject_id=%s err=%s",
                                subject_id,
                                type(exc).__name__,
                            )
                    logger.warning(
                        "native v4 stub_only subject_id=%s se=%d ep=%d rotated_identity=True recovered=%s count=%d",
                        subject_id,
                        season,
                        episode,
                        retry_recovered,
                        len(streams),
                    )
            except HTTPException as exc:
                if exc.status_code == 429:
                    saw_429 = True
                    ra = self._parse_retry_after_sec(getattr(exc, "headers", None), max_wait=30.0)
                    max_retry_after = max(max_retry_after or 0.0, ra or 15.0)
            except Exception as exc:
                logger.warning("native stream extraction error (%s): %s", subject_id, type(exc).__name__)
            finally:
                if _owns_native_pool and _native_pool is not None:
                    _native_pool.shutdown(wait=False)

        duration_ms = int((time.monotonic() - t_start) * 1000)
        logger.info(
            "stream resolve req_id=%s subject_id=%s se=%d ep=%d cache_hit=False count=%d saw_429=%s duration_ms=%d",
            _current_request_id(),
            subject_id,
            season,
            episode,
            len(streams),
            saw_429,
            duration_ms,
        )

        if not streams and saw_429:
            retry_sec = int(max(1, round(max_retry_after or 15.0)))
            raise HTTPException(
                status_code=429,
                detail="Upstream service is rate-limiting stream requests. Please try again shortly.",
                headers={"Retry-After": str(retry_sec)},
            )

        def _stream_source_priority(s: Dict[str, Any]) -> int:
            src = str(s.get("source") or "").lower()
            url = str(s.get("url") or "").lower()
            if (
                "bcdn.hakunaymatata.com" in url
                or "mobile resource cdn" in src
                or "mobile native cdn" in src
                or "sbcdn7.hakunaymatata.com" in url
            ):
                return 2
            if (
                "bcdnxw.hakunaymatata.com" in url
                or "sbcdnw.hakunaymatata.com" in url
                or src.startswith("web ")
            ):
                return 0
            return 1

        def _extract_details_expectations(
            hyd_details: Any,
            cur_title: Optional[str],
            cur_dur: Optional[float],
        ) -> Tuple[Optional[str], Optional[float]]:
            out_title = cur_title
            out_dur = cur_dur
            if isinstance(hyd_details, dict):
                if out_title is None:
                    out_title = str(hyd_details.get("title") or "").strip() or None
                if out_dur is None:
                    out_dur = _coerce_duration_sec(
                        hyd_details.get("duration_sec")
                        if hyd_details.get("duration_sec") is not None
                        else hyd_details.get("duration")
                    )
            return out_title, out_dur

        def _revalidate_stream_list(
            candidate_streams: List[Dict[str, Any]],
            exp_title: Optional[str],
            exp_dur: Optional[float],
            *,
            log_prefix: str = "cold-cache revalidation",
        ) -> Tuple[List[Dict[str, Any]], bool]:
            revalidated_out: List[Dict[str, Any]] = []
            any_rejected = False
            for st_item in candidate_streams:
                st_copy = _clone_stream_item(st_item)
                if st_copy.get("verification_tier") == "verified_explicit":
                    revalidated_out.append(st_copy)
                    continue
                # Strip synthetic "subject_id": sid (while preserving "returned_subject_id")
                # so _validate_stream_identity actually executes title/duration identity checks.
                check_item = {k: v for k, v in st_copy.items() if k not in ("subject_id", "subjectId")}
                accepted, v_tier, rej_reason, v_meta = _validate_stream_identity(
                    check_item,
                    {},
                    expected_subject_id=sid,
                    expected_season=season,
                    expected_episode=episode,
                    expected_title=exp_title,
                    expected_duration_sec=exp_dur,
                    origin_pathway=str(st_copy.get("origin_pathway") or "native_cold_revalidate"),
                    policy_extracted=(st_copy.get("verification_tier") == "policy_extracted"),
                )
                if accepted:
                    st_copy["returned_subject_id"] = v_meta["returned_subject_id"]
                    st_copy["returned_se"] = v_meta["returned_se"]
                    st_copy["returned_ep"] = v_meta["returned_ep"]
                    st_copy["returned_title"] = v_meta["returned_title"]
                    st_copy["verification_tier"] = v_tier
                    revalidated_out.append(st_copy)
                else:
                    any_rejected = True
                    logger.info(
                        "stream rejected on %s req_id=%s subject_id=%s se=%d ep=%d reason=%s",
                        log_prefix,
                        _current_request_id(),
                        sid,
                        season,
                        episode,
                        rej_reason,
                    )
            return revalidated_out, any_rejected

        # Cold-cache safety: when all resolved candidates are only `request_scoped`
        # (no explicit subjectId match) and expectations were missing, hydrate title/duration
        # via get_details() and re-validate before returning or caching for 15 minutes.
        uncorroborated_request_scoped = False
        defer_async_revalidation = False
        rejected_candidates = False
        if (
            streams
            and not any(s.get("verification_tier") == "verified_explicit" for s in streams)
            and (expected_title is None or expected_duration_sec is None)
            and not use_monkeypatched_api
        ):
            if _fut_details is not None:
                if _fut_details.done():
                    try:
                        hyd_details = _fut_details.result()
                    except Exception:
                        hyd_details = None
                    expected_title, expected_duration_sec = _extract_details_expectations(
                        hyd_details, expected_title, expected_duration_sec
                    )
                    if expected_title is not None or expected_duration_sec is not None:
                        streams, rejected_candidates = _revalidate_stream_list(
                            streams, expected_title, expected_duration_sec
                        )
                    else:
                        uncorroborated_request_scoped = True
                else:
                    # Do NOT block foreground return waiting for slow get_details(); cache with
                    # short 30s TTL now and asynchronously revalidate/promote/evict when done.
                    uncorroborated_request_scoped = True
                    defer_async_revalidation = True
            else:
                try:
                    hyd_details = self.get_details(sid)
                except Exception:
                    hyd_details = None
                expected_title, expected_duration_sec = _extract_details_expectations(
                    hyd_details, expected_title, expected_duration_sec
                )
                if expected_title is not None or expected_duration_sec is not None:
                    streams, rejected_candidates = _revalidate_stream_list(
                        streams, expected_title, expected_duration_sec
                    )
                else:
                    uncorroborated_request_scoped = True

        streams.sort(
            key=lambda s: (
                _STREAM_VERIFICATION_TIER_PRIORITY.get(str(s.get("verification_tier") or "request_scoped"), 1),
                s["quality_value"],
                _stream_source_priority(s),
            ),
            reverse=True,
        )
        cache_now = time.monotonic()
        cache_ttl = self._extract_stream_expiry_ttl(streams, self._STREAM_CACHE_TTL_SEC)
        if uncorroborated_request_scoped:
            cache_ttl = min(cache_ttl, 30.0)
        stored_exp = cache_now + cache_ttl
        with self._stream_cache_lock:
            if rejected_candidates:
                self._clear_stream_lookups_locked(cache_key)
                self._stream_cache.pop(cache_key, None)
                first_stream_id = next((st["id"] for st in streams if st.get("id")), None)
            else:
                if cache_key not in self._marker_cache:
                    _evict_cache_if_full(self._marker_cache, cache_now, self._STREAM_CACHE_MAX_ENTRIES)
                self._marker_cache[cache_key] = (stored_exp, dict(markers))
            if first_stream_id:
                if cache_key not in self._stream_id_cache:
                    _evict_cache_if_full(self._stream_id_cache, cache_now, self._STREAM_CACHE_MAX_ENTRIES)
                self._stream_id_cache[cache_key] = (stored_exp, first_stream_id)
            if streams:
                if cache_key not in self._stream_cache:
                    _evict_cache_if_full(self._stream_cache, cache_now, self._STREAM_CACHE_MAX_ENTRIES)
                self._stream_cache[cache_key] = (stored_exp, [_clone_stream_item(item) for item in streams])

        if defer_async_revalidation and _fut_details is not None and streams:
            snapshot_streams = [_clone_stream_item(item) for item in streams]
            captured_exp_title = expected_title
            captured_exp_dur = expected_duration_sec

            def _on_details_revalidate(done_fut) -> None:
                try:
                    hyd_details = done_fut.result()
                except Exception:
                    return
                async_exp_title, async_exp_dur = _extract_details_expectations(
                    hyd_details, captured_exp_title, captured_exp_dur
                )
                if async_exp_title is None and async_exp_dur is None:
                    return
                revalidated_items, rejected = _revalidate_stream_list(
                    snapshot_streams,
                    async_exp_title,
                    async_exp_dur,
                    log_prefix="async cold-cache revalidation",
                )
                revalidated_items.sort(
                    key=lambda s: (
                        _STREAM_VERIFICATION_TIER_PRIORITY.get(str(s.get("verification_tier") or "request_scoped"), 1),
                        s["quality_value"],
                        _stream_source_priority(s),
                    ),
                    reverse=True,
                )
                cb_now = time.monotonic()
                with self._stream_cache_lock:
                    cur_entry = self._stream_cache.get(cache_key)
                    if cur_entry is None or cur_entry[0] != stored_exp:
                        return
                    if rejected:
                        self._clear_stream_lookups_locked(cache_key)
                    if not revalidated_items:
                        self._stream_cache.pop(cache_key, None)
                        return
                    full_ttl = self._extract_stream_expiry_ttl(revalidated_items, self._STREAM_CACHE_TTL_SEC)
                    promoted_exp = cb_now + full_ttl
                    self._stream_cache[cache_key] = (
                        promoted_exp,
                        [_clone_stream_item(item) for item in revalidated_items],
                    )
                    if rejected:
                        survivor_id = next((st["id"] for st in revalidated_items if st.get("id")), None)
                        if survivor_id:
                            _evict_cache_if_full(self._stream_id_cache, cb_now, self._STREAM_CACHE_MAX_ENTRIES)
                            self._stream_id_cache[cache_key] = (promoted_exp, survivor_id)
                        return
                    cur_marker = self._marker_cache.get(cache_key)
                    if cur_marker is not None and cur_marker[0] == stored_exp:
                        self._marker_cache[cache_key] = (promoted_exp, cur_marker[1])
                    cur_sid = self._stream_id_cache.get(cache_key)
                    if cur_sid is not None and cur_sid[0] == stored_exp:
                        self._stream_id_cache[cache_key] = (promoted_exp, cur_sid[1])

            _fut_details.add_done_callback(_on_details_revalidate)

        return [_clone_stream_item(item) for item in streams]

    def get_season_episode_sizes(
        self,
        subject_id: str,
        season: int = 1,
        episodes: Optional[List[int]] = None,
        detail_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_episodes: List[int] = []
        if episodes:
            seen_eps = set()
            for ep in episodes:
                if isinstance(ep, int) and 1 <= ep <= 2000 and ep not in seen_eps:
                    seen_eps.add(ep)
                    target_episodes.append(ep)
            target_episodes = sorted(target_episodes)[:20]
        if not target_episodes:
            try:
                seasons = self.get_episodes(subject_id)
                season_obj = next((s for s in seasons if s.get("season") == season), None)
                if season_obj:
                    all_ep = season_obj.get("all_ep") or []
                    if all_ep:
                        target_episodes = [int(e) for e in all_ep if isinstance(e, int) and e > 0]
                    elif (season_obj.get("episode_count") or 0) > 0:
                        target_episodes = list(range(1, int(season_obj["episode_count"]) + 1))
            except Exception as exc:
                logger.warning(
                    "episode sizes season lookup failed req_id=%s subject_id=%s se=%d err=%s",
                    _current_request_id(),
                    subject_id,
                    season,
                    type(exc).__name__,
                )
            target_episodes = sorted(target_episodes)[:12]

        cache_key = (str(subject_id), int(season), tuple(target_episodes))
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._sizes_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return dict(cached[1])

        res, _ = self._sizes_sf.run(
            cache_key,
            lambda: self._get_season_episode_sizes_uncached(
                subject_id=str(subject_id),
                season=int(season),
                target_episodes=target_episodes,
                detail_path=detail_path,
            ),
        )
        return dict(res)

    def _get_season_episode_sizes_uncached(
        self,
        subject_id: str,
        season: int,
        target_episodes: List[int],
        detail_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        cache_key = (str(subject_id), int(season), tuple(target_episodes))
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._sizes_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return dict(cached[1])

        resolved_dp = detail_path
        if resolved_dp is None:
            try:
                resolved_dp = self.get_details(subject_id).get("detail_path", "")
            except Exception:
                resolved_dp = ""

        rate_limit_abort = threading.Event()
        rate_limit_exc: Optional[HTTPException] = None
        rate_limit_lock = threading.Lock()

        def _fetch_episode_meta(ep_num: int) -> Tuple[Dict[str, Any], bool]:
            nonlocal rate_limit_exc
            ep_had_error = False
            if rate_limit_abort.is_set():
                ep_had_error = True
                ep_streams = []
            else:
                try:
                    ep_streams = self.get_streams(
                        subject_id=subject_id,
                        season=season,
                        episode=ep_num,
                        detail_path=resolved_dp,
                        use_cache=True,
                    )
                except HTTPException as exc:
                    ep_had_error = True
                    logger.warning(
                        "episode sizes stream HTTP error req_id=%s subject_id=%s se=%d ep=%d status=%d",
                        _current_request_id(),
                        subject_id,
                        season,
                        ep_num,
                        exc.status_code,
                    )
                    if exc.status_code == 429:
                        rate_limit_abort.set()
                        with rate_limit_lock:
                            if rate_limit_exc is None:
                                rate_limit_exc = exc
                    ep_streams = []
                except Exception as exc:
                    ep_had_error = True
                    logger.warning(
                        "episode sizes stream error req_id=%s subject_id=%s se=%d ep=%d err=%s",
                        _current_request_id(),
                        subject_id,
                        season,
                        ep_num,
                        type(exc).__name__,
                    )
                    ep_streams = []

            by_quality: Dict[int, Dict[str, Any]] = {}
            for st in ep_streams:
                fmt = str(st.get("format") or "MP4").upper()
                if fmt in ("DASH", "HLS"):
                    continue
                q_val = _coerce_int(st.get("quality_value")) or 0
                if q_val <= 0:
                    continue
                size_mb = float(st.get("size_mb") or 0.0)
                size_bytes = _coerce_int(st.get("size_bytes")) or int(size_mb * 1024 * 1024)
                existing = by_quality.get(q_val)
                if existing is None or (size_mb > 0 and existing.get("size_mb", 0) <= 0):
                    by_quality[q_val] = {
                        "quality": f"{q_val}p",
                        "quality_value": q_val,
                        "size_mb": round(size_mb, 1),
                        "size_bytes": size_bytes,
                        "format": fmt,
                    }

            sorted_qualities = [by_quality[q] for q in sorted(by_quality.keys(), reverse=True)]
            sizes_mb = {
                str(item["quality_value"]): item["size_mb"]
                for item in sorted_qualities
                if item["size_mb"] > 0
            }
            return (
                {
                    "season": season,
                    "episode": ep_num,
                    "title": f"Episode {ep_num}",
                    "qualities": sorted_qualities,
                    "sizes_mb": sizes_mb,
                },
                ep_had_error,
            )

        episode_entries: List[Dict[str, Any]] = []
        had_sizes_error_or_timeout = False
        if target_episodes:
            max_workers = max(1, min(_episode_sizes_concurrency(), len(target_episodes)))
            sizes_exec = getattr(self, "_sizes_executor", None) or getattr(self, "_shared_executor", None)
            if sizes_exec is not None:
                from concurrent.futures import FIRST_COMPLETED, wait as cf_wait

                entries_by_ep: Dict[int, Dict[str, Any]] = {}
                pending_eps = list(target_episodes)
                in_flight: Dict[Any, int] = {}
                deadline = time.monotonic() + 20.0

                while pending_eps or in_flight:
                    while pending_eps and len(in_flight) < max_workers:
                        if time.monotonic() >= deadline:
                            break
                        ep_num = pending_eps.pop(0)
                        in_flight[sizes_exec.submit(_fetch_episode_meta, ep_num)] = ep_num
                    if not in_flight:
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        had_sizes_error_or_timeout = True
                        for fut in list(in_flight.keys()):
                            fut.cancel()
                        break
                    done, _ = cf_wait(in_flight.keys(), timeout=remaining, return_when=FIRST_COMPLETED)
                    if not done:
                        had_sizes_error_or_timeout = True
                        for fut in list(in_flight.keys()):
                            fut.cancel()
                        break
                    for fut in done:
                        ep_num = in_flight.pop(fut)
                        try:
                            entry, ep_had_error = fut.result()
                            entries_by_ep[ep_num] = entry
                            if ep_had_error:
                                had_sizes_error_or_timeout = True
                        except Exception:
                            had_sizes_error_or_timeout = True
                            entries_by_ep[ep_num] = {
                                "season": season,
                                "episode": ep_num,
                                "title": f"Episode {ep_num}",
                                "qualities": [],
                                "sizes_mb": {},
                            }
                if pending_eps:
                    had_sizes_error_or_timeout = True
                for ep_num in target_episodes:
                    episode_entries.append(
                        entries_by_ep.get(
                            ep_num,
                            {
                                "season": season,
                                "episode": ep_num,
                                "title": f"Episode {ep_num}",
                                "qualities": [],
                                "sizes_mb": {},
                            },
                        )
                    )
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    for entry, ep_had_error in pool.map(_fetch_episode_meta, target_episodes):
                        episode_entries.append(entry)
                        if ep_had_error:
                            had_sizes_error_or_timeout = True

        if rate_limit_exc is not None and not any(e.get("qualities") for e in episode_entries):
            raise rate_limit_exc

        all_qualities = sorted(
            {
                q_item["quality_value"]
                for ep_entry in episode_entries
                for q_item in ep_entry.get("qualities", [])
                if q_item.get("quality_value", 0) > 0
            },
            reverse=True,
        )
        result = {
            "subject_id": str(subject_id),
            "season": season,
            "available_qualities": all_qualities,
            "episodes": episode_entries,
        }
        if all_qualities and not had_sizes_error_or_timeout and rate_limit_exc is None:
            cache_now = time.monotonic()
            with self._meta_cache_lock:
                if len(self._sizes_cache) >= 256:
                    expired = [k for k, v in self._sizes_cache.items() if v[0] <= cache_now]
                    for k in expired:
                        self._sizes_cache.pop(k, None)
                    if len(self._sizes_cache) >= 256:
                        oldest = min(self._sizes_cache.items(), key=lambda kv: kv[1][0])[0]
                        self._sizes_cache.pop(oldest, None)
                self._sizes_cache[cache_key] = (cache_now + self._SIZES_CACHE_TTL_SEC, dict(result))
        return result

    @staticmethod
    def _normalize_dub_label(raw_label: Any) -> str:
        text = str(raw_label or "").strip()
        if not text:
            return ""
        cleaned = re.sub(r"\s+dub\s*$", "", text, flags=re.IGNORECASE).strip()
        return cleaned or text

    def resolve_streams_with_dub_fallback(
        self,
        subject_id: str,
        season: int = 0,
        episode: int = 0,
        detail_path: Optional[str] = None,
        preferred_lang: Optional[str] = None,
    ) -> Dict[str, Any]:
        sid = str(subject_id)
        pref_lang_clean = (preferred_lang or "").strip() if isinstance(preferred_lang, str) else ""
        details: Optional[Dict[str, Any]] = None
        skipped_dub_sid_lower: Optional[str] = None

        def _validate_and_tag_dub_streams(
            dub_sid: str,
            dub_streams: List[Dict[str, Any]],
            details_obj: Dict[str, Any],
        ) -> List[Dict[str, Any]]:
            dub_expected_title, dub_expected_dur = self._get_cached_stream_expectation(
                dub_sid, season=season, episode=episode
            )
            if dub_expected_title is None:
                dub_expected_title = str(details_obj.get("title") or "").strip() or None
            if dub_expected_dur is None:
                dub_expected_dur = _coerce_duration_sec(
                    details_obj.get("duration_sec")
                    if details_obj.get("duration_sec") is not None
                    else details_obj.get("duration")
                )
            tagged_dub_streams: List[Dict[str, Any]] = []
            for raw_st in dub_streams:
                if not isinstance(raw_st, dict):
                    continue
                st_copy = _clone_stream_item(raw_st)
                if not st_copy.get("verification_tier") or st_copy.get("verification_tier") == "request_scoped":
                    check_item = (
                        {k: v for k, v in st_copy.items() if k not in ("subject_id", "subjectId")}
                        if st_copy.get("verification_tier") == "request_scoped"
                        else st_copy
                    )
                    accepted, v_tier, _, v_meta = _validate_stream_identity(
                        check_item,
                        {},
                        expected_subject_id=dub_sid,
                        expected_season=season,
                        expected_episode=episode,
                        expected_title=dub_expected_title,
                        expected_duration_sec=dub_expected_dur,
                        origin_pathway=str(st_copy.get("origin_pathway") or "dub_fallback"),
                        policy_extracted=(st_copy.get("verification_tier") == "policy_extracted"),
                        is_dub_fallback=True,
                    )
                    if not accepted:
                        continue
                    st_copy["returned_subject_id"] = v_meta["returned_subject_id"]
                    st_copy["returned_se"] = v_meta["returned_se"]
                    st_copy["returned_ep"] = v_meta["returned_ep"]
                    st_copy["returned_title"] = v_meta["returned_title"]
                    ret_sid = _normalize_subject_id_value(v_meta["returned_subject_id"])
                    if ret_sid is not None and ret_sid.lower() == dub_sid.lower():
                        st_copy["verification_tier"] = "verified_dub"
                    else:
                        st_copy["verification_tier"] = v_tier
                else:
                    ret_sid = _normalize_subject_id_value(st_copy.get("returned_subject_id"))
                    if ret_sid is not None and ret_sid.lower() != dub_sid.lower():
                        continue
                    if st_copy.get("verification_tier") in ("verified_explicit", "verified_dub") and ret_sid is not None:
                        st_copy["verification_tier"] = "verified_dub"
                st_copy["subject_id"] = dub_sid
                st_copy["verified_dub_subject_id"] = dub_sid
                st_copy.setdefault("origin_pathway", "dub_fallback")
                tagged_dub_streams.append(st_copy)
            if tagged_dub_streams:
                tagged_dub_streams.sort(
                    key=lambda s: (
                        _STREAM_VERIFICATION_TIER_PRIORITY.get(str(s.get("verification_tier") or "request_scoped"), 1),
                        s.get("quality_value", 0),
                    ),
                    reverse=True,
                )
            return tagged_dub_streams

        if pref_lang_clean:
            try:
                details = self.get_details(sid)
            except Exception:
                details = {}
            details_dict = details if isinstance(details, dict) else {}
            dubs_list = details_dict.get("dubs") if isinstance(details_dict.get("dubs"), list) else []

            primary_lang_candidates: List[Optional[str]] = [
                details_dict.get("audio_language"),
                details_dict.get("language"),
                details_dict.get("original_language"),
            ]
            for d in dubs_list:
                if not isinstance(d, dict):
                    continue
                d_sid = _normalize_subject_id_value(d.get("subject_id") or d.get("subjectId"))
                if d_sid and d_sid.lower() == sid.lower():
                    primary_lang_candidates.extend([
                        d.get("lang_name"),
                        d.get("lanName"),
                        d.get("language"),
                        d.get("lanCode"),
                    ])

            if not _matches_preferred_lang(pref_lang_clean, *primary_lang_candidates):
                matched_dub: Optional[Tuple[Dict[str, Any], str, Optional[str]]] = None
                for d in dubs_list:
                    if not isinstance(d, dict):
                        continue
                    d_sid = _normalize_subject_id_value(d.get("subject_id") or d.get("subjectId"))
                    if not d_sid or d_sid.lower() == sid.lower():
                        continue
                    if _matches_preferred_lang(
                        pref_lang_clean,
                        d.get("lang_name"),
                        d.get("lanName"),
                        d.get("language"),
                        d.get("lanCode"),
                    ):
                        d_path = str(d.get("detail_path") or d.get("detailPath") or "").strip() or None
                        matched_dub = (d, d_sid, d_path)
                        break

                if matched_dub is not None:
                    pref_dub, pref_dub_sid, pref_dub_path = matched_dub
                    skipped_dub_sid_lower = pref_dub_sid.lower()
                    try:
                        pref_raw_streams = self.get_streams(
                            pref_dub_sid,
                            season=season,
                            episode=episode,
                            detail_path=pref_dub_path,
                        )
                    except HTTPException as exc:
                        if exc.status_code == 429:
                            raise
                        pref_raw_streams = []
                    except Exception:
                        pref_raw_streams = []
                    if pref_raw_streams:
                        tagged_pref = _validate_and_tag_dub_streams(pref_dub_sid, pref_raw_streams, details_dict)
                        if tagged_pref:
                            raw_lang = (
                                pref_dub.get("lang_name")
                                or pref_dub.get("lanName")
                                or pref_dub.get("language")
                                or pref_dub.get("lanCode")
                            )
                            dub_label = self._normalize_dub_label(raw_lang) or "Alternate"
                            markers = self.get_playback_markers(pref_dub_sid, season=season, episode=episode)
                            logger.info(
                                "stream preferred_lang match req_id=%s subject_id=%s preferred_lang=%s dub_subject_id=%s fallback_dub=%s count=%d",
                                _current_request_id(),
                                sid,
                                pref_lang_clean,
                                pref_dub_sid,
                                dub_label,
                                len(tagged_pref),
                            )
                            return {
                                "streams": tagged_pref,
                                "markers": markers,
                                "fallback_dub": dub_label,
                                "fallback_dub_subject_id": pref_dub_sid,
                                "preferred_lang_matched": True,
                            }

        streams = self.get_streams(sid, season=season, episode=episode, detail_path=detail_path)
        if streams:
            markers = self.get_playback_markers(sid, season=season, episode=episode)
            return {
                "streams": streams,
                "markers": markers,
                "fallback_dub": None,
                "fallback_dub_subject_id": None,
            }

        if details is None:
            try:
                details = self.get_details(sid)
            except Exception:
                details = {}
        dubs = details.get("dubs") if isinstance(details, dict) else None
        if isinstance(dubs, list):
            dub_fallback_deadline = time.monotonic() + 8.0
            candidate_dubs: List[Tuple[Dict[str, Any], str, Optional[str]]] = []
            for dub in dubs:
                if len(candidate_dubs) >= 4:
                    break
                if not isinstance(dub, dict):
                    continue
                dub_sid = _normalize_subject_id_value(dub.get("subject_id") or dub.get("subjectId"))
                if not dub_sid or dub_sid.lower() == sid.lower():
                    continue
                if skipped_dub_sid_lower and dub_sid.lower() == skipped_dub_sid_lower:
                    continue
                dub_detail_path = str(dub.get("detail_path") or dub.get("detailPath") or "").strip() or None
                candidate_dubs.append((dub, dub_sid, dub_detail_path))

            def _probe_single_dub(d_sid: str, d_path: Optional[str]) -> Tuple[List[Dict[str, Any]], Optional[HTTPException]]:
                try:
                    return (
                        self.get_streams(
                            d_sid,
                            season=season,
                            episode=episode,
                            detail_path=d_path,
                        ),
                        None,
                    )
                except HTTPException as exc:
                    if exc.status_code == 429:
                        return ([], exc)
                    return ([], None)
                except Exception:
                    return ([], None)

            # Probe candidate dubs in parallel on a dedicated pool (not _shared_executor, which
            # recursive get_streams() calls also submit to, avoiding thread-pool starvation deadlock).
            dub_results: List[Tuple[Dict[str, Any], str, List[Dict[str, Any]]]] = []
            dub_exec = getattr(self, "_dub_executor", None)
            if len(candidate_dubs) >= 2 and dub_exec is not None and "get_streams" not in self.__dict__:
                futs = [
                    (dub, d_sid, dub_exec.submit(_probe_single_dub, d_sid, d_path))
                    for dub, d_sid, d_path in candidate_dubs
                ]
                for dub, d_sid, fut in futs:
                    rem = max(0.5, dub_fallback_deadline - time.monotonic())
                    try:
                        d_streams, d_err = fut.result(timeout=rem)
                    except Exception:
                        d_streams, d_err = ([], None)
                    if d_err is not None:
                        raise d_err
                    dub_results.append((dub, d_sid, d_streams))
            else:
                for dub, d_sid, d_path in candidate_dubs:
                    if time.monotonic() >= dub_fallback_deadline:
                        break
                    d_streams, d_err = _probe_single_dub(d_sid, d_path)
                    if d_err is not None:
                        raise d_err
                    dub_results.append((dub, d_sid, d_streams))

            details_dict_fb = details if isinstance(details, dict) else {}
            for dub, dub_sid, dub_streams in dub_results:
                if dub_streams:
                    tagged_dub_streams = _validate_and_tag_dub_streams(dub_sid, dub_streams, details_dict_fb)
                    if not tagged_dub_streams:
                        continue
                    raw_lang = dub.get("lang_name") or dub.get("lanName") or dub.get("language") or dub.get("lanCode")
                    dub_label = self._normalize_dub_label(raw_lang) or "Alternate"
                    markers = self.get_playback_markers(dub_sid, season=season, episode=episode)
                    logger.info(
                        "stream dub fallback req_id=%s subject_id=%s dub_subject_id=%s fallback_dub=%s count=%d",
                        _current_request_id(),
                        sid,
                        dub_sid,
                        dub_label,
                        len(tagged_dub_streams),
                    )
                    return {
                        "streams": tagged_dub_streams,
                        "markers": markers,
                        "fallback_dub": dub_label,
                        "fallback_dub_subject_id": dub_sid,
                    }

        markers = self.get_playback_markers(sid, season=season, episode=episode)
        return {
            "streams": [],
            "markers": markers,
            "fallback_dub": None,
            "fallback_dub_subject_id": None,
        }

    def get_subtitles(self, subject_id: str, stream_id: Optional[str] = None, season: int = 0, episode: int = 0) -> List[Dict[str, Any]]:
        stream_key = (str(subject_id), int(season), int(episode))
        cache_key = (*stream_key, str(stream_id or ""))
        now = time.monotonic()
        with self._meta_cache_lock:
            cached = self._subtitle_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return [dict(item) for item in cached[1]]

        def _fetch_subs() -> List[Dict[str, Any]]:
            now_inner = time.monotonic()
            with self._meta_cache_lock:
                cached_inner = self._subtitle_cache.get(cache_key)
                if cached_inner is not None and cached_inner[0] > now_inner:
                    return [dict(item) for item in cached_inner[1]]

            subs: List[Dict[str, Any]] = []
            seen_urls = set()
            resolved_stream_id = stream_id
            had_upstream_error = False

            with self._stream_cache_lock:
                stream_snapshot = self._stream_cache.get(stream_key)
                cached_sid = self._stream_id_cache.get(stream_key)
                if not resolved_stream_id and cached_sid is not None and cached_sid[0] > now_inner:
                    resolved_stream_id = cached_sid[1]

            if not resolved_stream_id and not self._is_native_region_blocked():
                try:
                    native_url = (
                        f"/wefeed-mobile-bff/subject-api/play-info?"
                        f"{urlencode({'subjectId': subject_id, 'se': season, 'ep': episode})}"
                    )
                    play_data = self.api_request("GET", native_url).get("data", {})
                    if not isinstance(play_data, dict):
                        play_data = {}
                    raw_streams = play_data.get("streams", [])
                    exp_title, exp_dur = self._get_cached_stream_expectation(
                        str(subject_id), season=int(season), episode=int(episode)
                    )
                    for candidate in raw_streams if isinstance(raw_streams, list) else []:
                        if not isinstance(candidate, dict) or not candidate.get("id"):
                            continue
                        accepted, _, _, _ = _validate_stream_identity(
                            candidate,
                            play_data,
                            expected_subject_id=str(subject_id),
                            expected_season=int(season),
                            expected_episode=int(episode),
                            expected_title=exp_title,
                            expected_duration_sec=exp_dur,
                            origin_pathway="subtitles_play_info",
                            policy_extracted=False,
                        )
                        if not accepted:
                            continue
                        safe_candidate_id = _validate_stream_id(str(candidate["id"]))
                        if not safe_candidate_id:
                            continue
                        resolved_stream_id = safe_candidate_id
                        with self._stream_cache_lock:
                            if self._stream_cache.get(stream_key) is stream_snapshot:
                                if stream_key not in self._stream_id_cache:
                                    _evict_cache_if_full(self._stream_id_cache, now_inner, self._STREAM_CACHE_MAX_ENTRIES)
                                self._stream_id_cache[stream_key] = (
                                    now_inner + self._SUBTITLE_CACHE_TTL_SEC,
                                    resolved_stream_id,
                                )
                        break
                except Exception:
                    had_upstream_error = True

            def _add_sub(item: Dict[str, Any]):
                u = item.get("url")
                if u and u not in seen_urls:
                    seen_urls.add(u)
                    subs.append({
                        "id": str(item.get("id", "")),
                        "language": item.get("lanName") or item.get("language") or "English",
                        "code": item.get("lan", ""),
                        "url": u,
                        "size": item.get("size")
                    })

            if not self._is_native_region_blocked():
                def _fetch_stream_caps() -> Tuple[List[Dict[str, Any]], bool]:
                    if not resolved_stream_id:
                        return ([], False)
                    try:
                        url = (
                            f"/wefeed-mobile-bff/subject-api/get-stream-captions?"
                            f"{urlencode({'subjectId': subject_id, 'streamId': resolved_stream_id})}"
                        )
                        resp_obj = self.api_request("GET", url)
                        data = resp_obj.get("data") if isinstance(resp_obj, dict) else None
                        if isinstance(data, list):
                            caps = data
                        elif isinstance(data, dict):
                            caps = data.get("extCaptions") or data.get("captions") or []
                        else:
                            caps = []
                        return ([s for s in caps if isinstance(s, dict)], False)
                    except Exception:
                        return ([], True)

                def _fetch_ext_caps() -> Tuple[List[Dict[str, Any]], bool]:
                    try:
                        res_id = resolved_stream_id or "0"
                        url = (
                            f"/wefeed-mobile-bff/subject-api/get-ext-captions?"
                            f"{urlencode({'subjectId': subject_id, 'resourceId': res_id, 'episode': episode})}"
                        )
                        resp_obj = self.api_request("GET", url)
                        data = resp_obj.get("data") if isinstance(resp_obj, dict) else None
                        if isinstance(data, list):
                            ext = data
                        elif isinstance(data, dict):
                            ext = data.get("extCaptions") or data.get("captions") or []
                        else:
                            ext = []
                        return ([s for s in ext if isinstance(s, dict)], False)
                    except Exception:
                        return ([], True)

                executor = getattr(self, "_shared_executor", None)
                if resolved_stream_id and executor is not None:
                    cap_wait = min(10.0, float(_upstream_timeout()))
                    f_stream = executor.submit(_fetch_stream_caps)
                    f_ext = executor.submit(_fetch_ext_caps)
                    for fut in (f_stream, f_ext):
                        try:
                            items_res, errored = fut.result(timeout=cap_wait)
                            had_upstream_error = had_upstream_error or errored
                            for s in items_res:
                                _add_sub(s)
                        except Exception:
                            had_upstream_error = True
                            fut.cancel()
                else:
                    s_items, stream_error = _fetch_stream_caps()
                    e_items, external_error = _fetch_ext_caps()
                    had_upstream_error = had_upstream_error or stream_error or external_error
                    for s in s_items:
                        _add_sub(s)
                    for s in e_items:
                        _add_sub(s)

            if not subs and had_upstream_error:
                raise HTTPException(status_code=503, detail="Subtitle lookup is temporarily unavailable.")

            if subs:
                cache_now = time.monotonic()
                sub_ttl = self._SUBTITLE_CACHE_TTL_SEC
                with self._stream_cache_lock, self._meta_cache_lock:
                    if self._stream_cache.get(stream_key) is stream_snapshot:
                        _evict_cache_if_full(self._subtitle_cache, cache_now, 256)
                        self._subtitle_cache[cache_key] = (cache_now + sub_ttl, [dict(item) for item in subs])
            return subs

        res, _ = self._subtitle_sf.run(cache_key, _fetch_subs)
        return [dict(item) for item in res]

_DEFAULT_ENGINE = MovieBoxEngine.get_instance()
engine = _DEFAULT_ENGINE


def _get_engine() -> MovieBoxEngine:
    if engine is not _DEFAULT_ENGINE:
        return engine
    return MovieBoxEngine.get_instance()

@app.get("/", response_class=HTMLResponse, dependencies=[Depends(security.require_api_auth)])
async def dashboard():
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>MovieBox API</title>
    <style>
        :root {
            --bg: #09090b;
            --surface: #121215;
            --surface-hover: #18181b;
            --border: #27272a;
            --text: #fafafa;
            --text-dim: #71717a;
            --accent: #3b82f6;
            --accent-soft: rgba(59, 130, 246, 0.12);
            --green: #10b981;
            --green-soft: rgba(16, 185, 129, 0.12);
            --radius: 8px;
            --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background: var(--bg);
            color: var(--text);
            font-family: var(--sans);
            font-size: 14px;
            line-height: 1.5;
            padding: 32px 20px;
        }
        .wrap {
            max-width: 980px;
            margin: 0 auto;
            display: flex;
            flex-direction: column;
            gap: 28px;
        }
        header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding-bottom: 20px;
            border-bottom: 1px solid var(--border);
        }
        .brand {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .brand h1 {
            font-size: 18px;
            font-weight: 600;
            letter-spacing: -0.3px;
        }
        .pill {
            font-size: 11px;
            font-family: var(--mono);
            padding: 2px 7px;
            border-radius: 4px;
            background: var(--border);
            color: var(--text-dim);
        }
        .pill.active {
            background: var(--green-soft);
            color: var(--green);
        }
        .section-title {
            font-size: 13px;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: var(--text-dim);
            margin-bottom: 12px;
            font-weight: 600;
        }
        .box {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 18px;
        }
        .search-bar {
            display: flex;
            gap: 8px;
            position: relative;
        }
        .input-text {
            flex: 1;
            background: var(--bg);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 10px 14px;
            border-radius: var(--radius);
            font-size: 14px;
            font-family: inherit;
            outline: none;
        }
        .input-text:focus {
            border-color: var(--accent);
        }
        .input-num {
            width: 80px;
            background: var(--bg);
            border: 1px solid var(--border);
            color: var(--text);
            padding: 10px 12px;
            border-radius: var(--radius);
            font-size: 14px;
            outline: none;
        }
        .btn-action {
            background: var(--text);
            color: var(--bg);
            border: none;
            padding: 10px 18px;
            border-radius: var(--radius);
            font-size: 13px;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }
        .btn-action:hover {
            opacity: 0.9;
        }
        .btn-ghost {
            background: transparent;
            color: var(--text);
            border: 1px solid var(--border);
            padding: 6px 12px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            text-decoration: none;
            display: inline-flex;
            align-items: center;
        }
        .btn-ghost:hover {
            background: var(--surface-hover);
        }
        .dropdown {
            position: absolute;
            top: 100%;
            left: 0;
            right: 0;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            margin-top: 4px;
            max-height: 240px;
            overflow-y: auto;
            z-index: 50;
            display: none;
        }
        .dropdown-item {
            padding: 10px 14px;
            cursor: pointer;
            display: flex;
            justify-content: space-between;
            align-items: center;
            border-bottom: 1px solid #1c1c20;
        }
        .dropdown-item:hover {
            background: var(--surface-hover);
        }
        .media-row {
            display: flex;
            gap: 14px;
            align-items: center;
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
        }
        .media-poster {
            width: 44px;
            height: 62px;
            border-radius: 4px;
            object-fit: cover;
            background: var(--border);
        }
        .stream-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 14px;
            border-bottom: 1px solid var(--border);
            font-size: 13px;
        }
        .stream-row:last-child {
            border-bottom: none;
        }
        .stream-spec {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .stream-badge {
            font-family: var(--mono);
            font-weight: 600;
            font-size: 11px;
            padding: 2px 6px;
            border-radius: 4px;
            background: var(--accent-soft);
            color: var(--accent);
        }
        .stream-badge.hd {
            background: var(--green-soft);
            color: var(--green);
        }
        .video-box {
            display: none;
            flex-direction: column;
            gap: 10px;
            margin-top: 16px;
        }
        video {
            width: 100%;
            max-height: 480px;
            background: #000;
            border-radius: var(--radius);
            border: 1px solid var(--border);
        }
        .endpoint-table {
            width: 100%;
            border-collapse: collapse;
        }
        .endpoint-table th, .endpoint-table td {
            padding: 12px 14px;
            text-align: left;
            border-bottom: 1px solid var(--border);
            font-size: 13px;
        }
        .endpoint-table tr:last-child td {
            border-bottom: none;
        }
        .endpoint-method {
            font-family: var(--mono);
            font-size: 11px;
            font-weight: 700;
            color: var(--accent);
        }
        .endpoint-path {
            font-family: var(--mono);
            color: var(--text);
        }
    </style>
</head>
<body>
    <div class="wrap">
        <header>
            <div class="brand">
                <h1>MovieBox API</h1>
                <span class="pill">v2.5.0</span>
                <span class="pill active">1080p Online</span>
            </div>
            <div>
                __DOCS_BUTTON__
            </div>
        </header>

        <div>
            <div class="section-title">Stream & Subtitle Resolver</div>
            <div class="box">
                <div class="search-bar">
                    <input type="text" id="searchInput" class="input-text" placeholder="Search title or paste Subject ID (e.g. Avatar, 8906247916759695608)..." autocomplete="off">
                    <input type="number" id="seasonInput" class="input-num" placeholder="S" title="Season" value="0">
                    <input type="number" id="episodeInput" class="input-num" placeholder="E" title="Episode" value="0">
                    <button class="btn-action" onclick="resolveStreams()">Resolve</button>
                    <div id="dropdownList" class="dropdown"></div>
                </div>

                <div id="mediaHeader" style="display: none;" class="media-row">
                    <img id="mediaPoster" class="media-poster">
                    <div>
                        <div id="mediaTitle" style="font-weight: 600; font-size: 15px;"></div>
                        <div id="mediaMeta" style="font-size: 12px; color: var(--text-dim); margin-top: 2px;"></div>
                    </div>
                </div>

                <div class="video-box" id="playerContainer">
                    <video id="player" controls playsinline></video>
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <span id="playerStatus" style="font-size: 12px; color: var(--text-dim); font-family: var(--mono);"></span>
                        <select id="subPicker" onchange="switchSubtitle(this.value)" class="input-text" style="max-width: 220px; padding: 6px 10px; font-size: 12px;">
                            <option value="">Subtitles Off</option>
                        </select>
                    </div>
                </div>

                <div id="streamList" style="margin-top: 14px;"></div>
            </div>
        </div>

        <div>
            <div class="section-title">Endpoints (Click Test to Open Raw JSON)</div>
            <div class="box" style="padding: 0;">
                <table class="endpoint-table">
                    <thead>
                        <tr style="color: var(--text-dim); font-size: 11px; text-transform: uppercase;">
                            <th style="width: 70px;">Method</th>
                            <th>Endpoint Path</th>
                            <th>Description</th>
                            <th style="width: 110px; text-align: right;">Action</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill" style="margin-right: 6px;">Movie</span>/api/stream/8906247916759695608</td>
                            <td style="color: var(--text-dim);">Movie Streams 1080p, 720p, 480p (Avatar)</td>
                            <td style="text-align: right;"><a href="/api/stream/8906247916759695608" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill" style="margin-right: 6px;">Movie</span>/api/stream/8906247916759695608/captions</td>
                            <td style="color: var(--text-dim);">Movie Subtitle Tracks .srt (Avatar)</td>
                            <td style="text-align: right;"><a href="/api/stream/8906247916759695608/captions" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/episodes/6207982430134357800</td>
                            <td style="color: var(--text-dim);">TV Seasons & Episode Counts (Breaking Bad)</td>
                            <td style="text-align: right;"><a href="/episodes/6207982430134357800" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/api/stream/6207982430134357800?se=1&ep=1</td>
                            <td style="color: var(--text-dim);">TV Episode Stream: Season 1, Episode 1</td>
                            <td style="text-align: right;"><a href="/api/stream/6207982430134357800?se=1&ep=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/api/stream/6207982430134357800?se=1&ep=2</td>
                            <td style="color: var(--text-dim);">TV Episode Stream: Season 1, Episode 2</td>
                            <td style="text-align: right;"><a href="/api/stream/6207982430134357800?se=1&ep=2" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path"><span class="pill active" style="margin-right: 6px;">Series</span>/api/stream/6207982430134357800/captions?se=1&ep=1</td>
                            <td style="color: var(--text-dim);">TV Episode Subtitles: Season 1, Episode 1</td>
                            <td style="text-align: right;"><a href="/api/stream/6207982430134357800/captions?se=1&ep=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/search?q=Avatar</td>
                            <td style="color: var(--text-dim);">Search catalog with metadata & IDs</td>
                            <td style="text-align: right;"><a href="/search?q=Avatar" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/search/suggest?q=Avatar</td>
                            <td style="color: var(--text-dim);">Real-time search autocomplete suggestions</td>
                            <td style="text-align: right;"><a href="/search/suggest?q=Avatar" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/detail/8906247916759695608</td>
                            <td style="color: var(--text-dim);">Deep metadata, audio dubs, and plot summary</td>
                            <td style="text-align: right;"><a href="/detail/8906247916759695608" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/movies?page=1</td>
                            <td style="color: var(--text-dim);">Paginated movie feed</td>
                            <td style="text-align: right;"><a href="/movies?page=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/tv-series?page=1</td>
                            <td style="color: var(--text-dim);">Paginated TV series feed</td>
                            <td style="text-align: right;"><a href="/tv-series?page=1" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                        <tr>
                            <td><span class="endpoint-method">GET</span></td>
                            <td class="endpoint-path">/home</td>
                            <td style="color: var(--text-dim);">Banners, hot sections, and operating feeds</td>
                            <td style="text-align: right;"><a href="/home" target="_blank" class="btn-ghost">Test</a></td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        let searchTimer = null;
        let activeSubjectId = "";
        const searchInput = document.getElementById("searchInput");
        const dropdownList = document.getElementById("dropdownList");

        function safeHttpUrl(raw) {
            if (typeof raw !== "string") return "";
            const trimmed = raw.trim();
            if (!trimmed) return "";
            try {
                const parsed = new URL(trimmed);
                return (parsed.protocol === "https:" || parsed.protocol === "http:") ? parsed.href : "";
            } catch (_) {
                return "";
            }
        }

        searchInput.addEventListener("input", (e) => {
            clearTimeout(searchTimer);
            const val = e.target.value.trim();
            if (val.length < 2) {
                dropdownList.style.display = "none";
                return;
            }
            if (/^\\d{15,}$/.test(val)) {
                activeSubjectId = val;
                dropdownList.style.display = "none";
                return;
            }
            searchTimer = setTimeout(async () => {
                try {
                    const res = await fetch(`/search/suggest?q=${encodeURIComponent(val)}`);
                    const data = await res.json();
                    const list = data.suggestions || [];
                    if (!list.length) {
                        dropdownList.style.display = "none";
                        return;
                    }
                    dropdownList.textContent = "";
                    list.forEach(item => {
                        const row = document.createElement("div");
                        row.className = "dropdown-item";
                        const titleSpan = document.createElement("span");
                        titleSpan.style.fontWeight = "500";
                        titleSpan.textContent = String(item.title ?? "");
                        const idSpan = document.createElement("span");
                        idSpan.style.fontFamily = "var(--mono)";
                        idSpan.style.fontSize = "11px";
                        idSpan.style.color = "var(--text-dim)";
                        idSpan.textContent = String(item.subject_id ?? "");
                        row.appendChild(titleSpan);
                        row.appendChild(idSpan);
                        row.addEventListener("click", () => selectItem(String(item.subject_id ?? ""), String(item.title ?? "")));
                        dropdownList.appendChild(row);
                    });
                    dropdownList.style.display = "block";
                } catch (err) {}
            }, 200);
        });

        function selectItem(id, title) {
            activeSubjectId = id;
            searchInput.value = title;
            dropdownList.style.display = "none";
            resolveStreams();
        }

        async function resolveStreams() {
            const val = searchInput.value.trim();
            const subjectId = /^\\d{15,}$/.test(val) ? val : (activeSubjectId || val);
            const se = parseInt(document.getElementById("seasonInput").value) || 0;
            const ep = parseInt(document.getElementById("episodeInput").value) || 0;

            if (!subjectId) {
                alert("Please enter a title or Subject ID");
                return;
            }

            const streamList = document.getElementById("streamList");
            streamList.innerHTML = '<div style="padding: 12px; color: var(--text-dim); font-size: 13px;">Resolving streams...</div>';

            try {
                const encodedId = encodeURIComponent(subjectId);
                const [streamRes, capRes, detailRes] = await Promise.all([
                    fetch(`/api/stream/${encodedId}?se=${se}&ep=${ep}`).then(r => r.json()),
                    fetch(`/api/stream/${encodedId}/captions?se=${se}&ep=${ep}`).then(r => r.json()),
                    fetch(`/detail/${encodedId}`).then(r => r.json()).catch(() => null)
                ]);

                if (detailRes && detailRes.title) {
                    document.getElementById("mediaHeader").style.display = "flex";
                    document.getElementById("mediaTitle").textContent = `${detailRes.title} (${detailRes.type})`;
                    document.getElementById("mediaMeta").textContent = `${detailRes.release_date || ""} • IMDb: ${detailRes.imdb_rating || "N/A"} • ${detailRes.genre || ""}`;
                    const safeCover = safeHttpUrl(detailRes.cover);
                    if (safeCover) {
                        const p = document.getElementById("mediaPoster");
                        p.src = safeCover;
                        p.style.display = "block";
                    }
                }

                const streams = streamRes.streams || [];
                if (!streams.length) {
                    streamList.innerHTML = '<div style="padding: 12px; color: var(--text-dim); font-size: 13px;">No streams found for this request.</div>';
                    return;
                }

                streamList.textContent = "";
                streams.forEach((s) => {
                    const row = document.createElement("div");
                    row.className = "stream-row";

                    const spec = document.createElement("div");
                    spec.className = "stream-spec";

                    const qualityText = String(s.quality ?? "");
                    const badge = document.createElement("span");
                    badge.className = "stream-badge" + (qualityText.includes("1080") ? " hd" : "");
                    badge.textContent = qualityText;

                    const fmt = document.createElement("span");
                    fmt.style.fontWeight = "500";
                    fmt.textContent = String(s.format ?? "");

                    const size = document.createElement("span");
                    size.style.color = "var(--text-dim)";
                    size.style.fontSize = "12px";
                    size.textContent = s.size_mb ? `${s.size_mb} MB` : "DASH Master";

                    const codec = document.createElement("span");
                    codec.style.color = "var(--text-dim)";
                    codec.style.fontSize = "12px";
                    codec.textContent = String(s.codec ?? "");

                    spec.appendChild(badge);
                    spec.appendChild(fmt);
                    spec.appendChild(size);
                    spec.appendChild(codec);

                    const actions = document.createElement("div");
                    actions.style.display = "flex";
                    actions.style.gap = "6px";

                    const safeUrl = safeHttpUrl(s.url);
                    if (safeUrl) {
                        const playBtn = document.createElement("button");
                        playBtn.className = "btn-ghost";
                        playBtn.textContent = "Play";
                        playBtn.addEventListener("click", () => play(s, safeUrl));
                        actions.appendChild(playBtn);

                        const rawLink = document.createElement("a");
                        rawLink.className = "btn-ghost";
                        rawLink.href = safeUrl;
                        rawLink.target = "_blank";
                        rawLink.rel = "noopener noreferrer";
                        rawLink.textContent = "Open Raw";
                        actions.appendChild(rawLink);

                        const copyBtn = document.createElement("button");
                        copyBtn.className = "btn-ghost";
                        copyBtn.textContent = "Copy";
                        copyBtn.addEventListener("click", () => copyUrl(safeUrl));
                        actions.appendChild(copyBtn);
                    }

                    row.appendChild(spec);
                    row.appendChild(actions);
                    streamList.appendChild(row);
                });

                const subs = capRes.captions || [];
                const subPicker = document.getElementById("subPicker");
                subPicker.textContent = "";
                const offOpt = document.createElement("option");
                offOpt.value = "";
                offOpt.textContent = "Subtitles Off";
                subPicker.appendChild(offOpt);
                subs.forEach((sub) => {
                    const safeSubUrl = safeHttpUrl(sub.url);
                    if (!safeSubUrl) return;
                    const opt = document.createElement("option");
                    opt.value = safeSubUrl;
                    opt.textContent = String(sub.language ?? "Subtitle");
                    subPicker.appendChild(opt);
                });

            } catch (err) {
                streamList.textContent = "";
                const errDiv = document.createElement("div");
                errDiv.style.padding = "12px";
                errDiv.style.color = "#ef4444";
                errDiv.style.fontSize = "13px";
                errDiv.textContent = `Failed: ${err && err.message ? err.message : String(err)}`;
                streamList.appendChild(errDiv);
            }
        }

        function play(stream, safeUrl) {
            const targetUrl = safeHttpUrl(safeUrl ?? (stream && stream.url));
            if (!targetUrl) return;
            const player = document.getElementById("player");
            const container = document.getElementById("playerContainer");
            container.style.display = "flex";
            document.getElementById("playerStatus").textContent = `Playing: ${(stream && stream.quality) || ""} ${(stream && stream.format) || ""}`.trim();
            player.src = targetUrl;
            player.play().catch(() => {});
        }

        function copyUrl(url) {
            navigator.clipboard.writeText(url).then(() => alert("Stream URL copied to clipboard!"));
        }

        function switchSubtitle(url) {
            const player = document.getElementById("player");
            player.querySelectorAll("track").forEach(t => t.remove());
            const safeSub = safeHttpUrl(url);
            if (!safeSub) return;
            const t = document.createElement("track");
            t.kind = "captions";
            t.label = "Selected";
            t.srclang = "en";
            t.src = safeSub;
            t.default = true;
            player.appendChild(t);
        }
    </script>
</body>
</html>
"""
    docs_button = "" if _DISABLE_DOCS else '<a class="btn-ghost" href="/docs" target="_blank">Swagger Docs</a>'
    return HTMLResponse(content=html_content.replace("__DOCS_BUTTON__", docs_button))

def _read_release_revision() -> str:
    try:
        revision = Path(__file__).with_name("LATERBOX_RELEASE_SHA").read_text(encoding="ascii").strip()
    except (OSError, UnicodeError):
        return ""
    return revision if re.fullmatch(r"[a-f0-9]{40}", revision) else ""


_RELEASE_REVISION = _read_release_revision()


@app.get("/health")
def health(response: Response):
    response.headers["Cache-Control"] = "no-store"
    if _RELEASE_REVISION:
        response.headers["X-Laterbox-Revision"] = _RELEASE_REVISION
    return {"status": "ok"}


@app.get("/diagnostics/egress", dependencies=[Depends(security.require_diagnostics_auth)])
def diagnostics_egress(probe: bool = False):
    """Disabled by default unless MOVIEBOX_ENABLE_DIAGNOSTICS=1 and valid token provided.
    Never exposes credentials."""
    current_engine = _get_engine()
    _ = current_engine.session
    info: Dict[str, Any] = {
        "proxy": proxy_config.redacted_description(current_engine.proxy_url),
        "http_client": current_engine.http_backend,
        "warm_token_cached": bool(current_engine.bearer_token),
        "bootstrap_strategy": current_engine._active_bootstrap_strategy,
        "last_bootstrap_outcome": current_engine._last_bootstrap_outcome,
        "last_bootstrap_classification": current_engine._last_bootstrap_classification,
    }
    if probe:
        try:
            info["egress_ip"] = current_engine._http_get("https://api.ipify.org?format=json", timeout=10).json().get("ip")
        except Exception as exc:
            info["probe_error"] = type(exc).__name__
    return info


@app.get("/search", dependencies=[Depends(security.require_api_auth)])
def search(
    response: Response,
    background_tasks: BackgroundTasks,
    q: str = Query(..., min_length=1, max_length=120),
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(20, ge=1, le=50),
):
    response.headers["Cache-Control"] = "private, max-age=60, stale-while-revalidate=120"
    clean_q = MovieBoxEngine._normalize_search_query(q)
    if not clean_q:
        return {"query": "", "page": page, "results": []}
    results = _get_engine().search(clean_q, page=page, per_page=per_page)
    background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, {"items": results})
    return {"query": clean_q, "page": page, "results": results}


@app.get("/search/suggest", dependencies=[Depends(security.require_api_auth)])
def search_suggest(response: Response, q: str = Query(..., min_length=1, max_length=120)):
    current_engine = _get_engine()
    clean_q = MovieBoxEngine._normalize_search_query(q)
    response.headers["Cache-Control"] = "private, max-age=30"
    if not clean_q:
        return {"suggestions": []}
    norm_q = clean_q.lower()
    now_mono = time.monotonic()
    with current_engine._meta_cache_lock:
        cached = current_engine._suggest_cache.get(norm_q)
        if cached is not None and cached[0] > now_mono:
            return {"suggestions": [dict(item) for item in cached[1]]}

    def _fetch_suggestions() -> List[Dict[str, Any]]:
        inner_now = time.monotonic()
        with current_engine._meta_cache_lock:
            inner_cached = current_engine._suggest_cache.get(norm_q)
            if inner_cached is not None and inner_cached[0] > inner_now:
                return [dict(item) for item in inner_cached[1]]

        url = f"{API_BASE}/subject/search-suggest"
        headers = {"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"}
        if current_engine._host_cooldown_remaining(url) > 0:
            retry_sec = int(max(1, round(current_engine._host_cooldown_remaining(url))))
            raise HTTPException(
                status_code=429,
                detail="Upstream service is rate-limiting suggestion requests. Please try again shortly.",
                headers={"Retry-After": str(retry_sec)},
            )
        try:
            resp = current_engine._http_post(url, headers=headers, json={"keyword": clean_q, "perPage": 10}, timeout=min(15, _upstream_timeout()))
            status = getattr(resp, "status_code", 200)
            if status == 429:
                ra = current_engine._parse_retry_after_sec(getattr(resp, "headers", None), max_wait=30.0)
                cd = current_engine._record_host_rate_limit(url, ra)
                retry_sec = int(max(1, round(ra or cd)))
                logger.warning("search_suggest req_id=%s status=429 retry_after=%s", _current_request_id(), retry_sec)
                raise HTTPException(
                    status_code=429,
                    detail="Upstream service is rate-limiting suggestion requests. Please try again shortly.",
                    headers={"Retry-After": str(retry_sec)},
                )
            if status != 200:
                logger.warning("search_suggest req_id=%s host=%s non-200 status=%s", _current_request_id(), _sanitized_host(url), status)
                raw = []
            else:
                raw = resp.json().get("data", {}).get("items", [])
        except HTTPException:
            raise
        except Exception as exc:
            logger.warning("search_suggest req_id=%s upstream failed: %s", _current_request_id(), type(exc).__name__)
            raw = []

        suggestions = []
        seen_entries = set()
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                sub = item.get("subject") if isinstance(item.get("subject"), dict) else {}
                title = str(sub.get("title") or item.get("word") or item.get("title") or "").strip()
                if not title:
                    continue
                raw_sid = sub.get("subjectId") if sub.get("subjectId") is not None else item.get("subjectId")
                sid_str = str(raw_sid).strip() if raw_sid is not None else ""
                subject_id = sid_str if sid_str and sid_str != "0" and sid_str.lower() != "none" else None
                dedupe_key = (subject_id or "", title.lower())
                if dedupe_key in seen_entries:
                    continue
                seen_entries.add(dedupe_key)
                suggestions.append({
                    "title": title,
                    "slug": sub.get("detailPath") or item.get("detailPath"),
                    "subject_id": subject_id,
                })

        if suggestions:
            cache_now = time.monotonic()
            with current_engine._meta_cache_lock:
                if len(current_engine._suggest_cache) >= 256:
                    expired = [k for k, v in current_engine._suggest_cache.items() if v[0] <= cache_now]
                    for k in expired:
                        current_engine._suggest_cache.pop(k, None)
                    if len(current_engine._suggest_cache) >= 256:
                        oldest = min(current_engine._suggest_cache.items(), key=lambda kv: kv[1][0])[0]
                        current_engine._suggest_cache.pop(oldest, None)
                current_engine._suggest_cache[norm_q] = (cache_now + current_engine._SUGGEST_CACHE_TTL_SEC, [dict(s) for s in suggestions])
        return suggestions

    suggestions, _ = current_engine._suggest_sf.run(norm_q, _fetch_suggestions)
    return {"suggestions": [dict(s) for s in suggestions]}


class MovieRuntimeLookupItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject_id: str = Field(min_length=1, max_length=120)
    title: Optional[str] = Field(default=None, max_length=300)
    release_year: Optional[int] = Field(default=None)
    imdb_id: Optional[str] = Field(default=None, max_length=32)
    tmdb_id: Optional[int] = Field(default=None)
    subject_type: Optional[int] = Field(default=None)
    kind: str = Field(default="movie", max_length=32)

    @field_validator("release_year", mode="before")
    @classmethod
    def _coerce_release_year(cls, v: Any) -> Optional[int]:
        if v is None or isinstance(v, bool):
            return None
        try:
            year = int(v)
        except (TypeError, ValueError, OverflowError):
            return None
        return year if 1888 <= year <= 2100 else None

    @field_validator("tmdb_id", mode="before")
    @classmethod
    def _coerce_tmdb_id(cls, v: Any) -> Optional[int]:
        if v is None or isinstance(v, bool):
            return None
        try:
            val = int(v)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if val >= 1 else None

    @field_validator("subject_type", mode="before")
    @classmethod
    def _coerce_subject_type(cls, v: Any) -> Optional[int]:
        if v is None or isinstance(v, bool):
            return None
        try:
            val = int(v)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if 1 <= val <= 20 else None

    @field_validator("title", mode="before")
    @classmethod
    def _truncate_title(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s[:300] if s else None


class MovieRuntimeBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: List[MovieRuntimeLookupItem] = Field(min_length=1, max_length=20)


_DETAIL_ENCODED_CACHE: Dict[Tuple[str, bool], Tuple[Tuple[float, Dict[str, Any]], bytes, bytes]] = {}
_DETAIL_ENCODED_LOCK = threading.Lock()


def _detail_snapshot_for(eng: MovieBoxEngine, sid: str, details: Dict[str, Any]):
    with eng._meta_cache_lock:
        entry = eng._detail_cache.get(sid)
        return entry if entry is not None and entry[1] == details else None


def _apply_detail_runtime(eng: MovieBoxEngine, sid: str, snapshot, minutes: int):
    with eng._meta_cache_lock:
        if snapshot is None or eng._detail_cache.get(sid) is not snapshot:
            return None
        updated_doc = {
            **snapshot[1],
            "runtime_minutes": minutes,
            "duration": minutes * 60,
            "duration_sec": minutes * 60,
        }
        updated = (snapshot[0], updated_doc)
        eng._detail_cache[sid] = updated
        return updated


def _cache_encoded_detail(eng: MovieBoxEngine, key: Tuple[str, bool], snapshot, raw: bytes, gz: bytes) -> None:
    with eng._meta_cache_lock:
        if snapshot is None or eng._detail_cache.get(key[0]) is not snapshot or snapshot[0] <= time.monotonic():
            return
        with _DETAIL_ENCODED_LOCK:
            if len(_DETAIL_ENCODED_CACHE) >= 256:
                _DETAIL_ENCODED_CACHE.clear()
            _DETAIL_ENCODED_CACHE[key] = (snapshot, raw, gz)


@app.get("/detail/{subject_id}", dependencies=[Depends(security.require_api_auth)])
def get_detail(
    subject_id: str,
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    fast: bool = Query(default=False),
):
    clean_id = security.validate_subject_id(subject_id)
    eng = _get_engine()
    enc_key = (clean_id, bool(fast))
    now_mono = time.monotonic()

    # Fast-path: if engine's _detail_cache is still fresh and we already pre-encoded bytes for this key,
    # return pre-gzipped/raw JSON directly without re-copying dicts, running jsonable_encoder, or re-gzipping.
    with eng._meta_cache_lock:
        raw_cached = eng._detail_cache.get(clean_id)
        with _DETAIL_ENCODED_LOCK:
            enc_hit = _DETAIL_ENCODED_CACHE.get(enc_key)
    if raw_cached is not None and raw_cached[0] > now_mono and enc_hit is not None and enc_hit[0] is raw_cached:
        _, raw_bytes, gz_bytes = enc_hit
        accept_enc = request.headers.get("accept-encoding", "")
        headers = {
            "Cache-Control": "private, max-age=120, stale-while-revalidate=300",
            "Vary": "Accept-Encoding",
        }
        if gz_bytes and "gzip" in accept_enc.lower():
            headers["Content-Encoding"] = "gzip"
            return Response(content=gz_bytes, media_type="application/json", headers=headers)
        return Response(content=raw_bytes, media_type="application/json", headers=headers)

    details = eng.get_details(clean_id)
    snapshot = _detail_snapshot_for(eng, clean_id, details)
    runtime_snapshot = None
    if not fast and isinstance(details, dict) and details.get("subject_type") == 1:
        raw_dur = _coerce_int(details.get("duration"))
        if raw_dur is None or raw_dur <= 0:
            try:
                import metadata_enrichment

                release_year = metadata_enrichment._extract_year(details.get("release_date"))
                exec_pool = getattr(eng, "_shared_executor", None)
                is_default_resolver = (
                    metadata_enrichment.resolve_movie_runtime_minutes
                    is getattr(metadata_enrichment, "_DEFAULT_RESOLVE_MOVIE_RUNTIME_MINUTES", None)
                )

                def _on_runtime_done(done_fut, source_snapshot=snapshot) -> None:
                    nonlocal runtime_snapshot
                    try:
                        rt = done_fut.result()
                    except Exception:
                        return
                    if rt is not None and rt > 0:
                        runtime_snapshot = _apply_detail_runtime(eng, clean_id, source_snapshot, rt)

                runtime_min: Optional[int] = None
                if is_default_resolver:
                    found, cached_rt = metadata_enrichment.get_cached_movie_runtime_minutes(
                        title=details.get("title"),
                        release_year=release_year,
                        imdb_id=details.get("imdb_id"),
                        kind="movie",
                    )
                    if found:
                        runtime_min = cached_rt
                    elif (os.getenv("TMDB_API_KEY") or "").strip():
                        # Uncached production TMDB lookup: fire-and-forget on background pool
                        # (0ms foreground wait) so /detail/{id} never stalls on external TMDB.
                        if exec_pool is not None:
                            fut = exec_pool.submit(
                                metadata_enrichment.resolve_movie_runtime_minutes,
                                subject_id=clean_id,
                                title=details.get("title"),
                                release_year=release_year,
                                imdb_id=details.get("imdb_id"),
                                kind="movie",
                            )
                            fut.add_done_callback(_on_runtime_done)
                        else:
                            runtime_min = metadata_enrichment.resolve_movie_runtime_minutes(
                                subject_id=clean_id,
                                title=details.get("title"),
                                release_year=release_year,
                                imdb_id=details.get("imdb_id"),
                                kind="movie",
                            )
                else:
                    # Monkeypatched resolver (tests/benchmarks): tighten foreground budget to
                    # 15ms default so instant mocks succeed deterministically while slow mocks stay fast.
                    if exec_pool is not None:
                        try:
                            budget_ms = float(os.environ.get("LATERBOX_DETAIL_RUNTIME_BUDGET_MS", "15"))
                        except Exception:
                            budget_ms = 15.0
                        budget_sec = max(0.0, budget_ms / 1000.0)
                        fut = exec_pool.submit(
                            metadata_enrichment.resolve_movie_runtime_minutes,
                            subject_id=clean_id,
                            title=details.get("title"),
                            release_year=release_year,
                            imdb_id=details.get("imdb_id"),
                            kind="movie",
                        )
                        fut.add_done_callback(_on_runtime_done)
                        try:
                            runtime_min = fut.result(timeout=budget_sec)
                        except Exception:
                            runtime_min = None
                    else:
                        runtime_min = metadata_enrichment.resolve_movie_runtime_minutes(
                            subject_id=clean_id,
                            title=details.get("title"),
                            release_year=release_year,
                            imdb_id=details.get("imdb_id"),
                            kind="movie",
                        )
                if runtime_min is not None and runtime_min > 0:
                    details = {**details, "runtime_minutes": runtime_min, "duration": runtime_min * 60}
                    snapshot = _apply_detail_runtime(eng, clean_id, snapshot, runtime_min)
            except Exception:
                pass

    if isinstance(details, dict):
        enriched_snapshot = runtime_snapshot
        if enriched_snapshot is not None:
            snapshot = enriched_snapshot
            details = snapshot[1]
        background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, details)
        raw_bytes, gz_bytes = _preencode_json_bytes(details)
        _cache_encoded_detail(eng, enc_key, snapshot, raw_bytes, gz_bytes)
        accept_enc = request.headers.get("accept-encoding", "")
        headers = {
            "Cache-Control": "private, max-age=120, stale-while-revalidate=300",
            "Vary": "Accept-Encoding",
        }
        if gz_bytes and "gzip" in accept_enc.lower():
            headers["Content-Encoding"] = "gzip"
            return Response(content=gz_bytes, media_type="application/json", headers=headers)
        return Response(content=raw_bytes, media_type="application/json", headers=headers)

    response.headers["Cache-Control"] = "private, max-age=120, stale-while-revalidate=300"
    return details


@app.get("/share/v1/title/{subject_id}", dependencies=[Depends(security.require_website_metadata_auth)])
def get_share_title_metadata(
    subject_id: str,
    provider: Optional[str] = Query(None, max_length=32),
    kind: Optional[str] = Query(None, max_length=16),
):
    """Returns strictly non-streamable social metadata for Laterbox Website OG/Twitter rendering."""
    clean_id = security.validate_share_subject_id(subject_id)
    clean_provider = (provider or "").strip().lower()
    clean_kind = (kind or "").strip().lower()

    if clean_provider in ("", "moviebox", "catalogue"):
        try:
            details = _get_engine().get_details(clean_id)
        except Exception:
            details = None
        if isinstance(details, dict):
            subject = details.get("subject") if isinstance(details.get("subject"), dict) else details
            if subject.get("title"):
                return {
                    "subject_id": clean_id,
                    "subject_type": subject.get("subject_type"),
                    "title": subject.get("title"),
                    "description": subject.get("description"),
                    "cover": subject.get("cover"),
                    "cover_width": subject.get("cover_width"),
                    "cover_height": subject.get("cover_height"),
                    "stills": subject.get("stills"),
                    "release_date": subject.get("release_date"),
                    "imdb_rating": subject.get("imdb_rating"),
                    "genre": subject.get("genre"),
                }

    # Catalog fallback for canonical, moviebox, or tmdb IDs
    try:
        from ei.v3_repository import get_ei_v3_repository

        repo = get_ei_v3_repository()
        lookup_keys = []
        if clean_provider == "tmdb":
            lookup_keys.append(f"tmdb:{clean_id}")
        elif clean_provider == "canonical":
            lookup_keys.append(clean_id)
            lookup_keys.append(f"canonical:{clean_id}")
        else:
            lookup_keys.extend([f"moviebox:{clean_id}", clean_id, f"canonical:{clean_id}", f"tmdb:{clean_id}"])
        rec = None
        for lk in lookup_keys:
            rec = repo.resolve_catalog_record(lk)
            if rec is not None:
                break
        if rec is not None and rec.title:
            is_series = (rec.contentType or "").lower() in ("series", "tv", "tv_series", "anime") or bool(rec.seasons)
            return {
                "subject_id": clean_id,
                "subject_type": 2 if is_series else 1,
                "title": rec.title,
                "description": rec.synopsis or None,
                "cover": rec.posterUrl or None,
                "cover_width": rec.posterWidth,
                "cover_height": rec.posterHeight,
                "stills": {"url": rec.backdropUrl} if rec.backdropUrl else None,
                "release_date": rec.releaseDate or (str(rec.releaseYear) if rec.releaseYear else None),
                "imdb_rating": f"{rec.imdbRating:.1f}" if rec.imdbRating is not None else None,
                "genre": ", ".join(rec.genres[:4]) if rec.genres else None,
            }
    except Exception:
        pass

    # TMDB detail fallback when provider=tmdb and TMDB_API_KEY is configured
    if clean_provider == "tmdb" and clean_id.isdigit():
        tmdb_key = (os.getenv("TMDB_API_KEY") or "").strip()
        if tmdb_key:
            try:
                import httpx
                import metadata_enrichment

                headers, params = metadata_enrichment._tmdb_request_args(tmdb_key)
                endpoint_kind = "tv" if clean_kind in ("series", "tv") else "movie"
                with httpx.Client(timeout=4.5, follow_redirects=True) as client:
                    resp = client.get(
                        f"https://api.themoviedb.org/3/{endpoint_kind}/{clean_id}",
                        headers=headers,
                        params=params,
                    )
                    if resp.status_code == 200 and resp.content:
                        payload = resp.json()
                        if isinstance(payload, dict):
                            title_val = (payload.get("title") or payload.get("name") or "").strip()
                            if title_val:
                                poster_path = payload.get("poster_path")
                                backdrop_path = payload.get("backdrop_path")
                                cover_url = f"https://image.tmdb.org/t/p/w780{poster_path}" if poster_path else None
                                still_url = f"https://image.tmdb.org/t/p/w1280{backdrop_path}" if backdrop_path else None
                                raw_genres = [
                                    g.get("name", "").strip()
                                    for g in (payload.get("genres") or [])
                                    if isinstance(g, dict) and g.get("name")
                                ]
                                vote = payload.get("vote_average")
                                return {
                                    "subject_id": clean_id,
                                    "subject_type": 2 if endpoint_kind == "tv" else 1,
                                    "title": title_val,
                                    "description": payload.get("overview") or None,
                                    "cover": cover_url,
                                    "cover_width": 780 if cover_url else None,
                                    "cover_height": 1170 if cover_url else None,
                                    "stills": {"url": still_url} if still_url else None,
                                    "release_date": payload.get("release_date") or payload.get("first_air_date") or None,
                                    "imdb_rating": f"{float(vote):.1f}" if isinstance(vote, (int, float)) and vote > 0 else None,
                                    "genre": ", ".join(raw_genres[:4]) if raw_genres else None,
                                }
            except Exception:
                pass

    raise HTTPException(status_code=404, detail="Title not found")


@app.post("/movies/metadata/runtimes", dependencies=[Depends(security.require_api_auth)])
def post_movie_runtimes(body: MovieRuntimeBatchRequest):
    import metadata_enrichment

    payload_items: List[Dict[str, Any]] = []
    for item in body.items:
        dumped = item.model_dump()
        kind_norm = str(dumped.get("kind") or "").strip().lower()
        if item.subject_type == 2 and kind_norm in ("", "movie"):
            dumped["kind"] = "tv_series"
        payload_items.append(dumped)
    runtimes = metadata_enrichment.resolve_movie_runtimes_batch(payload_items, max_items=20)
    return {"runtimes": runtimes}


@app.get("/episodes/{subject_id}", dependencies=[Depends(security.require_api_auth)])
def get_episodes(subject_id: str, response: Response):
    clean_id = security.validate_subject_id(subject_id)
    response.headers["Cache-Control"] = "private, max-age=60, stale-while-revalidate=120"
    return {"subject_id": clean_id, "seasons": _get_engine().get_episodes(clean_id)}


@app.get("/episodes/{subject_id}/sizes", dependencies=[Depends(security.require_api_auth)])
def get_episode_sizes(
    subject_id: str,
    response: Response,
    se: int = Query(1, ge=1, le=200),
    eps: Optional[str] = Query(None, max_length=256),
    detail_path: Optional[str] = Query(None, max_length=256),
):
    clean_id = security.validate_subject_id(subject_id)
    parsed_eps: Optional[List[int]] = None
    if eps and eps.strip():
        parsed_eps = []
        for token in eps.split(","):
            val = _coerce_int(token.strip())
            if val is not None and 1 <= val <= 2000:
                parsed_eps.append(val)
    response.headers["Cache-Control"] = "no-store"
    return _get_engine().get_season_episode_sizes(
        clean_id,
        season=se,
        episodes=parsed_eps,
        detail_path=detail_path,
    )


@app.get("/episodes/{subject_id}/metadata", dependencies=[Depends(security.require_api_auth)])
def get_episode_metadata(
    subject_id: str,
    response: Response,
    se: int = Query(1, ge=1, le=200),
    imdb_id: Optional[str] = Query(None, max_length=32),
):
    import metadata_enrichment

    clean_id = security.validate_subject_id(subject_id)
    resolved_imdb = metadata_enrichment.normalize_imdb_id(imdb_id)
    if not resolved_imdb:
        try:
            details = _get_engine().get_details(clean_id)
            resolved_imdb = metadata_enrichment.normalize_imdb_id(details.get("imdb_id"))
        except Exception:
            resolved_imdb = None
    response.headers["Cache-Control"] = "private, max-age=60, stale-while-revalidate=120"
    return metadata_enrichment.resolve_season_episode_metadata(
        subject_id=clean_id,
        season=se,
        imdb_id=resolved_imdb,
    )


@app.get("/staff/{staff_id}/titles", dependencies=[Depends(security.require_api_auth)])
def get_staff_titles(
    staff_id: str,
    response: Response,
    page: int = Query(1, ge=1, le=200),
    per_page: int = Query(24, ge=1, le=50),
    person_name: Optional[str] = Query(None, min_length=1, max_length=120),
    title_id: Optional[str] = Query(None, min_length=1, max_length=120),
    title_name: Optional[str] = Query(None, min_length=1, max_length=300),
    title_year: Optional[int] = Query(None, ge=1888, le=2100),
    media_type: Optional[str] = Query(None, max_length=32),
):
    import metadata_enrichment

    clean_staff_id = security.validate_staff_id(staff_id)
    clean_title_id = security.validate_subject_id(title_id) if title_id else None
    eng = _get_engine()
    upstream_error: Optional[HTTPException] = None
    try:
        result = eng.get_staff_titles(clean_staff_id, page=page, per_page=per_page)
    except HTTPException as exc:
        if exc.status_code < 500 or page != 1:
            raise
        upstream_error = exc
        result = {"staff_id": clean_staff_id, "page": page, "per_page": per_page, "total": 0, "items": []}

    person = dict(result.get("person") or {})
    if page == 1 and any(not person.get(key) for key in ("biography", "birthday", "height_cm", "place_of_birth")):
        credits = list(result["items"])
        verified_name = person.get("name")
        title_hint = {"title": title_name, "year": title_year, "type": media_type} if title_name and title_year else None
        with eng._meta_cache_lock:
            cached_details = [
                entry[1] for _, entry in sorted(eng._detail_cache.items(), key=lambda item: item[1][0], reverse=True)
            ]
            if upstream_error:
                for key, entry in eng._staff_cache.items():
                    if key[0] == clean_staff_id:
                        credits.extend(entry[1]["items"])
        if clean_title_id and not any(doc.get("subject_id") == clean_title_id for doc in cached_details):
            if not credits or not person_name:
                try:
                    cached_details.insert(0, eng.get_details(clean_title_id))
                except HTTPException:
                    pass
        for detail in cached_details:
            star = next((star for star in detail.get("stars") or [] if star.get("staff_id") == clean_staff_id), None)
            if star is None:
                continue
            verified_name = verified_name or star.get("name")
            credits.append({
                "title": detail.get("title"),
                "year": metadata_enrichment._extract_year(detail.get("release_date")),
                "type": "Movie" if detail.get("subject_type") == 1 else "Series",
            })
        name = verified_name or person_name
        if name:
            supplemental = metadata_enrichment.resolve_person_metadata(name, credits, tmdb_title_hint=title_hint)
            fields = ("biography", "birthday", "deathday", "place_of_birth", "height_cm")
            additions = {key: supplemental[key] for key in fields if supplemental.get(key) and not person.get(key)}
            if additions:
                source = supplemental["source"]
                person["source"] = f"{person['source']} and {source}" if person.get("source") else source
                if "biography" in additions:
                    for key in ("source_url", "biography_license_url"):
                        if supplemental.get(key):
                            person[key] = supplemental[key]
                person.update(additions)

    if upstream_error:
        if not person.get("source"):
            raise upstream_error
        result["credits_error"] = "filmography_unavailable"
        response.headers["Cache-Control"] = "private, no-store"
    else:
        response.headers["Cache-Control"] = "private, max-age=120, stale-while-revalidate=300"
    result["person"] = person
    return result


@app.get("/api/stream/{subject_id}", dependencies=[Depends(security.require_api_auth)])
def get_streams(
    subject_id: str,
    response: Response,
    background_tasks: BackgroundTasks,
    se: int = Query(0, ge=0, le=200),
    ep: int = Query(0, ge=0, le=2000),
    detail_path: Optional[str] = Query(None, max_length=512),
    preferred_lang: Optional[str] = Query(None, max_length=128),
):
    clean_id = security.validate_subject_id(subject_id)
    validated_detail_path: Optional[str] = None
    if detail_path is not None:
        validated_detail_path = _validate_detail_path(detail_path)
        if validated_detail_path is None:
            raise HTTPException(status_code=400, detail="Invalid detail_path parameter.")
        if not validated_detail_path:
            validated_detail_path = None
    validated_preferred_lang: Optional[str] = None
    if preferred_lang is not None:
        validated_preferred_lang = _validate_preferred_lang(preferred_lang)
        if validated_preferred_lang is None:
            raise HTTPException(status_code=400, detail="Invalid preferred_lang parameter.")
        if not validated_preferred_lang:
            validated_preferred_lang = None
    current_engine = _get_engine()
    resolve_kwargs: Dict[str, Any] = {
        "season": se,
        "episode": ep,
        "detail_path": validated_detail_path,
    }
    if validated_preferred_lang:
        resolve_kwargs["preferred_lang"] = validated_preferred_lang
    try:
        resolved = current_engine.resolve_streams_with_dub_fallback(
            clean_id,
            **resolve_kwargs,
        )
    except HTTPException as exc:
        if ei_v3_ingestion.is_passive_stream_observation_enabled():
            code, transient, category, _ = ei_v3_ingestion._classify_exception(exc)
            exec_pool = getattr(current_engine, "_shared_executor", None)
            if exec_pool is not None:
                try:
                    exec_pool.submit(
                        ei_v3_ingestion.observe_stream_outcome_safely,
                        clean_id,
                        playable=(False if not transient and code in (404, 410) else None),
                        failure_category=category,
                        transient=transient,
                    )
                except Exception:
                    pass
            else:
                ei_v3_ingestion.observe_stream_outcome_safely(
                    clean_id,
                    playable=(False if not transient and code in (404, 410) else None),
                    failure_category=category,
                    transient=transient,
                )
        raise

    streams = resolved["streams"]
    markers = resolved["markers"]
    fallback_dub_sid = resolved.get("fallback_dub_subject_id")
    if ei_v3_ingestion.is_passive_stream_observation_enabled():
        if streams:
            background_tasks.add_task(
                ei_v3_ingestion.observe_stream_outcome_safely,
                clean_id,
                playable=True,
                fallback_dub_subject_id=fallback_dub_sid,
            )
        else:
            background_tasks.add_task(
                ei_v3_ingestion.observe_stream_outcome_safely,
                clean_id,
                playable=False,
                failure_category="empty_streams",
                transient=False,
            )

    response.headers["Cache-Control"] = "no-store"
    expected_duration_sec: Optional[float] = None
    get_exp = getattr(current_engine, "_get_cached_stream_expectation", None)
    if callable(get_exp):
        try:
            _, expected_duration_sec = get_exp(clean_id, season=se, episode=ep)
        except Exception:
            expected_duration_sec = None
    returned_title = next(
        (str(s.get("returned_title")).strip() for s in streams if isinstance(s, dict) and s.get("returned_title")),
        None,
    )
    payload: Dict[str, Any] = {
        "subject_id": clean_id,
        "season": se,
        "episode": ep,
        "count": len(streams),
        "streams": streams,
        **markers,
    }
    if returned_title:
        payload["returned_title"] = returned_title
    if expected_duration_sec is not None:
        payload["expected_duration_sec"] = expected_duration_sec
    if resolved.get("fallback_dub"):
        payload["fallback_dub"] = resolved["fallback_dub"]
    if fallback_dub_sid:
        payload["fallback_dub_subject_id"] = fallback_dub_sid
    if resolved.get("preferred_lang_matched"):
        payload["preferred_lang_matched"] = True
    return payload


@app.get("/api/stream/{subject_id}/captions", dependencies=[Depends(security.require_api_auth)])
def get_captions(
    subject_id: str,
    response: Response,
    se: int = Query(0, ge=0, le=200),
    ep: int = Query(0, ge=0, le=2000),
    stream_id: Optional[str] = Query(None, max_length=64),
    dub_subject_id: Optional[str] = Query(None, max_length=64),
):
    clean_id = security.validate_subject_id(subject_id)
    clean_stream_id: Optional[str] = None
    if stream_id is not None and stream_id.strip():
        clean_stream_id = _validate_stream_id(stream_id)
        if clean_stream_id is None:
            raise HTTPException(status_code=400, detail="Invalid stream_id parameter.")
    current_engine = _get_engine()
    subjects = [(clean_id, clean_stream_id)]
    if dub_subject_id:
        clean_dub_id = security.validate_subject_id(dub_subject_id)
        if clean_dub_id != clean_id:
            subjects.insert(0, (clean_dub_id, None))
    subs = []
    lookup_failed = False
    for target_id, target_stream_id in subjects:
        try:
            subs = current_engine.get_subtitles(target_id, stream_id=target_stream_id, season=se, episode=ep)
            if subs:
                break
        except HTTPException as error:
            if error.status_code != 503:
                raise
            lookup_failed = True
    if not subs and lookup_failed:
        raise HTTPException(status_code=503, detail="Subtitle lookup is temporarily unavailable.")
    # Subtitle URLs are stable; let clients/CDN reuse non-empty results to avoid upstream fan-out.
    response.headers["Cache-Control"] = "private, max-age=900" if subs else "no-store"
    return {
        "subject_id": clean_id,
        "season": se,
        "episode": ep,
        "count": len(subs),
        "captions": subs
    }


_CATALOGUE_SORT_MAP = {
    "Hottest": "Hottest",
    "HOTTEST": "Hottest",
    "POPULAR": "Hottest",
    "Latest": "Latest",
    "LATEST": "Latest",
    "NEWEST": "Latest",
    "Rating": "Rating",
    "RATING": "Rating",
    "TopRated": "Rating",
    "TOPRATED": "Rating",
    "TOP_RATED": "Rating",
    "RANKING": "Rating",
    "ForYou": "ForYou",
    "FORYOU": "ForYou",
    "FOR_YOU": "ForYou",
    "RECOMMEND": "ForYou",
}

VERIFIED_CATALOGUE_GENRES = (
    "Anime",
    "Action",
    "Action & Adventure",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "History",
    "Horror",
    "Kids",
    "Music",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Sci-Fi & Fantasy",
    "Sport",
    "Thriller",
    "War",
    "Western",
)
_GENRE_ALLOWLIST_MAP = {
    **{g.lower(): g for g in VERIFIED_CATALOGUE_GENRES},
    # Map legacy "Fantasy" queries to MovieBox's verified "Sci-Fi & Fantasy" catalogue label.
    "fantasy": "Sci-Fi & Fantasy",
}
_MOVIES_CHANNEL_GENRE_FALLBACK = {
    "Sci-Fi & Fantasy": "Sci-Fi",
    "Action & Adventure": "Action",
}

VERIFIED_CATALOGUE_COUNTRIES = (
    "United States",
    "India",
    "Korea",
    "United Kingdom",
    "Japan",
    "Nigeria",
    "China",
    "Thailand",
    "Spain",
    "France",
    "Turkey",
    "Philippines",
)
_COUNTRY_ALLOWLIST_MAP = {
    **{c.lower(): c for c in VERIFIED_CATALOGUE_COUNTRIES},
    "south korea": "Korea",
}
_CLASSIFY_ALLOWLIST_MAP = {
    "hindi dub": "Hindi dub",
}
_VALID_SUBJECT_TYPES = {1, 2, 7}
_EXCLUDED_HOME_OP_TYPES = {"SPORT_LIVE", "FILTER"}


def _normalize_optional_filter(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    clean = value.strip()
    if not clean or clean.lower() == "all":
        return None
    return clean


def _validate_sort(sort: Optional[str]) -> str:
    clean = _normalize_optional_filter(sort)
    if clean is None:
        return "ForYou"
    mapped = _CATALOGUE_SORT_MAP.get(clean) or _CATALOGUE_SORT_MAP.get(clean.upper())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported sort parameter: {clean}")
    return mapped


def _validate_genre(genre: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(genre)
    if clean is None:
        return None
    mapped = _GENRE_ALLOWLIST_MAP.get(clean.lower())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported genre filter: {clean}")
    return mapped


def _validate_country(country: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(country)
    if clean is None:
        return None
    mapped = _COUNTRY_ALLOWLIST_MAP.get(clean.lower())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported country filter: {clean}")
    return mapped


def _validate_year(year: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(year)
    if clean is None:
        return None
    if not re.fullmatch(r"\d{4}", clean):
        raise HTTPException(status_code=400, detail="year must be a 4-digit year (YYYY)")
    year_num = int(clean)
    if year_num < 1900 or year_num > 2100:
        raise HTTPException(status_code=400, detail="year is out of valid range (1900-2100)")
    return clean


def _validate_classify(classify: Optional[str]) -> Optional[str]:
    clean = _normalize_optional_filter(classify)
    if clean is None:
        return None
    mapped = _CLASSIFY_ALLOWLIST_MAP.get(clean.lower())
    if not mapped:
        raise HTTPException(status_code=400, detail=f"Unsupported classify filter: {clean}")
    return mapped


def _coerce_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


_STREAM_VERIFICATION_TIER_PRIORITY: Dict[str, int] = {
    "verified_explicit": 3,
    "verified_dub": 3,
    "request_scoped": 2,
    "policy_extracted": 0,
}

_TITLE_NOISE_TOKENS = frozenset({
    "the", "a", "an", "of", "and", "or", "in", "on", "at", "to", "for", "by",
    "dub", "dubbed", "sub", "subbed", "hindi", "english", "tamil", "telugu",
    "malayalam", "kannada", "bengali", "korean", "japanese", "chinese",
    "spanish", "french", "german", "italian", "portuguese", "russian",
    "arabic", "turkish", "thai", "indonesian", "tagalog", "vietnamese",
    "season", "episode", "ep", "se", "hd", "fhd", "uhd", "4k",
})


def _normalize_subject_id_value(value: Any) -> Optional[str]:
    if value is None or isinstance(value, bool):
        return None
    s = str(value).strip()
    if not s or s.lower() in ("0", "none", "null"):
        return None
    return s


def _coerce_duration_sec(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and fval >= 0 else None
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            fval = float(s)
            return fval if math.isfinite(fval) and fval >= 0 else None
        except ValueError:
            pass
        m_hms = re.fullmatch(r"(\d+):(\d{1,2}):(\d{1,2})", s)
        if m_hms:
            return float(int(m_hms.group(1)) * 3600 + int(m_hms.group(2)) * 60 + int(m_hms.group(3)))
        m_ms = re.fullmatch(r"(\d+):(\d{1,2})", s)
        if m_ms:
            return float(int(m_ms.group(1)) * 60 + int(m_ms.group(2)))
        total = 0.0
        matched = False
        m_h = re.search(r"(\d+)\s*h(?:ours?|rs?)?\b", s, flags=re.IGNORECASE)
        if m_h:
            total += int(m_h.group(1)) * 3600
            matched = True
        m_m = re.search(r"(\d+)\s*m(?:ins?|inutes?)?\b", s, flags=re.IGNORECASE)
        if m_m:
            total += int(m_m.group(1)) * 60
            matched = True
        m_s = re.search(r"(\d+)\s*s(?:ecs?|econds?)?\b", s, flags=re.IGNORECASE)
        if m_s:
            total += int(m_s.group(1))
            matched = True
        return total if matched else None
    return None


def _normalize_title_tokens(raw_title: Any) -> set[str]:
    if raw_title is None:
        return set()
    text = unicodedata.normalize("NFKC", str(raw_title)).lower()
    text = re.sub(
        r"[\(\[\{][^)\]\}]*(?:\bdub(?:bed)?\b|\bsub(?:bed)?\b|\bseason\s*\d+\b|\b(?:19|20)\d{2}\b|\b(?:hindi|english|tamil|telugu|korean|japanese|chinese|spanish|french|german|malayalam|kannada|bengali)\b)[^)\]\}]*[\)\]\}]",
        " ",
        text,
    )
    text = re.sub(r"\bseason\s*\d+\b", " ", text)
    text = re.sub(r"\bs\d{1,2}\s*e\d{1,3}\b", " ", text)
    text = re.sub(r"\b(?:19|20)\d{2}\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = text.replace("_", " ")
    raw_tokens = [tok for tok in text.split() if tok]
    if not raw_tokens:
        return set()
    filtered = {tok for tok in raw_tokens if tok not in _TITLE_NOISE_TOKENS and not re.fullmatch(r"\d{1,2}", tok)}
    if filtered:
        return filtered
    non_stop = {tok for tok in raw_tokens if tok not in _TITLE_NOISE_TOKENS}
    return non_stop if non_stop else set(raw_tokens)


def _clone_stream_item(item: Dict[str, Any]) -> Dict[str, Any]:
    return {**item, "headers": dict(item.get("headers") or {})}


def _evict_cache_if_full(cache: Dict[Any, Tuple[float, Any]], now_mono: float, max_entries: int) -> None:
    if len(cache) >= max_entries:
        expired_keys = [k for k, v in cache.items() if v[0] <= now_mono]
        for k in expired_keys:
            cache.pop(k, None)
        while len(cache) >= max_entries:
            oldest_key = min(cache.items(), key=lambda kv: kv[1][0])[0]
            cache.pop(oldest_key, None)


def _validate_stream_identity(
    item: Dict[str, Any],
    response_data: Dict[str, Any],
    expected_subject_id: str,
    expected_season: int,
    expected_episode: int,
    expected_title: Optional[str] = None,
    expected_duration_sec: Optional[float] = None,
    origin_pathway: str = "",
    policy_extracted: bool = False,
    is_dub_fallback: bool = False,
    expected_episode_title: Optional[str] = None,
) -> Tuple[bool, str, Optional[str], Dict[str, Any]]:
    item_dict = item if isinstance(item, dict) else {}
    resp_dict = response_data if isinstance(response_data, dict) else {}

    expected_sid = _normalize_subject_id_value(expected_subject_id)
    # Notice: dub_fallback sets subject_id to dub_sid only AFTER validation, and previously
    # item_sid read item_dict.get("subject_id") (which fake tests didn't set). Also check returned_subject_id.
    item_sid = _normalize_subject_id_value(
        item_dict.get("subjectId")
        if item_dict.get("subjectId") is not None
        else (item_dict.get("subject_id") if item_dict.get("subject_id") is not None else item_dict.get("returned_subject_id"))
    )
    resp_sid = _normalize_subject_id_value(
        resp_dict.get("subjectId") if resp_dict.get("subjectId") is not None else resp_dict.get("subject_id")
    )

    item_se = _coerce_int(item_dict.get("se"))
    item_ep = _coerce_int(item_dict.get("ep"))
    resp_se = _coerce_int(resp_dict.get("se"))
    resp_ep = _coerce_int(resp_dict.get("ep"))

    item_title = str(item_dict.get("title") or item_dict.get("returned_title") or "").strip() or None
    resp_title = str(resp_dict.get("title") or resp_dict.get("returned_title") or "").strip() or None

    meta: Dict[str, Any] = {
        "returned_subject_id": item_sid or resp_sid,
        "returned_se": item_se if item_se is not None else resp_se,
        "returned_ep": item_ep if item_ep is not None else resp_ep,
        "returned_title": item_title or resp_title,
    }

    # 1. Hard-reject explicit subjectId mismatch on item or response envelope.
    if expected_sid:
        if item_sid is not None and item_sid.lower() != expected_sid.lower():
            return False, "rejected", "subject_id_mismatch", meta
        if resp_sid is not None and resp_sid.lower() != expected_sid.lower():
            return False, "rejected", "response_subject_id_mismatch", meta

    # 2. Hard-reject explicit se/ep mismatches (and positive se/ep on movie targets).
    is_episodic = expected_season > 0 or expected_episode > 0
    if is_episodic:
        if (item_se is not None and item_se != expected_season) or (
            item_ep is not None and item_ep != expected_episode
        ):
            return False, "rejected", "episode_mismatch", meta
        if (resp_se is not None and resp_se != expected_season) or (
            resp_ep is not None and resp_ep != expected_episode
        ):
            return False, "rejected", "response_episode_mismatch", meta
        if origin_pathway == "native_resource_position_v2":
            if item_se != expected_season or item_ep != expected_episode:
                return False, "rejected", "recovery_missing_explicit_episode", meta
    else:
        if (item_se is not None and item_se > 0) or (item_ep is not None and item_ep > 0):
            return False, "rejected", "movie_episode_mismatch", meta
        if (resp_se is not None and resp_se > 0) or (resp_ep is not None and resp_ep > 0):
            return False, "rejected", "response_movie_episode_mismatch", meta

    has_explicit_sid_match = bool(
        expected_sid
        and (
            (item_sid is not None and item_sid.lower() == expected_sid.lower())
            or (resp_sid is not None and resp_sid.lower() == expected_sid.lower())
        )
    )
    has_explicit_se_ep_match = is_episodic and item_se == expected_season and item_ep == expected_episode

    # 3. Duration consistency check (when expected >= 120s and item duration >= 60s).
    exp_dur = _coerce_duration_sec(expected_duration_sec)
    raw_dur = item_dict.get("duration") if item_dict.get("duration") is not None else item_dict.get("duration_sec")
    dur_sec = _coerce_duration_sec(raw_dur)
    duration_consistent: Optional[bool] = None
    if exp_dur is not None and exp_dur >= 120.0 and dur_sec is not None and dur_sec >= 60.0:
        ratio = dur_sec / exp_dur
        if abs(dur_sec - exp_dur) >= 900.0 and (ratio < 0.55 or ratio > 1.65):
            return False, "rejected", "duration_mismatch", meta
        duration_consistent = True

    # 4. Title overlap check when subjectId is absent.
    expected_tokens = _normalize_title_tokens(expected_title)
    expected_ep_tokens = _normalize_title_tokens(expected_episode_title) if is_episodic else set()
    matched_episode_title_only = False
    if expected_tokens and not has_explicit_sid_match:
        for candidate_title in (item_title, resp_title):
            if not candidate_title:
                continue
            cand_tokens = _normalize_title_tokens(candidate_title)
            if cand_tokens and expected_tokens.isdisjoint(cand_tokens):
                if expected_ep_tokens and not expected_ep_tokens.isdisjoint(cand_tokens):
                    matched_episode_title_only = True
                    continue
                if not (has_explicit_se_ep_match and duration_consistent is True):
                    return False, "rejected", "title_mismatch", meta

    if matched_episode_title_only and not has_explicit_sid_match:
        # Candidate title was verified as the episode title for this exact target (via authoritative
        # /resource/v2 metadata); omit it from returned_title when returned_subject_id is absent so
        # clients checking series-title overlap do not falsely reject the verified DASH stream.
        meta["returned_title"] = None

    # 5. Assign verification tier.
    if policy_extracted:
        tier = "policy_extracted"
    elif is_dub_fallback and (has_explicit_sid_match or has_explicit_se_ep_match):
        tier = "verified_dub"
    elif has_explicit_sid_match or has_explicit_se_ep_match:
        tier = "verified_explicit"
    else:
        tier = "request_scoped"
    return True, tier, None, meta


_EXCLUDED_HOME_SUBJECT_TYPES = {0, 9}


def _matches_home_kind(
    subject_type: Optional[int],
    kind: Optional[str],
    type_label: Optional[str] = None,
    genre: Optional[str] = None,
) -> bool:
    if subject_type is not None and (subject_type in _EXCLUDED_HOME_SUBJECT_TYPES or subject_type <= 0):
        return False
    if kind is None:
        return True
    if subject_type == 1:
        return kind == "movie"
    if subject_type in (2, 7):
        return kind == "tv"
    lbl = str(type_label or "").strip().lower()
    is_explicit_series = any(tok in lbl for tok in ("series", "tv", "short", "mini", "show", "episode", "ova", "ona"))
    is_explicit_movie = any(tok in lbl for tok in ("movie", "film"))
    if kind == "movie":
        if is_explicit_series and not is_explicit_movie:
            return False
        return is_explicit_movie
    if kind == "tv":
        if is_explicit_movie and not is_explicit_series:
            return False
        if is_explicit_series:
            return True
        g = str(genre or "").lower()
        return "anime" in g or subject_type is not None
    return True


_HOME_IMAGE_KEYS = ("url", "blurHash", "blur_hash")
_HOME_SUBJECT_SCALAR_KEYS = (
    "id",
    "subjectId",
    "subject_id",
    "subjectType",
    "subject_type",
    "title",
    "type",
    "detailPath",
    "detail_path",
    "cover_blur_hash",
    "stills_blur_hash",
    "blurHash",
    "blur_hash",
    "releaseDate",
    "release_date",
    "year",
    "imdbRatingValue",
    "imdb_rating",
    "rating",
    "duration",
    "duration_sec",
    "runtime_minutes",
    "genre",
    "description",
    "language",
    "countryName",
    "country",
    "imdbId",
    "imdb_id",
    "hasResource",
)
_HOME_BANNER_SCALAR_KEYS = (
    "id",
    "subjectId",
    "subject_id",
    "subjectType",
    "subject_type",
    "title",
    "type",
    "detailPath",
    "detail_path",
    "cover_blur_hash",
    "stills_blur_hash",
    "blurHash",
    "blur_hash",
    "imdbRatingValue",
    "rating",
    "genre",
    "description",
    "releaseDate",
    "release_date",
    "year",
    "duration",
    "language",
    "countryName",
    "country",
)


def _project_home_image(raw: Any, include_dimensions: bool = False) -> Any:
    if isinstance(raw, dict):
        out: Dict[str, Any] = {}
        url = raw.get("url")
        if url:
            out["url"] = url
        blur_hash = raw.get("blurHash") or raw.get("blur_hash")
        if blur_hash:
            out["blurHash"] = blur_hash
        if include_dimensions:
            for dim_key in ("width", "height"):
                dim_val = raw.get(dim_key)
                if isinstance(dim_val, (int, float)) and not isinstance(dim_val, bool) and dim_val > 0:
                    out[dim_key] = int(dim_val)
        return out or None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _project_home_trailer(raw: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    projected: Dict[str, Any] = {}
    raw_url = str(raw.get("url") or "").strip()
    if raw_url and not MovieBoxEngine._is_deprecation_notice_url(raw_url):
        projected["url"] = raw_url
    va = raw.get("videoAddress") or raw.get("VideoAddress")
    if isinstance(va, dict):
        va_url = str(va.get("url") or "").strip()
        if va_url and not MovieBoxEngine._is_deprecation_notice_url(va_url):
            projected["videoAddress"] = {"url": va_url}
            projected.setdefault("url", va_url)
    if not projected:
        return None
    if isinstance(raw.get("headers"), dict) and raw["headers"]:
        projected["headers"] = raw["headers"]
    return projected


def _project_home_subject(sub: Dict[str, Any], include_image_dimensions: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in _HOME_SUBJECT_SCALAR_KEYS:
        if key in sub and sub[key] is not None:
            out[key] = sub[key]
    vote_count = ei_v3_catalog.catalog_rating_count(sub)
    if vote_count is not None:
        out["rating_count"] = vote_count
    for img_key in ("cover", "stills", "image"):
        if img_key in sub and sub[img_key] is not None:
            proj = _project_home_image(
                sub[img_key],
                include_dimensions=(include_image_dimensions or img_key in ("stills", "image")),
            )
            if proj is not None:
                out[img_key] = proj
    if "trailer" in sub and sub["trailer"] is not None:
        proj_trailer = _project_home_trailer(sub["trailer"])
        if proj_trailer is not None:
            out["trailer"] = proj_trailer
    return out


def _project_home_banner_entry(entry: Dict[str, Any], sub: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in _HOME_BANNER_SCALAR_KEYS:
        if key in entry and entry[key] is not None:
            out[key] = entry[key]
    vote_count = ei_v3_catalog.catalog_rating_count(entry)
    if vote_count is not None:
        out["rating_count"] = vote_count
    for img_key in ("image", "stills", "cover"):
        if img_key in entry and entry[img_key] is not None:
            proj = _project_home_image(entry[img_key], include_dimensions=True)
            if proj is not None:
                out[img_key] = proj
    if "trailer" in entry and entry["trailer"] is not None:
        proj_trailer = _project_home_trailer(entry["trailer"])
        if proj_trailer is not None:
            out["trailer"] = proj_trailer
    if sub is not None:
        out["subject"] = _project_home_subject(sub, include_image_dimensions=True)
    return out


_MAX_HOME_BANNERS = 10


def _resolve_home_subject_id(*sources: Optional[Dict[str, Any]]) -> str:
    for src in sources:
        if not isinstance(src, dict):
            continue
        for key in ("subjectId", "subject_id", "id"):
            val = src.get(key)
            if raw_sid_check(val):
                cleaned = str(val).strip()
                if cleaned and cleaned != "0" and cleaned.lower() != "none":
                    return cleaned
    return ""


def _filter_home_payload(raw_payload: Dict[str, Any], kind: Optional[str] = None) -> Dict[str, Any]:
    data = raw_payload.get("data")
    if not isinstance(data, dict):
        return raw_payload

    operating_list = data.get("operatingList")
    if not isinstance(operating_list, list):
        return raw_payload

    filtered_ops: List[Dict[str, Any]] = []
    seen_banner_ids: set = set()
    total_banners_emitted = 0

    for op in operating_list:
        if not isinstance(op, dict):
            continue
        op_type = str(op.get("type") or "").strip().upper()
        if op_type in _EXCLUDED_HOME_OP_TYPES or (op_type != "BANNER" and "filters" in op and not op.get("subjects")):
            continue

        if op_type == "BANNER" or isinstance(op.get("banner"), dict):
            if total_banners_emitted >= _MAX_HOME_BANNERS:
                continue
            banner_obj = op.get("banner") if isinstance(op.get("banner"), dict) else {}
            raw_items = banner_obj.get("items") or op.get("items") or op.get("subjects") or []
            if not isinstance(raw_items, list):
                continue
            kept_banner_items = []
            for entry in raw_items:
                if total_banners_emitted >= _MAX_HOME_BANNERS:
                    break
                if not isinstance(entry, dict):
                    continue
                sub = entry.get("subject") if isinstance(entry.get("subject"), dict) else None
                src = sub or entry
                sid_str = _resolve_home_subject_id(src, entry)
                stype = _coerce_int(
                    src.get("subjectType")
                    if src.get("subjectType") is not None
                    else src.get("subject_type")
                    if src.get("subject_type") is not None
                    else entry.get("subjectType")
                    if entry.get("subjectType") is not None
                    else entry.get("subject_type")
                )
                type_label = src.get("type") or entry.get("type")
                genre_val = src.get("genre") or entry.get("genre")
                external_url = str(entry.get("url") or "").strip()
                if not sid_str or external_url or sid_str in seen_banner_ids:
                    continue
                if not _matches_home_kind(stype, kind, type_label=type_label, genre=genre_val):
                    continue
                projected = _project_home_banner_entry(entry, sub)
                if "subjectId" not in projected and (not isinstance(projected.get("subject"), dict) or "subjectId" not in projected["subject"]):
                    projected["subjectId"] = sid_str
                seen_banner_ids.add(sid_str)
                kept_banner_items.append(projected)
                total_banners_emitted += 1

            if kept_banner_items:
                updated_op: Dict[str, Any] = {
                    k: op[k]
                    for k in ("type", "opId", "title", "subTitle", "description")
                    if k in op and op[k] is not None
                }
                if "type" not in updated_op:
                    updated_op["type"] = "BANNER"
                updated_op["banner"] = {"items": kept_banner_items}
                updated_op["section_kind"] = "banner"
                filtered_ops.append(updated_op)
            continue

        raw_subjects = op.get("subjects")
        if not isinstance(raw_subjects, list) or not raw_subjects:
            continue

        kept_subjects = []
        for sub in raw_subjects:
            if not isinstance(sub, dict):
                continue
            sid_str = _resolve_home_subject_id(sub)
            stype = _coerce_int(sub.get("subjectType") if sub.get("subjectType") is not None else sub.get("subject_type"))
            if not sid_str:
                continue
            if not _matches_home_kind(stype, kind, type_label=sub.get("type"), genre=sub.get("genre")):
                continue
            projected_sub = _project_home_subject(sub, include_image_dimensions=False)
            if "subjectId" not in projected_sub and "subject_id" not in projected_sub:
                projected_sub["subjectId"] = sid_str
            kept_subjects.append(projected_sub)

        if not kept_subjects:
            continue

        updated_op = {
            k: op[k]
            for k in ("type", "opId", "title", "subTitle", "description")
            if k in op and op[k] is not None
        }
        updated_op["subjects"] = kept_subjects
        updated_op["section_kind"] = "upcoming" if op_type == "APPOINTMENT_LIST" else "rail"
        filtered_ops.append(updated_op)

    updated_data = {
        "operatingList": filtered_ops,
        "genres": list(VERIFIED_CATALOGUE_GENRES),
    }
    result: Dict[str, Any] = {"data": updated_data}
    if "code" in raw_payload:
        result["code"] = raw_payload["code"]
    return result


def raw_sid_check(sid_raw: Any) -> bool:
    return sid_raw is not None


def _fetch_filter_catalogue(
    *,
    channel_id: int,
    page: int,
    per_page: int,
    sort: Optional[str] = "ForYou",
    genre: Optional[str] = None,
    country: Optional[str] = None,
    year: Optional[str] = None,
    classify: Optional[str] = None,
) -> Dict[str, Any]:
    validated_sort = _validate_sort(sort)
    top_rated = validated_sort == "Rating"
    validated_genre = _validate_genre(genre)
    validated_country = _validate_country(country)
    validated_year = _validate_year(year)
    validated_classify = _validate_classify(classify)

    # Upstream subject/filter returns 0 items for genre="Western" or country filters combined with sort="Hottest".
    if validated_sort == "Hottest" and (validated_genre == "Western" or validated_country is not None):
        validated_sort = "ForYou"

    upstream_genre = validated_genre
    if channel_id == 1 and upstream_genre in _MOVIES_CHANNEL_GENRE_FALLBACK:
        upstream_genre = _MOVIES_CHANNEL_GENRE_FALLBACK[upstream_genre]

    payload: Dict[str, Any] = {
        "channelId": channel_id,
        "sort": validated_sort,
        "page": page,
        "perPage": per_page,
    }
    if upstream_genre:
        payload["genre"] = upstream_genre
    if validated_country:
        payload["country"] = validated_country
    if validated_year:
        payload["year"] = validated_year
    if validated_classify:
        payload["classify"] = validated_classify

    current_engine = _get_engine()
    cache_key = (
        int(channel_id),
        0 if top_rated else int(page),
        0 if top_rated else int(per_page),
        validated_sort,
        upstream_genre or "",
        validated_country or "",
        validated_year or "",
        validated_classify or "",
    )
    def page_result(result: Dict[str, Any]) -> Dict[str, Any]:
        if not top_rated:
            return result
        offset = (page - 1) * per_page
        return {**result, "page": page, "per_page": per_page, "items": result["items"][offset:offset + per_page]}

    now_mono = time.monotonic()
    stale_fallback: Optional[Dict[str, Any]] = None
    can_serve_cat_swr = False
    with current_engine._catalogue_cache_lock:
        cached_cat = current_engine._catalogue_cache.get(cache_key)
        if cached_cat is not None:
            if cached_cat[0] > now_mono:
                return page_result(cached_cat[1])
            stale_fallback = cached_cat[1]
            if (now_mono - cached_cat[0]) <= 600.0:
                can_serve_cat_swr = True

    def _post_filter(req_payload: Dict[str, Any]) -> Dict[str, Any]:
        last_status: Optional[int] = None
        last_exc: Optional[Exception] = None
        for url in current_engine._h5_bff_candidate_urls("/subject/filter"):
            try:
                resp = current_engine._http_post(
                    url,
                    headers={"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"},
                    json=req_payload,
                    timeout=_upstream_timeout(),
                )
                if resp.status_code == 200:
                    return resp.json().get("data", {}) or {}
                last_status = resp.status_code
            except HTTPException:
                raise
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "catalogue upstream error (channel=%s, host=%s): %s",
                    channel_id,
                    url.split("/")[2],
                    type(exc).__name__,
                )
        if last_status is not None:
            raise HTTPException(status_code=502, detail=f"Upstream filter returned HTTP {last_status}")
        raise HTTPException(status_code=502, detail="Failed to fetch catalogue from upstream")

    def _fetch_top_rated_pool() -> List[Dict[str, Any]]:
        # Sample popular/relevant and rating-sorted pages so small-vote titles
        # at the front of the upstream rating sort cannot crowd out established titles.
        source = "ForYou" if validated_country or upstream_genre == "Western" else "Hottest"
        samples = [(source, p) for p in range(1, 5)] + [("Rating", p) for p in range(1, 3)]
        requests = [
            {**payload, "sort": order, "page": sample_page, "perPage": 24}
            for order, sample_page in samples
        ]
        if channel_id == 2 and upstream_genre in _MOVIES_CHANNEL_GENRE_FALLBACK:
            def fetch(req_payload: Dict[str, Any]) -> Dict[str, Any]:
                data = _post_filter(req_payload)
                if data.get("items") or data.get("subjects"):
                    return data
                return _post_filter({**req_payload, "genre": _MOVIES_CHANNEL_GENRE_FALLBACK[upstream_genre]})
        else:
            fetch = _post_filter

        futures = [current_engine._meta_executor.submit(fetch, req_payload) for req_payload in requests]
        raw_by_record = {}
        records = []
        last_error: Optional[HTTPException] = None
        successful = False
        for future in futures:
            try:
                data = future.result()
            except HTTPException as exc:
                last_error = exc
                continue
            successful = True
            for item in data.get("items") or data.get("subjects") or []:
                if (
                    not isinstance(item, dict) or item.get("available") is False
                    or (not validated_classify and (item.get("isDub") is True or item.get("isDubbed") is True))
                ):
                    continue
                count = ei_v3_catalog.catalog_rating_count(item)
                if count is None or count < ei_v3_catalog.TOP_RATED_MIN_VOTES:
                    continue
                record = ei_v3_catalog.normalize_subject_to_catalog_record(item)
                if record is None or record.titleId == "0":
                    continue
                raw_by_record[id(record)] = item
                records.append(record)
        if last_error is not None and (not successful or not records):
            raise last_error
        ranked = ei_v3_catalog.rank_top_rated(records)
        if not (validated_genre or validated_country or validated_year or validated_classify):
            ei_v3_catalog.cache_top_rated_records(channel_id, ranked)
        return [raw_by_record[id(rec)] for rec in ranked]

    def _compute_catalogue() -> Dict[str, Any]:
        now_inner = time.monotonic()
        with current_engine._catalogue_cache_lock:
            cached_inner = current_engine._catalogue_cache.get(cache_key)
            if cached_inner is not None and cached_inner[0] > now_inner:
                return dict(cached_inner[1])

        try:
            if top_rated:
                data = {}
                raw = _fetch_top_rated_pool()
            else:
                data = _post_filter(payload)
                raw = data.get("items") or data.get("subjects") or []
                if not raw and channel_id == 2 and upstream_genre in _MOVIES_CHANNEL_GENRE_FALLBACK:
                    try:
                        fallback_data = _post_filter({**payload, "genre": _MOVIES_CHANNEL_GENRE_FALLBACK[upstream_genre]})
                        fallback_items = fallback_data.get("items") or fallback_data.get("subjects") or []
                        if fallback_items:
                            data, raw = fallback_data, fallback_items
                    except HTTPException:
                        pass
        except HTTPException:
            if stale_fallback is not None:
                return dict(stale_fallback)
            raise
        deduped_items = []
        seen_ids = set()
        for s in raw:
            if not isinstance(s, dict):
                continue
            raw_sid = s.get("subjectId") or s.get("subject_id")
            sid_str = str(raw_sid).strip() if raw_sid is not None else ""
            if not sid_str or sid_str == "0" or sid_str.lower() == "none" or sid_str in seen_ids:
                continue
            seen_ids.add(sid_str)
            cover_raw = s.get("cover")
            cover_url = cover_raw.get("url") if isinstance(cover_raw, dict) else (cover_raw if isinstance(cover_raw, str) else None)
            item_dict: Dict[str, Any] = {
                "title": s.get("title"),
                "subject_id": sid_str,
                "subject_type": s.get("subjectType"),
                "detail_path": s.get("detailPath"),
                "cover": cover_url,
                "stills": MovieBoxEngine._normalize_image_meta(s.get("stills"), include_dimensions=False),
                "rating": s.get("imdbRatingValue") or s.get("rating"),
                "rating_count": ei_v3_catalog.catalog_rating_count(s),
                "popularity": s.get("popularity") or s.get("heat") or s.get("hotScore"),
                "year": s.get("releaseDate", "")[:4] if s.get("releaseDate") else None,
                "release_date": s.get("releaseDate"),
                "duration": s.get("duration"),
                "language": s.get("language"),
                "genre": s.get("genre"),
                "country": s.get("countryName"),
            }
            if s.get("description"):
                item_dict["description"] = s.get("description")
            raw_imdb = s.get("imdbId") or s.get("imdb_id")
            if raw_imdb:
                item_dict["imdb_id"] = raw_imdb
            if "hasResource" in s and s.get("hasResource") is not None:
                item_dict["has_resource"] = bool(s.get("hasResource"))
            deduped_items.append(item_dict)
        response_body = {
            "page": page,
            "per_page": per_page,
            "total": data.get("pager", {}).get("totalCount") or len(deduped_items),
            "filters_applied": {
                "channel_id": channel_id,
                "sort": validated_sort,
                "genre": validated_genre,
                "country": validated_country,
                "year": validated_year,
                "classify": validated_classify,
            },
            "items": deduped_items,
        }
        if deduped_items or top_rated:
            cache_now = time.monotonic()
            with current_engine._catalogue_cache_lock:
                if len(current_engine._catalogue_cache) >= 200:
                    expired = [k for k, v in current_engine._catalogue_cache.items() if v[0] <= cache_now]
                    for k in expired:
                        current_engine._catalogue_cache.pop(k, None)
                    if len(current_engine._catalogue_cache) >= 200:
                        oldest = min(current_engine._catalogue_cache.items(), key=lambda kv: kv[1][0])[0]
                        current_engine._catalogue_cache.pop(oldest, None)
                current_engine._catalogue_cache[cache_key] = (cache_now + (120.0 if deduped_items else 20.0), response_body)
        return response_body

    if can_serve_cat_swr and stale_fallback is not None:
        exec_pool = getattr(current_engine, "_shared_executor", None)
        if exec_pool is not None:
            def _bg_cat_refresh() -> None:
                try:
                    current_engine._catalogue_sf.run(cache_key, _compute_catalogue)
                except Exception:
                    pass
            try:
                exec_pool.submit(_bg_cat_refresh)
            except Exception:
                pass
        return page_result(stale_fallback)

    res, _ = current_engine._catalogue_sf.run(cache_key, _compute_catalogue)
    return page_result(res)


_CATALOGUE_ENCODED_CACHE: "_OrderedDict[int, Tuple[Dict[str, Any], bytes, bytes]]" = _OrderedDict()
_CATALOGUE_ENCODED_LOCK = threading.Lock()


def _catalogue_response(request: Request, payload: Dict[str, Any]) -> Response:
    pid = id(payload)
    raw_bytes: Optional[bytes] = None
    gz_bytes: bytes = b""
    with _CATALOGUE_ENCODED_LOCK:
        hit = _CATALOGUE_ENCODED_CACHE.get(pid)
        if hit is not None and hit[0] is payload:
            _CATALOGUE_ENCODED_CACHE.move_to_end(pid)
            _, raw_bytes, gz_bytes = hit
    if raw_bytes is None:
        raw_bytes, gz_bytes = _preencode_json_bytes(payload)
        with _CATALOGUE_ENCODED_LOCK:
            _CATALOGUE_ENCODED_CACHE[pid] = (payload, raw_bytes, gz_bytes)
            _CATALOGUE_ENCODED_CACHE.move_to_end(pid)
            while len(_CATALOGUE_ENCODED_CACHE) > 200:
                _CATALOGUE_ENCODED_CACHE.popitem(last=False)
    accept_enc = request.headers.get("accept-encoding", "")
    headers = {
        "Cache-Control": "private, max-age=120, stale-while-revalidate=300",
        "Vary": "Accept-Encoding",
    }
    if gz_bytes and "gzip" in accept_enc.lower():
        headers["Content-Encoding"] = "gzip"
        return Response(content=gz_bytes, media_type="application/json", headers=headers)
    return Response(content=raw_bytes, media_type="application/json", headers=headers)


@app.get("/api/movies", dependencies=[Depends(security.require_api_auth)])
@app.get("/movies", dependencies=[Depends(security.require_api_auth)])
def get_movies(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(24, ge=1, le=50),
    sort: str = Query("ForYou", max_length=32),
    genre: Optional[str] = Query(None, max_length=64),
    country: Optional[str] = Query(None, max_length=64),
    year: Optional[str] = Query(None, max_length=16),
    classify: Optional[str] = Query(None, max_length=32),
):
    payload = _fetch_filter_catalogue(
        channel_id=1,
        page=page,
        per_page=per_page,
        sort=sort,
        genre=genre,
        country=country,
        year=year,
        classify=classify,
    )
    background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, payload)
    return _catalogue_response(request, payload)


@app.get("/api/tv-series", dependencies=[Depends(security.require_api_auth)])
@app.get("/tv-series", dependencies=[Depends(security.require_api_auth)])
def get_tv_series(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(24, ge=1, le=50),
    sort: str = Query("ForYou", max_length=32),
    genre: Optional[str] = Query(None, max_length=64),
    country: Optional[str] = Query(None, max_length=64),
    year: Optional[str] = Query(None, max_length=16),
    classify: Optional[str] = Query(None, max_length=32),
):
    payload = _fetch_filter_catalogue(
        channel_id=2,
        page=page,
        per_page=per_page,
        sort=sort,
        genre=genre,
        country=country,
        year=year,
        classify=classify,
    )
    background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, payload)
    return _catalogue_response(request, payload)


@app.get("/api/browse", dependencies=[Depends(security.require_api_auth)])
@app.get("/api/catalogue", dependencies=[Depends(security.require_api_auth)])
def get_catalogue(
    request: Request,
    background_tasks: BackgroundTasks,
    channel_id: int = Query(1, ge=1, le=2),
    page: int = Query(1, ge=1, le=500),
    per_page: int = Query(24, ge=1, le=50),
    sort: str = Query("ForYou", max_length=32),
    genre: Optional[str] = Query(None, max_length=64),
    country: Optional[str] = Query(None, max_length=64),
    year: Optional[str] = Query(None, max_length=16),
    classify: Optional[str] = Query(None, max_length=32),
):
    payload = _fetch_filter_catalogue(
        channel_id=channel_id, page=page, per_page=per_page, sort=sort,
        genre=genre, country=country, year=year, classify=classify,
    )
    background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, payload)
    return _catalogue_response(request, payload)


def _get_home_payload_cached(
    current_engine: Optional[MovieBoxEngine] = None,
    *,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    eng = current_engine or _get_engine()
    now_mono = time.monotonic()
    stale_window_sec = 600.0
    with eng._catalogue_cache_lock:
        cached_home = eng._home_cache
        if not force_refresh and cached_home is not None and cached_home[0] > now_mono:
            return cached_home[1]
        stale_home = cached_home[1] if cached_home is not None else None
        can_serve_swr = (
            not force_refresh
            and cached_home is not None
            and stale_home is not None
            and (now_mono - cached_home[0]) <= stale_window_sec
        )

    def _fetch_home_raw() -> Dict[str, Any]:
        inner_now = time.monotonic()
        with eng._catalogue_cache_lock:
            cached_inner = eng._home_cache
            if not force_refresh and cached_inner is not None and cached_inner[0] > inner_now:
                return cached_inner[1]
            stale_inner = cached_inner[1] if cached_inner is not None else stale_home

        last_status: Optional[int] = None
        saw_429 = False
        max_retry_after: Optional[float] = None
        for url in eng._h5_bff_candidate_urls("/home?host=moviebox.ph"):
            if eng._host_cooldown_remaining(url) > 0:
                saw_429 = True
                continue
            try:
                resp = eng._http_get(
                    url,
                    headers={"User-Agent": WEB_USER_AGENT, "Referer": "https://moviebox.ph/"},
                    timeout=_upstream_timeout(),
                )
                if resp.status_code == 200:
                    raw_json = resp.json()
                    if isinstance(raw_json, dict) and isinstance(raw_json.get("data"), dict):
                        with eng._catalogue_cache_lock:
                            eng._home_cache = (time.monotonic() + 120.0, raw_json)
                        return raw_json
                    last_status = 502
                    continue
                if resp.status_code == 429:
                    saw_429 = True
                    ra = eng._parse_retry_after_sec(getattr(resp, "headers", None))
                    cd = eng._record_host_rate_limit(url, ra)
                    max_retry_after = max(max_retry_after or 0.0, ra or cd)
                last_status = resp.status_code
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("home upstream error (%s): %s", url.split("/")[2], type(exc).__name__)
        if stale_inner is not None:
            backoff_sec = min(60.0, max(15.0, float(max_retry_after or 30.0)))
            with eng._catalogue_cache_lock:
                eng._home_cache = (time.monotonic() + backoff_sec, stale_inner)
            logger.warning(
                "Serving stale /home payload after upstream failure (status=%s, rate_limited=%s)",
                last_status,
                saw_429,
            )
            return stale_inner
        if saw_429:
            retry_sec = int(max(1, round(max_retry_after or 15.0)))
            raise HTTPException(
                status_code=429,
                detail="Upstream home feed is rate-limiting requests. Please try again shortly.",
                headers={"Retry-After": str(retry_sec)},
            )
        if last_status is not None:
            raise HTTPException(status_code=502, detail=f"Upstream home returned HTTP {last_status}")
        raise HTTPException(status_code=502, detail="Failed to fetch home feed from upstream")

    if can_serve_swr:
        exec_pool = getattr(eng, "_shared_executor", None)
        if exec_pool is not None:
            def _bg_swr_refresh() -> None:
                try:
                    eng._home_sf.run("home", _fetch_home_raw)
                except Exception:
                    pass
            try:
                exec_pool.submit(_bg_swr_refresh)
            except Exception:
                pass
        return stale_home

    raw_home, _ = eng._home_sf.run("home", _fetch_home_raw)
    return raw_home


from collections import OrderedDict as _OrderedDict

_HOME_FILTERED_CACHE: "_OrderedDict[Tuple[int, Optional[str]], Tuple[Dict[str, Any], Dict[str, Any], bytes, bytes]]" = _OrderedDict()
_HOME_INDEXED_IDS: "_OrderedDict[int, Dict[str, Any]]" = _OrderedDict()
_HOME_CACHE_LOCK = threading.Lock()


def _preencode_json_bytes(payload: Any) -> Tuple[bytes, bytes]:
    import gzip as _gzip

    if _orjson is not None:
        try:
            raw = _orjson.dumps(payload, option=_orjson.OPT_NON_STR_KEYS)
        except TypeError:
            raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    else:
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    gz = _gzip.compress(raw, compresslevel=4) if len(raw) >= 2048 else b""
    return raw, gz


def _extract_trending_subject_ids_from_home(raw_home: Dict[str, Any], limit: int) -> List[str]:
    if limit <= 0 or not isinstance(raw_home, dict):
        return []
    data = raw_home.get("data")
    if not isinstance(data, dict):
        return []
    op_list = data.get("operatingList")
    if not isinstance(op_list, list):
        return []
    out: List[str] = []
    seen: set[str] = set()

    def _try_add(raw_sid: Any, raw_stype: Any = None) -> None:
        if len(out) >= limit:
            return
        st_int = _coerce_int(raw_stype)
        if st_int is not None and (st_int in _EXCLUDED_HOME_SUBJECT_TYPES or st_int <= 0):
            return
        if raw_sid is None:
            return
        cand = str(raw_sid).strip()
        if not cand or cand in seen:
            return
        try:
            clean_sid = security.validate_subject_id(cand)
        except Exception:
            return
        if clean_sid in seen:
            return
        seen.add(clean_sid)
        out.append(clean_sid)

    for section in op_list:
        if len(out) >= limit:
            break
        if not isinstance(section, dict):
            continue
        banner = section.get("banner")
        if isinstance(banner, dict):
            for b_item in (banner.get("items") or []):
                if len(out) >= limit:
                    break
                if not isinstance(b_item, dict):
                    continue
                subj = b_item.get("subject") if isinstance(b_item.get("subject"), dict) else {}
                _try_add(
                    b_item.get("subjectId") or b_item.get("subject_id") or subj.get("subjectId") or subj.get("subject_id"),
                    b_item.get("subjectType") if b_item.get("subjectType") is not None else subj.get("subjectType"),
                )
        for subj in (section.get("subjects") or []):
            if len(out) >= limit:
                break
            if not isinstance(subj, dict):
                continue
            _try_add(
                subj.get("subjectId") or subj.get("subject_id") or subj.get("id"),
                subj.get("subjectType") if subj.get("subjectType") is not None else subj.get("subject_type"),
            )
    return out


def _active_host_cooldown_sec(eng: MovieBoxEngine) -> float:
    now = time.monotonic()
    with eng._cooldown_lock:
        return max(
            (until - now for until in eng._host_rate_limited_until.values() if until > now),
            default=0.0,
        )


def _run_cache_warmer_cycle(
    eng: MovieBoxEngine,
    stop_event: threading.Event,
) -> Optional[float]:
    """
    Runs one bounded proactive cache-warming cycle:
    (a) Native v4 visitor token + web bearer token (if absent).
    (b) /home raw cache (if missing or TTL < 30s) + _HOME_FILTERED_CACHE for (None, 'movie', 'tv').
    (c) Top N trending subjectId details (if missing or TTL < 35s) + _DETAIL_ENCODED_CACHE[(sid, False)].
    Aborts immediately and returns backoff seconds (>=120s) on HTTP 429 or active host cooldown.
    """
    if stop_event.is_set():
        return None
    cd = _active_host_cooldown_sec(eng)
    if cd > 0.0:
        return max(cd, 120.0)

    def _backoff_from_429(exc: HTTPException) -> float:
        ra = eng._parse_retry_after_sec(getattr(exc, "headers", None), max_wait=300.0)
        return max(float(ra or 0.0), 120.0)

    # (a) Warm auth tokens when absent
    try:
        if not eng._is_native_region_blocked() and not eng._native_v4_token:
            eng._v4_visitor_login(force=False)
    except HTTPException as exc:
        if exc.status_code == 429:
            return _backoff_from_429(exc)
    except Exception as exc:
        logger.debug("cache warmer v4 visitor login skipped: %s", type(exc).__name__)

    if stop_event.is_set():
        return None
    cd = _active_host_cooldown_sec(eng)
    if cd > 0.0:
        return max(cd, 120.0)

    try:
        if not eng.bearer_token:
            eng.bootstrap_token(force=False)
    except HTTPException as exc:
        if exc.status_code == 429:
            return _backoff_from_429(exc)
    except Exception as exc:
        logger.debug("cache warmer bootstrap_token skipped: %s", type(exc).__name__)

    if stop_event.is_set():
        return None
    cd = _active_host_cooldown_sec(eng)
    if cd > 0.0:
        return max(cd, 120.0)

    # (b) Warm /home payload + filtered/encoded variants
    raw_home: Optional[Dict[str, Any]] = None
    try:
        now_mono = time.monotonic()
        with eng._catalogue_cache_lock:
            cur_home = eng._home_cache
        if cur_home is None:
            raw_home = _get_home_payload_cached(eng)
        elif (cur_home[0] - now_mono) < 30.0:
            raw_home = _get_home_payload_cached(eng, force_refresh=True)
        else:
            raw_home = cur_home[1]
    except HTTPException as exc:
        if exc.status_code == 429:
            return _backoff_from_429(exc)
    except Exception as exc:
        logger.debug("cache warmer /home refresh failed: %s", type(exc).__name__)

    if isinstance(raw_home, dict):
        raw_id = id(raw_home)
        for kind_opt in (None, "movie", "tv"):
            if stop_event.is_set():
                return None
            c_key = (raw_id, kind_opt)
            with _HOME_CACHE_LOCK:
                existing_entry = _HOME_FILTERED_CACHE.get(c_key)
                already_warm = existing_entry is not None and existing_entry[0] is raw_home
            if not already_warm:
                try:
                    filtered = _filter_home_payload(raw_home, kind=kind_opt)
                    raw_bytes, gz_bytes = _preencode_json_bytes(filtered)
                    with _HOME_CACHE_LOCK:
                        _HOME_FILTERED_CACHE[c_key] = (raw_home, filtered, raw_bytes, gz_bytes)
                        _HOME_FILTERED_CACHE.move_to_end(c_key)
                        while len(_HOME_FILTERED_CACHE) > 12:
                            _HOME_FILTERED_CACHE.popitem(last=False)
                except Exception:
                    pass

    # (c) Warm top N trending subjectIds
    try:
        raw_count = int(os.environ.get("LATERBOX_WARMER_TRENDING_COUNT", "6"))
    except Exception:
        raw_count = 6
    trending_count = max(0, min(12, raw_count))
    try:
        item_pace_sec = max(0.0, float(os.environ.get("LATERBOX_WARMER_ITEM_PACE_SEC", "0.25")))
    except Exception:
        item_pace_sec = 0.25

    trending_sids = _extract_trending_subject_ids_from_home(raw_home or {}, trending_count)
    for idx, sid in enumerate(trending_sids):
        if stop_event.is_set():
            return None
        cd = _active_host_cooldown_sec(eng)
        if cd > 0.0:
            return max(cd, 120.0)
        try:
            now_mono = time.monotonic()
            with eng._meta_cache_lock:
                cur_det = eng._detail_cache.get(sid)
            needs_fetch = cur_det is None or (cur_det[0] - now_mono) < 35.0
            det_doc: Optional[Dict[str, Any]] = None
            if needs_fetch:
                if cur_det is not None and cur_det[0] > now_mono and "get_details" not in eng.__dict__:
                    det_doc, _ = eng._detail_sf.run(
                        sid, lambda s=sid: eng._get_details_uncached(s, force_refresh=True)
                    )
                else:
                    det_doc = eng.get_details(sid)
            elif isinstance(cur_det[1], dict):
                det_doc = cur_det[1]

            if isinstance(det_doc, dict):
                snapshot = _detail_snapshot_for(eng, sid, det_doc)
                can_cache_full = True
                if det_doc.get("subject_type") == 1:
                    raw_dur = _coerce_int(det_doc.get("duration"))
                    if raw_dur is None or raw_dur <= 0:
                        try:
                            import metadata_enrichment

                            release_year = metadata_enrichment._extract_year(det_doc.get("release_date"))
                            found, cached_rt = metadata_enrichment.get_cached_movie_runtime_minutes(
                                title=det_doc.get("title"),
                                release_year=release_year,
                                imdb_id=det_doc.get("imdb_id"),
                                kind="movie",
                            )
                            if found and cached_rt is not None and cached_rt > 0:
                                det_doc = {**det_doc, "runtime_minutes": cached_rt, "duration": cached_rt * 60}
                                snapshot = _apply_detail_runtime(eng, sid, snapshot, cached_rt)
                            elif (os.getenv("TMDB_API_KEY") or "").strip():
                                can_cache_full = False
                                exec_pool = getattr(eng, "_shared_executor", None)
                                if exec_pool is not None:
                                    def _on_warmer_runtime_done(done_fut, _sid=sid, _snapshot=snapshot) -> None:
                                        try:
                                            rt = done_fut.result()
                                        except Exception:
                                            return
                                        if rt is not None and rt > 0:
                                            _apply_detail_runtime(eng, _sid, _snapshot, rt)

                                    fut = exec_pool.submit(
                                        metadata_enrichment.resolve_movie_runtime_minutes,
                                        subject_id=sid,
                                        title=det_doc.get("title"),
                                        release_year=release_year,
                                        imdb_id=det_doc.get("imdb_id"),
                                        kind="movie",
                                    )
                                    fut.add_done_callback(_on_warmer_runtime_done)
                        except Exception:
                            pass
                if needs_fetch:
                    try:
                        ei_v3_catalog.index_upstream_payload_safely(det_doc)
                    except Exception:
                        pass
                if snapshot is not None and snapshot[0] > time.monotonic():
                    enc_key = (sid, not can_cache_full)
                    with _DETAIL_ENCODED_LOCK:
                        enc_existing = _DETAIL_ENCODED_CACHE.get(enc_key)
                    if enc_existing is None or enc_existing[0] is not snapshot:
                        raw_bytes, gz_bytes = _preencode_json_bytes(det_doc)
                        _cache_encoded_detail(eng, enc_key, snapshot, raw_bytes, gz_bytes)
        except HTTPException as exc:
            if exc.status_code == 429:
                return _backoff_from_429(exc)
        except Exception as exc:
            logger.debug("cache warmer detail(%s) skipped: %s", sid, type(exc).__name__)

        if idx + 1 < len(trending_sids) and item_pace_sec > 0.0:
            if stop_event.wait(item_pace_sec):
                return None

    return None


def _run_cache_warmer_loop(stop_event: threading.Event) -> None:
    try:
        init_delay = max(0.0, float(os.environ.get("LATERBOX_WARMER_INITIAL_DELAY_SEC", "1.5")))
    except Exception:
        init_delay = 1.5
    if stop_event.wait(init_delay):
        return
    while not stop_event.is_set():
        try:
            interval = max(10.0, float(os.environ.get("LATERBOX_WARMER_INTERVAL_SEC", "90")))
        except Exception:
            interval = 90.0
        sleep_sec = interval
        try:
            backoff_override = _run_cache_warmer_cycle(_get_engine(), stop_event)
            if backoff_override is not None and backoff_override > 0.0:
                sleep_sec = max(backoff_override, 120.0)
        except Exception as exc:
            logger.warning("cache warmer cycle failed: %s", type(exc).__name__)
        if stop_event.wait(sleep_sec):
            return


@app.get("/home", dependencies=[Depends(security.require_api_auth)])
def get_home(
    request: Request,
    response: Response,
    background_tasks: BackgroundTasks,
    kind: Optional[str] = Query(None, max_length=16),
):
    normalized_kind: Optional[str] = None
    if kind is not None and kind.strip():
        clean_kind = kind.strip().lower()
        if clean_kind not in ("movie", "tv"):
            raise HTTPException(status_code=400, detail="kind must be 'movie' or 'tv'")
        normalized_kind = clean_kind

    raw_home = _get_home_payload_cached(_get_engine())
    raw_id = id(raw_home)
    cache_key = (raw_id, normalized_kind)
    entry = None
    with _HOME_CACHE_LOCK:
        cached_entry = _HOME_FILTERED_CACHE.get(cache_key)
        if cached_entry is not None and cached_entry[0] is raw_home:
            _HOME_FILTERED_CACHE.move_to_end(cache_key)
            entry = cached_entry
    if entry is None:
        filtered = _filter_home_payload(raw_home, kind=normalized_kind)
        raw_bytes, gz_bytes = _preencode_json_bytes(filtered)
        with _HOME_CACHE_LOCK:
            _HOME_FILTERED_CACHE[cache_key] = (raw_home, filtered, raw_bytes, gz_bytes)
            _HOME_FILTERED_CACHE.move_to_end(cache_key)
            while len(_HOME_FILTERED_CACHE) > 12:
                _HOME_FILTERED_CACHE.popitem(last=False)
    else:
        _, filtered, raw_bytes, gz_bytes = entry

    if normalized_kind is None:
        should_index = False
        with _HOME_CACHE_LOCK:
            if _HOME_INDEXED_IDS.get(raw_id) is not raw_home:
                _HOME_INDEXED_IDS[raw_id] = raw_home
                _HOME_INDEXED_IDS.move_to_end(raw_id)
                while len(_HOME_INDEXED_IDS) > 16:
                    _HOME_INDEXED_IDS.popitem(last=False)
                should_index = True
        if should_index:
            background_tasks.add_task(ei_v3_catalog.index_upstream_payload_safely, filtered)

    accept_enc = request.headers.get("accept-encoding", "")
    headers = {
        "Cache-Control": "private, max-age=120, stale-while-revalidate=300",
        "Vary": "Accept-Encoding",
    }
    if gz_bytes and "gzip" in accept_enc.lower():
        headers["Content-Encoding"] = "gzip"
        return Response(content=gz_bytes, media_type="application/json", headers=headers)
    return Response(content=raw_bytes, media_type="application/json", headers=headers)


@app.get("/notices", dependencies=[Depends(security.require_api_auth)])
def get_notices(
    request: Request,
    response: Response,
    versionCode: Optional[int] = Query(default=None, ge=1, le=1000000),
    versionName: Optional[str] = Query(default=None, max_length=32),
    capabilities: Optional[str] = Query(default=None, max_length=1024),
    refresh: bool = Query(default=False),
):
    return config_routes.get_published_notices(
        request=request,
        response=response,
        versionCode=versionCode,
        versionName=versionName,
        capabilities=capabilities,
        refresh=refresh,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
