"""Central route classification registry mapping HTTP method + path to safe major service IDs.

Never retains or returns raw paths, query strings, user IDs, or resource identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal, Optional

from traffic.models import TrafficEnvironment

ClassificationKind = Literal["product", "excluded"]


@dataclass(frozen=True)
class ClassifiedRoute:
    kind: ClassificationKind
    category_id: str


_EXACT_HEALTH = frozenset({"/health", "/ai/v1/health"})
_EXACT_DOCS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc", "/openapi.json", "/favicon.ico"})
_EXACT_ADMIN = frozenset({"/diagnostics/egress", "/updates/laterbox/cache/invalidate"})
_EXACT_CRON = frozenset({"/ei/v3/internal/cron", "/config/v1/admin/status/internal-tick"})

_EXACT_DISCOVERY = frozenset({"/home", "/search", "/search/suggest", "/movies", "/movies/metadata/runtimes", "/tv-series"})

_SCANNER_EXACT_PATHS = frozenset({
    "/.env",
    "/.git/head",
    "/.git/config",
    "/wp-login.php",
    "/xmlrpc.php",
    "/graphql",
    "/robots.txt",
    "/sitemap.xml",
    "/config.json",
    "/webhook",
    "/redirect",
    "/_next/image",
})
_SCANNER_PREFIXES = (
    "/.env",
    "/.git/",
    "/wp-admin",
    "/wp-content",
    "/wp-includes",
    "/actuator",
    "/phpmyadmin",
    "/api/webhook",
    "/api/v1/webhooks",
    "/api/fetch",
    "/api/proxy",
    "/api/upload",
    "/api/import",
    "/api/screenshot",
    "/api/preview",
    "/api/pdf",
    "/backend/",
)


def is_likely_scanner_path(raw_path: Optional[str]) -> bool:
    """Identify common unsolicited internet vulnerability-scanner paths without treating arbitrary 404s as scanners."""
    path = _normalize_path(raw_path)
    if path in _SCANNER_EXACT_PATHS:
        return True
    return any(path.startswith(prefix) for prefix in _SCANNER_PREFIXES)
_EXACT_APP_CORE = frozenset({"/notices"})

_PREFIX_DISCOVERY = (
    "/detail/",
    "/share/v1/title/",
    "/episodes/",
    "/staff/",
    "/movies/",
    "/tv-series/",
    "/search/",
)
_PREFIX_STREAMING = (
    "/api/stream/",
    "/api/segments/",
)
_PREFIX_AI = (
    "/ai/v1/",
)
_PREFIX_EI = (
    "/ei/v2/",
    "/ei/v3/",
)
_PREFIX_INBOX = (
    "/api/inbox/",
)
_PREFIX_NOTIFICATIONS = (
    "/notifications/v1/",
)
_PREFIX_APP_CORE = (
    "/config/v1/",
    "/updates/laterbox/",
)
_PREFIX_ANALYTICS = (
    "/analytics/v1/",
)
_PREFIX_WATCH_PARTY = (
    "/watch-party/v1/",
    "/share/v1/watch-party/",
)


def _normalize_path(raw_path: Optional[str]) -> str:
    """Strip query strings, fragments, duplicate slashes, and trailing slash (except root)."""
    if not raw_path:
        return "/"
    path = raw_path.split("?", 1)[0].split("#", 1)[0].strip()
    if not path:
        return "/"
    if not path.startswith("/"):
        path = "/" + path
    while "//" in path:
        path = path.replace("//", "/")
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path.lower()


def classify_request(method: str, raw_path: Optional[str]) -> ClassifiedRoute:
    """Classify an incoming HTTP request into one major product service or excluded internal bucket."""
    verb = (method or "GET").strip().upper()
    path = _normalize_path(raw_path)

    # CORS preflight requests are transport overhead, not product API calls.
    if verb == "OPTIONS":
        return ClassifiedRoute(kind="excluded", category_id="docs_preflight")

    # 1. Excluded internal / operational routes (checked BEFORE broader product prefixes!)
    if path in _EXACT_DOCS:
        return ClassifiedRoute(kind="excluded", category_id="docs_preflight")
    if path in _EXACT_HEALTH:
        return ClassifiedRoute(kind="excluded", category_id="health")
    if path in _EXACT_CRON or path.startswith("/ei/v3/internal/"):
        return ClassifiedRoute(kind="excluded", category_id="internal_cron")
    if (
        path in _EXACT_ADMIN
        or path == "/config/v1/admin"
        or path.startswith("/config/v1/admin/")
        or path == "/ei/v3/admin"
        or path.startswith("/ei/v3/admin/")
    ):
        return ClassifiedRoute(kind="excluded", category_id="admin")

    # 2. Product API services
    if path in _EXACT_DISCOVERY or any(path.startswith(p) for p in _PREFIX_DISCOVERY):
        return ClassifiedRoute(kind="product", category_id="discovery_catalogue")

    if path == "/api/stream" or path == "/api/segments" or any(path.startswith(p) for p in _PREFIX_STREAMING):
        return ClassifiedRoute(kind="product", category_id="streaming_resolution")

    if (
        path == "/ai/v1"
        or path == "/api/assistant/tts"
        or path.startswith("/api/assistant/tts/")
        or any(path.startswith(p) for p in _PREFIX_AI)
    ):
        return ClassifiedRoute(kind="product", category_id="assistant_ai")

    if path == "/ei/v2" or path == "/ei/v3" or any(path.startswith(p) for p in _PREFIX_EI):
        return ClassifiedRoute(kind="product", category_id="experience_intelligence")

    if path == "/api/inbox" or any(path.startswith(p) for p in _PREFIX_INBOX):
        return ClassifiedRoute(kind="product", category_id="inbox_resolvers")

    if path == "/notifications/v1" or any(path.startswith(p) for p in _PREFIX_NOTIFICATIONS):
        return ClassifiedRoute(kind="product", category_id="notifications")

    if path in _EXACT_APP_CORE or path == "/config/v1" or path == "/updates/laterbox" or any(path.startswith(p) for p in _PREFIX_APP_CORE):
        return ClassifiedRoute(kind="product", category_id="app_core_config")

    if path == "/analytics/v1" or any(path.startswith(p) for p in _PREFIX_ANALYTICS):
        return ClassifiedRoute(kind="product", category_id="analytics_telemetry")

    if (
        path == "/watch-party/v1"
        or path == "/share/v1/watch-party"
        or any(path.startswith(p) for p in _PREFIX_WATCH_PARTY)
    ):
        return ClassifiedRoute(kind="product", category_id="watch_party")

    # 3. Unknown / unmatched routes stay visible instead of being silently dropped.
    return ClassifiedRoute(kind="product", category_id="other_unclassified")


def resolve_deployment_environment() -> TrafficEnvironment:
    """Resolve trusted server-side environment identifier ('production' or 'staging').

    Never trusts client-supplied headers.
    """
    for env_var in ("LATERBOX_ENVIRONMENT", "LATERBOX_ENV", "ENVIRONMENT"):
        raw = os.environ.get(env_var, "").strip().lower()
        if raw in ("staging", "stage", "stg"):
            return "staging"
        if raw in ("production", "prod"):
            return "production"

    prefix = os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "").strip().lower()
    if "staging" in prefix or "stage" in prefix:
        return "staging"

    for service_var in ("LATERBOX_SERVICE_NAME", "SERVICE_NAME", "RAILWAY_ENVIRONMENT", "VERCEL_ENV"):
        raw = os.environ.get(service_var, "").strip().lower()
        if any(tok in raw for tok in ("staging", "stage", "stg", "preview")):
            return "staging"
    return "production"
