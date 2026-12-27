"""Schemas, service taxonomy definitions, and latency histogram helpers for backend traffic monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

TrafficRange = Literal["1h", "24h", "7d", "30d"]
TrafficEnvironment = Literal["production", "staging"]
StatusClass = Literal["2xx", "3xx", "4xx", "5xx"]

STATUS_CLASSES: Tuple[StatusClass, ...] = ("2xx", "3xx", "4xx", "5xx")
RETENTION_DAYS = 30
FIRESTORE_TTL_DAYS = 35
STALE_THRESHOLD_MS = 180_000  # 3 minutes without a successful flush during active tracking

# Compact fixed latency histogram upper bounds (ms) for bounded storage & approximate p95.
LATENCY_HISTOGRAM_BOUNDS_MS: Tuple[int, ...] = (
    25,
    50,
    100,
    250,
    500,
    1000,
    2500,
    5000,
    10000,
    60000,
)
MAX_LATENCY_MS = 600_000


def latency_bucket_index(latency_ms: float) -> int:
    clamped = max(0.0, min(float(MAX_LATENCY_MS), float(latency_ms)))
    for idx, bound in enumerate(LATENCY_HISTOGRAM_BOUNDS_MS):
        if clamped <= bound:
            return idx
    return len(LATENCY_HISTOGRAM_BOUNDS_MS)


def empty_histogram() -> List[int]:
    return [0] * (len(LATENCY_HISTOGRAM_BOUNDS_MS) + 1)


def merge_histograms(target: List[int], delta: List[int]) -> List[int]:
    n = len(target)
    for i in range(min(n, len(delta))):
        target[i] += int(delta[i] or 0)
    return target


def estimate_histogram_p95_ms(hist: List[int]) -> Optional[int]:
    total = sum(max(0, int(c or 0)) for c in hist)
    if total <= 0:
        return None
    target_rank = max(1, (95 * total + 99) // 100)
    cumulative = 0
    for idx, raw_count in enumerate(hist):
        cnt = max(0, int(raw_count or 0))
        if cnt <= 0:
            continue
        cumulative += cnt
        if cumulative >= target_rank:
            if idx < len(LATENCY_HISTOGRAM_BOUNDS_MS):
                return LATENCY_HISTOGRAM_BOUNDS_MS[idx]
            return MAX_LATENCY_MS
    return None


def status_code_to_class(status_code: int) -> StatusClass:
    code = int(status_code or 500)
    if 200 <= code < 300:
        return "2xx"
    if 300 <= code < 400:
        return "3xx"
    if 400 <= code < 500:
        return "4xx"
    return "5xx"


@dataclass(frozen=True)
class ServiceDefinition:
    id: str
    label: str
    description: str
    sort_order: int


SERVICE_DEFINITIONS: Tuple[ServiceDefinition, ...] = (
    ServiceDefinition(
        id="discovery_catalogue",
        label="Discovery & Catalogue",
        description="Home feeds, search, title details, episodes, cast/staff, and share metadata.",
        sort_order=1,
    ),
    ServiceDefinition(
        id="streaming_resolution",
        label="Streaming Resolution",
        description="Stream URL resolution, captions, and playback segment markers (not video bytes or downloads).",
        sort_order=2,
    ),
    ServiceDefinition(
        id="assistant_ai",
        label="Assistant & AI",
        description="Chat streaming, digests, transcription, title generation, capability checks, and TTS.",
        sort_order=3,
    ),
    ServiceDefinition(
        id="experience_intelligence",
        label="Experience Intelligence",
        description="EI v2 and v3 recommendation composition, profiles, signals, sync, and catalog lookup.",
        sort_order=4,
    ),
    ServiceDefinition(
        id="inbox_resolvers",
        label="Inbox & Resolvers",
        description="Twitter/X, Instagram, and Spotify link resolvers (including Instagram media endpoint).",
        sort_order=5,
    ),
    ServiceDefinition(
        id="notifications",
        label="Notifications",
        description="Client notification intelligence event ingestion.",
        sort_order=6,
    ),
    ServiceDefinition(
        id="app_core_config",
        label="App Core & Config",
        description="Remote config bootstrap, notices, assets, and GitHub app update checks.",
        sort_order=7,
    ),
    ServiceDefinition(
        id="analytics_telemetry",
        label="Analytics & Telemetry",
        description="Client anonymous analytics event ingestion.",
        sort_order=8,
    ),
    ServiceDefinition(
        id="watch_party",
        label="Watch Party",
        description="Synchronized watch party rooms, heartbeats, passcodes, and live reaction streams.",
        sort_order=9,
    ),
    ServiceDefinition(
        id="other_unclassified",
        label="Other / Unclassified",
        description="Unknown or unmatched incoming HTTP requests outside excluded internal routes.",
        sort_order=10,
    ),
)

SERVICE_DEF_BY_ID: Dict[str, ServiceDefinition] = {d.id: d for d in SERVICE_DEFINITIONS}

EXCLUDED_CATEGORY_DEFINITIONS: Dict[str, str] = {
    "health": "Health & Readiness Probes",
    "admin": "Admin Control Plane & Diagnostics",
    "internal_cron": "Internal Cron & Monitoring Ticks",
    "docs_preflight": "API Docs & CORS Preflight",
}

COVERAGE_EXPLANATION = (
    "Counts represent completed HTTP requests received by the Laterbox backend API. "
    "They do not represent unique users, active sessions, playback minutes, or transferred video bytes. "
    "Streaming Resolution (/api/stream/* and /api/segments/*) measures URL/metadata resolution only — "
    "normal Laterbox movie and episode downloads fetch directly from upstream CDNs on-device and bypass the backend, "
    "so there is intentionally no fabricated Downloads traffic counter. "
    "Inbox social-media link resolution (/api/inbox/*) is tracked separately from Downloads."
)
