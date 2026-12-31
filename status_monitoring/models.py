"""Schemas, service definitions, severity rules, and diagnostic sanitization for Laterbox System Status."""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

ServiceStatus = Literal["operational", "degraded", "outage", "maintenance", "unknown"]
PlatformStatus = Literal[
    "operational",
    "degraded",
    "partial_outage",
    "major_outage",
    "maintenance",
    "unknown",
]
StatusRange = Literal["24h", "7d", "30d"]
ServiceCriticality = Literal["critical", "primary", "secondary"]

MONITORING_INTERVAL_MS = 15 * 60 * 1000  # 15 minutes (matches production cron cadence)
STALE_GRACE_MS = 2 * 60 * 1000  # 2 minute scheduling jitter grace buffer


def get_monitoring_interval_ms() -> int:
    raw = os.getenv("LATERBOX_STATUS_MONITORING_INTERVAL_SEC", "").strip()
    if raw:
        try:
            sec = int(raw)
            if 60 <= sec <= 3600:
                return sec * 1000
        except ValueError:
            pass
    return MONITORING_INTERVAL_MS
RETENTION_DAYS = 30
FIRESTORE_TTL_DAYS = 35
MIN_REFRESH_COOLDOWN_MS = 60 * 1000  # 60s global cooldown between automatic checks
FORCE_REFRESH_COOLDOWN_MS = 20 * 1000  # 20s minimum spacing even on manual refresh
REFRESH_LOCK_LEASE_MS = 45 * 1000  # 45s distributed lock lease

# Worst-status ordering for timeline interval aggregation (higher = worse)
SERVICE_STATUS_SEVERITY: Dict[ServiceStatus, int] = {
    "unknown": 0,
    "operational": 1,
    "maintenance": 2,
    "degraded": 3,
    "outage": 4,
}

# Short wire codes for compact daily Firestore storage
STATUS_TO_CODE: Dict[ServiceStatus, str] = {
    "operational": "ok",
    "degraded": "deg",
    "outage": "out",
    "maintenance": "mnt",
    "unknown": "unk",
}
CODE_TO_STATUS: Dict[str, ServiceStatus] = {v: k for k, v in STATUS_TO_CODE.items()}


class ServiceDefinition(BaseModel):
    id: str
    name: str
    category: str
    criticality: ServiceCriticality
    description: str
    signalSources: List[str] = Field(default_factory=list)
    limitations: Optional[str] = None


SERVICE_DEFINITIONS: List[ServiceDefinition] = [
    ServiceDefinition(
        id="core_api",
        name="Core API",
        category="Platform Core",
        criticality="critical",
        description="Primary FastAPI backend availability, response latency, maintenance state, and client HTTP error rates.",
        signalSources=["runtime_health", "maintenance_config", "client_api_error_telemetry"],
    ),
    ServiceDefinition(
        id="catalogue",
        name="Catalogue Service",
        category="Discovery & Media",
        criticality="primary",
        description="Movie and series catalogue retrieval, upstream metadata availability, and client catalogue load latency.",
        signalSources=["upstream_catalogue_probe", "client_catalogue_telemetry"],
    ),
    ServiceDefinition(
        id="search",
        name="Search",
        category="Discovery & Media",
        criticality="primary",
        description="Title search and suggestion availability and upstream search provider responsiveness.",
        signalSources=["upstream_search_probe"],
    ),
    ServiceDefinition(
        id="streaming_resolution",
        name="Streaming (Resolution)",
        category="Playback",
        criticality="primary",
        description="Stream candidate resolution latency, failure rate, and provider stream availability (separate from playback delivery).",
        signalSources=["client_stream_resolve_telemetry", "ei_provider_stream_outcomes"],
        limitations="Reflects reported stream-resolution attempts and provider outcomes; does not issue unauthenticated playback URL probes.",
    ),
    ServiceDefinition(
        id="streaming_playback",
        name="Streaming (Playback Delivery)",
        category="Playback",
        criticality="primary",
        description="Actual video/audio playback startup and delivery health derived from real client playback telemetry.",
        signalSources=["client_playback_error_telemetry", "client_first_frame_latency"],
        limitations="End-to-end playback success requires active client telemetry (player_first_frame_ms / playback_error). Marked Unknown when no recent playback events exist.",
    ),
    ServiceDefinition(
        id="downloads",
        name="Download Service",
        category="Playback",
        criticality="secondary",
        description="Media download initiation and failure tracking from client telemetry.",
        signalSources=["client_download_telemetry"],
        limitations="Derived from client download_error and media_download telemetry; marked Unknown when no recent download activity is observed.",
    ),
    ServiceDefinition(
        id="auth_sessions",
        name="Authentication & Sessions",
        category="Platform Core",
        criticality="critical",
        description="Firebase authentication readiness, live session tracking, and version-enforcement checks.",
        signalSources=["firebase_auth_readiness", "live_session_telemetry"],
    ),
    ServiceDefinition(
        id="firestore",
        name="Firebase / Firestore",
        category="Infrastructure",
        criticality="critical",
        description="Lightweight Firestore point-read connectivity, latency, and quota circuit-breaker health.",
        signalSources=["firestore_point_probe", "firestore_quota_telemetry"],
    ),
    ServiceDefinition(
        id="ei_ai",
        name="Experience Intelligence & AI",
        category="Intelligence",
        criticality="secondary",
        description="EI 3.0 catalogue sync health, Model Gateway circuit breakers, and client assistant failure/latency telemetry (zero billable AI probes).",
        signalSources=["ei_catalog_sync_state", "model_gateway_metrics", "client_ai_telemetry"],
    ),
]

SERVICE_DEF_BY_ID: Dict[str, ServiceDefinition] = {s.id: s for s in SERVICE_DEFINITIONS}


def worst_service_status(a: ServiceStatus, b: ServiceStatus) -> ServiceStatus:
    """Returns the worse of two service statuses for timeline interval aggregation."""
    return a if SERVICE_STATUS_SEVERITY.get(a, 0) >= SERVICE_STATUS_SEVERITY.get(b, 0) else b


def compute_overall_platform_status(
    service_statuses: Dict[str, ServiceStatus],
    *,
    maintenance_active: bool = False,
    maintenance_mode: str = "none",
) -> PlatformStatus:
    """
    Deterministic severity rules for overall Laterbox platform health:
    1. Active full maintenance -> 'maintenance'.
    2. No verified service observations (all 'unknown' or empty) -> 'unknown'.
    3. Any critical service ('core_api', 'firestore', 'auth_sessions') in 'outage' -> 'major_outage'.
    4. Two or more primary user-facing services ('catalogue', 'search', 'streaming_resolution',
       'streaming_playback') in 'outage' -> 'major_outage'.
    5. Any primary service in 'outage' (e.g., streaming outage while API is up) -> 'partial_outage'.
    6. Active partial maintenance -> 'maintenance' (unless elevated to outage above).
    7. Any service in 'degraded' or any secondary service in 'outage' -> 'degraded'.
    8. Otherwise (at least one verified operational service, no degraded/outage) -> 'operational'.
    """
    if maintenance_active and maintenance_mode == "full":
        return "maintenance"

    if not service_statuses:
        return "unknown"

    observed = [s for s in service_statuses.values() if s != "unknown"]
    if not observed:
        return "unknown"

    critical_outages = 0
    primary_outages = 0
    secondary_outages = 0
    degraded_count = 0

    for sid, status in service_statuses.items():
        sdef = SERVICE_DEF_BY_ID.get(sid)
        crit = sdef.criticality if sdef else "secondary"
        if status == "outage":
            if crit == "critical":
                critical_outages += 1
            elif crit == "primary":
                primary_outages += 1
            else:
                secondary_outages += 1
        elif status == "degraded":
            degraded_count += 1

    if critical_outages >= 1 or primary_outages >= 2:
        return "major_outage"
    if primary_outages == 1:
        return "partial_outage"
    if maintenance_active and maintenance_mode == "partial":
        return "maintenance"
    if degraded_count >= 1 or secondary_outages >= 1:
        return "degraded"
    if all(s == "maintenance" for s in observed):
        return "maintenance"
    return "operational"


def apply_anti_flapping(
    raw_status: ServiceStatus,
    prev_failure_streak: int,
    *,
    hard_outage: bool = False,
) -> tuple[ServiceStatus, int, bool]:
    """
    Anti-flapping filter:
    - A single transient 'outage' (unless hard_outage=True, e.g., confirmed quota breaker or 5xx hard down)
      is dampened to 'degraded' (streak becomes 1).
    - A second consecutive failure (prev_failure_streak >= 1) escalates to 'outage'.
    - A verified 'operational' check resets streak to 0 (recovery).
    - 'unknown' and 'maintenance' do not increment failure streaks.
    Returns: (effective_status, next_failure_streak, was_dampened)
    """
    if raw_status == "operational":
        return ("operational", 0, False)
    if raw_status in ("unknown", "maintenance"):
        return (raw_status, prev_failure_streak, False)
    if raw_status == "degraded":
        return ("degraded", min(prev_failure_streak + 1, 100), False)
    # raw_status == "outage"
    next_streak = min(prev_failure_streak + 1, 100)
    if hard_outage or prev_failure_streak >= 1:
        return ("outage", next_streak, False)
    return ("degraded", next_streak, True)


_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_BEARER_RE = re.compile(
    r"(?:(bearer)\s+\S+|(token|api[_-]?key|secret|password|cookie|session)\s*[:=]\s*\S+)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def sanitize_diagnostic(text: Optional[str], max_len: int = 220) -> str:
    """Strips URLs, tokens, cookies, credentials, and emails from diagnostic strings."""
    if not text:
        return ""
    cleaned = str(text).strip()
    cleaned = _URL_RE.sub("[redacted-url]", cleaned)
    cleaned = _BEARER_RE.sub(lambda m: f"{m.group(1) or m.group(2)}=[redacted]", cleaned)
    cleaned = _EMAIL_RE.sub("[redacted-email]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned


class ServiceCheckResult(BaseModel):
    serviceId: str
    status: ServiceStatus
    rawStatus: ServiceStatus
    latencyMs: Optional[int] = None
    successRatePercent: Optional[float] = None
    sampleCount: Optional[int] = None
    diagnostic: str = ""
    failureCategory: Optional[str] = None
    source: str = "telemetry"
    monitoringError: bool = False
    dampened: bool = False
    failureStreak: int = 0
    checkedAtMs: int


class StatusCheckRun(BaseModel):
    checkedAtMs: int
    checkedAtIso: str
    overallStatus: PlatformStatus
    maintenanceActive: bool = False
    maintenanceMode: str = "none"
    services: Dict[str, ServiceCheckResult] = Field(default_factory=dict)


class StatusIncidentRecord(BaseModel):
    id: str
    serviceId: str
    serviceName: str
    severity: Literal["degraded", "outage", "maintenance"]
    status: Literal["ongoing", "resolved"]
    startedAtIso: str
    startedAtMs: int
    resolvedAtIso: Optional[str] = None
    resolvedAtMs: Optional[int] = None
    durationSeconds: Optional[int] = None
    summary: str
    failureCategory: Optional[str] = None


class TimelineSegment(BaseModel):
    startMs: int
    endMs: int
    startIso: str
    endIso: str
    status: ServiceStatus
    sampleCount: int = 0
    avgLatencyMs: Optional[int] = None
    minSuccessRatePercent: Optional[float] = None
    diagnostic: str = ""
    monitoringError: bool = False


class ServiceStatusView(BaseModel):
    id: str
    name: str
    category: str
    criticality: ServiceCriticality
    description: str
    signalSources: List[str] = Field(default_factory=list)
    limitations: Optional[str] = None
    currentStatus: ServiceStatus
    lastCheckedAtIso: Optional[str] = None
    latencyMs: Optional[int] = None
    successRatePercent: Optional[float] = None
    sampleCount: Optional[int] = None
    diagnostic: str = ""
    failureCategory: Optional[str] = None
    source: str = "unobserved"
    monitoringError: bool = False
    uptimePercent: Optional[float] = None
    coveragePercent: float = 0.0
    observedSegments: int = 0
    totalSegments: int = 0
    timeline: List[TimelineSegment] = Field(default_factory=list)
