"""Strict Pydantic schemas and allowlists for anonymous first-party Laterbox analytics."""

from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ALLOWED_EVENT_TYPES = {
    "app_session_started",
    "app_session_heartbeat",
    "app_session_ended",
    "screen_viewed",
    "feature_used",
    "application_version_seen",
    "app_error_observed",
    "performance_metric",
}

HEARTBEAT_ONLY_EVENT_TYPES = {"app_session_heartbeat"}
ACTIVITY_EVENT_TYPES = {
    "app_session_started",
    "screen_viewed",
    "feature_used",
    "app_error_observed",
    "performance_metric",
}

ALLOWED_SCREEN_IDS = {
    "inbox": "Inbox",
    "collections": "Collections",
    "movies": "Movies & TV",
    "downloads": "Downloads",
    "archive": "Archive",
    "chat": "Laterbox Assistant",
    "settings": "Settings",
    "notifications": "Notifications",
    "movie_detail": "Title Details",
    "player": "Video Player",
    "collection_detail": "Collection Detail",
}

ALLOWED_FEATURE_IDS = {
    "assistant_chat": "Assistant Chat",
    "assistant_action": "Assistant Action",
    "smart_reminders": "Smart Reminders",
    "youtube_transcripts": "YouTube Transcripts",
    "media_download": "Media Download",
    "media_share": "Content Sharing",
    "deep_link_open": "App Deep Link",
    "pip_playback": "Picture-in-Picture",
    "mini_player": "Mini-Player",
}

ALLOWED_ERROR_CATEGORIES = {
    "network_timeout": "Network Timeout",
    "api_http_error": "Backend Request Error",
    "playback_error": "Video/Audio Playback Error",
    "stream_resolution_failed": "Stream Resolution Failure",
    "metadata_fetch_error": "Metadata Load Error",
    "download_error": "Download Failure",
    "social_download_error": "Social Link Download Failure",
    "download_retry_error": "Download Retry Failure",
    "transcript_extraction_failed": "Transcript Extraction Failure",
    "ai_request_failed": "Assistant Request Failure",
    "database_error": "Local Storage Error",
    "backup_failed": "Backup / Restore Failure",
    "unsupported_version_blocked": "Version Blocked (426)",
    "unexpected_error": "Unexpected Error",
}

ALLOWED_PERFORMANCE_METRICS = {
    "app_startup_ms": "App Startup Time",
    "config_refresh_ms": "Remote Config Refresh",
    "catalogue_load_ms": "Movies Catalogue Load",
    "stream_resolve_ms": "Stream Resolution",
    "player_first_frame_ms": "Player First Frame",
    "media_inspection_ms": "Media Link Inspection",
    "transcript_extract_ms": "Transcript Extraction",
    "ai_first_token_ms": "Assistant First Response",
}

MAX_PERFORMANCE_DURATION_MS = 600_000

# Fixed privacy-safe latency histogram upper bounds (ms) for bounded Firestore storage
# and approximate p95 percentile estimation without storing raw per-event durations.
PERF_HISTOGRAM_BOUNDS_MS = (
    25,
    50,
    100,
    200,
    350,
    500,
    750,
    1000,
    1500,
    2000,
    3000,
    5000,
    10000,
    20000,
    30000,
    60000,
    120000,
    300000,
    600000,
)


def perf_histogram_bucket_key(duration_ms: int) -> str:
    clamped = max(0, min(MAX_PERFORMANCE_DURATION_MS, int(duration_ms)))
    for bound in PERF_HISTOGRAM_BOUNDS_MS:
        if clamped <= bound:
            return f"le_{bound}"
    return f"le_{MAX_PERFORMANCE_DURATION_MS}"


def estimate_histogram_p95_ms(buckets: Dict[str, int]) -> Optional[int]:
    """
    Estimates the 95th-percentile latency (ms) from fixed histogram bucket counts.
    Returns the upper bound of the bucket containing the 95th-percentile rank, or None
    when no valid bucket samples exist (never fabricates a percentile).
    """
    if not buckets:
        return None
    counts_by_bound: List[tuple[int, int]] = []
    total = 0
    for bound in PERF_HISTOGRAM_BOUNDS_MS:
        cnt = int(buckets.get(f"le_{bound}", 0) or 0)
        if cnt > 0:
            counts_by_bound.append((bound, cnt))
            total += cnt
    if total <= 0:
        return None
    # 1-indexed rank for ceil(0.95 * total)
    target_rank = max(1, (95 * total + 99) // 100)
    cumulative = 0
    for bound, cnt in counts_by_bound:
        cumulative += cnt
        if cumulative >= target_rank:
            return bound
    return counts_by_bound[-1][0]


_UUID_OR_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_VERSION_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,32}$")

LIVE_SESSION_WINDOW_MS = 5 * 60 * 1000
RETENTION_DAYS = 45


class AnalyticsEventInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eventId: str = Field(min_length=8, max_length=64)
    eventType: str
    installId: str = Field(min_length=8, max_length=64)
    sessionId: str = Field(min_length=8, max_length=64)
    versionCode: int = Field(ge=1, le=1000000)
    versionName: str = Field(min_length=1, max_length=32)
    manifestRevision: str = Field(default="", max_length=48)
    screenId: Optional[str] = Field(default=None, max_length=48)
    featureId: Optional[str] = Field(default=None, max_length=48)
    errorCategory: Optional[str] = Field(default=None, max_length=48)
    httpStatus: Optional[int] = Field(default=None, ge=100, le=599)
    metricName: Optional[str] = Field(default=None, max_length=48)
    durationMs: Optional[int] = Field(default=None, ge=0, le=MAX_PERFORMANCE_DURATION_MS)
    timestampMs: int = Field(ge=1_600_000_000_000, le=4_102_444_800_000)
    isOfflineReplay: bool = False
    coldStart: Optional[bool] = None

    @field_validator("eventId", "installId", "sessionId")
    @classmethod
    def _validate_id_token(cls, v: str) -> str:
        clean = v.strip()
        if not _UUID_OR_TOKEN_RE.match(clean):
            raise ValueError("Invalid pseudonymous identifier format.")
        return clean

    @field_validator("versionName")
    @classmethod
    def _validate_version_name(cls, v: str) -> str:
        clean = v.strip()
        if not _VERSION_NAME_RE.match(clean):
            raise ValueError("Invalid versionName format.")
        return clean

    @field_validator("eventType")
    @classmethod
    def _validate_event_type(cls, v: str) -> str:
        clean = v.strip()
        if clean not in ALLOWED_EVENT_TYPES:
            raise ValueError(f"Unsupported analytics eventType: {clean}")
        return clean

    @field_validator("screenId")
    @classmethod
    def _validate_screen_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if clean not in ALLOWED_SCREEN_IDS:
            raise ValueError(f"Unsupported screenId: {clean}")
        return clean

    @field_validator("featureId")
    @classmethod
    def _validate_feature_id(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if clean not in ALLOWED_FEATURE_IDS:
            raise ValueError(f"Unsupported featureId: {clean}")
        return clean

    @field_validator("errorCategory")
    @classmethod
    def _validate_error_category(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if clean not in ALLOWED_ERROR_CATEGORIES:
            raise ValueError(f"Unsupported errorCategory: {clean}")
        return clean

    @field_validator("metricName")
    @classmethod
    def _validate_metric_name(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if clean not in ALLOWED_PERFORMANCE_METRICS:
            raise ValueError(f"Unsupported metricName: {clean}")
        return clean

    @model_validator(mode="after")
    def _validate_event_requirements(self) -> "AnalyticsEventInput":
        if self.eventType == "screen_viewed" and not self.screenId:
            raise ValueError("screenId is required when eventType is screen_viewed.")
        if self.eventType == "feature_used" and not self.featureId:
            raise ValueError("featureId is required when eventType is feature_used.")
        if self.eventType == "app_error_observed" and not self.errorCategory:
            raise ValueError("errorCategory is required when eventType is app_error_observed.")
        if self.httpStatus is not None and self.eventType != "app_error_observed":
            raise ValueError("httpStatus is only supported when eventType is app_error_observed.")
        if self.coldStart is not None and self.eventType != "app_session_started":
            raise ValueError("coldStart is only supported when eventType is app_session_started.")
        if self.eventType == "performance_metric" and (not self.metricName or self.durationMs is None):
            raise ValueError("metricName and durationMs are required when eventType is performance_metric.")
        return self


class AnalyticsIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: List[AnalyticsEventInput] = Field(min_length=1, max_length=50)


AnalyticsRange = Literal["24h", "4d", "7d", "30d"]
InstallHistoryRange = Literal["7d", "30d", "90d", "all"]
