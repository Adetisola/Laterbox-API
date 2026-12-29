"""Strict Pydantic schemas and allowlists for anonymous first-party Laterbox analytics."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MIN_COHORT_SIZE = 10

ALLOWED_EVENT_TYPES = {
    "app_session_started",
    "app_session_heartbeat",
    "app_session_ended",
    "screen_viewed",
    "feature_used",
    "application_version_seen",
    "app_error_observed",
    "performance_metric",
    # Watch & retention lifecycle
    "watch_session_started",
    "playback_prepared",
    "first_frame_rendered",
    "meaningful_playback",
    "playback_abandoned",
    "playback_completed",
    "watch_cycle_qualified",
    "rewatch_cycle_qualified",
    # Recommendation & library lifecycle
    "recommendation_impression",
    "recommendation_opened",
    "recommendation_dismissed",
    "recommendation_selected",
    "watchlist_changed",
    "series_follow_changed",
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
    "movies": "Watch Tab",
    "downloads": "Downloads",
    "archive": "Archive",
    "chat": "Laterbox Assistant",
    "settings": "Settings",
    "notifications": "Notifications",
    "movie_detail": "Title Details",
    "player": "Video Player",
    "collection_detail": "Collection Detail",
    "watchlist": "Watchlist",
    "viewing_history": "Viewing History",
    "catalogue": "Catalogue",
    "profile": "Profile",
    "weekly_recap": "Weekly Recap",
    "release_radar": "Release Radar",
    "home": "Home",
    "watch_party": "Watch Party",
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
    "continue_watching_resume": "Continue Watching Resume",
    "tonights_three_pick": "Tonight's Three Pick",
    "mood_intent_filter": "Mood / Intent Filter",
    "recommendation_feedback": "Recommendation Feedback",
    "series_follow": "Series Follow",
    "release_radar_open": "Release Radar Open",
    "watch_week_open": "Watch Week Open",
    "watch_week_share": "Watch Week Share",
    "watchlist_play": "Watchlist Play",
    "watch_party_deep_link_open": "Watch Party Deep Link",
    "custom_smart_reminder": "Custom Smart Reminder",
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
    "catalogue_load_ms": "Watch Catalogue Load",
    "stream_resolve_ms": "Stream Resolution",
    "player_first_frame_ms": "Player First Frame",
    "player_prepare_ms": "Player Prepare Time",
    "playback_rebuffer_ms": "Playback Rebuffer Time",
    "playback_rebuffer_count": "Playback Rebuffer Count",
    "stream_fallback_switch_count": "Stream Fallback Switches",
    "media_inspection_ms": "Media Link Inspection",
    "transcript_extract_ms": "Transcript Extraction",
    "ai_first_token_ms": "Assistant First Response",
}

MAX_PERFORMANCE_DURATION_MS = 600_000

# Fixed privacy-safe latency histogram upper bounds (ms) for bounded storage
# and approximate p50/p95 percentile estimation without storing raw per-event durations.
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


COUNT_PERFORMANCE_METRICS = {
    "playback_rebuffer_count",
    "stream_fallback_switch_count",
}

COUNT_HISTOGRAM_BOUNDS = (0, 1, 2, 3, 5, 10, 20, 50, 100)


def perf_histogram_bucket_key(duration_ms: int, metric_name: Optional[str] = None) -> str:
    clamped = max(0, min(MAX_PERFORMANCE_DURATION_MS, int(duration_ms)))
    bounds = COUNT_HISTOGRAM_BOUNDS if metric_name in COUNT_PERFORMANCE_METRICS else PERF_HISTOGRAM_BOUNDS_MS
    for bound in bounds:
        if clamped <= bound:
            return f"le_{bound}"
    return f"le_{MAX_PERFORMANCE_DURATION_MS}"


def estimate_histogram_percentile_ms(buckets: Dict[str, int], percentile: float) -> Optional[int]:
    """
    Estimates a percentile value from fixed histogram bucket counts.
    Supports both millisecond latency bounds (le_25..le_600000) and unitless count bounds
    (le_0..le_100) by sorting valid `le_<N>` keys numerically. Returns the upper bound of
    the bucket containing the target rank, or None when no valid bucket samples exist.
    """
    if not buckets:
        return None
    counts_by_bound: List[tuple[int, int]] = []
    total = 0
    for key, raw_cnt in buckets.items():
        if not isinstance(key, str) or not key.startswith("le_"):
            continue
        suffix = key[3:]
        if not suffix.isdigit():
            continue
        cnt = int(raw_cnt or 0)
        if cnt > 0:
            counts_by_bound.append((int(suffix), cnt))
            total += cnt
    if total <= 0:
        return None
    counts_by_bound.sort(key=lambda item: item[0])
    pct = max(0.0, min(100.0, float(percentile)))
    target_rank = max(1, int((pct * total + 99) // 100))
    cumulative = 0
    for bound, cnt in counts_by_bound:
        cumulative += cnt
        if cumulative >= target_rank:
            return bound
    return counts_by_bound[-1][0]


def estimate_histogram_p95_ms(buckets: Dict[str, int]) -> Optional[int]:
    """
    Estimates the 95th-percentile latency (ms) from fixed histogram bucket counts.
    Returns the upper bound of the bucket containing the 95th-percentile rank, or None
    when no valid bucket samples exist (never fabricates a percentile).
    """
    return estimate_histogram_percentile_ms(buckets, 95.0)


def estimate_histogram_p50_ms(buckets: Dict[str, int]) -> Optional[int]:
    """Estimates the median (p50) latency (ms) from fixed histogram bucket counts."""
    return estimate_histogram_percentile_ms(buckets, 50.0)


_UUID_OR_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_VERSION_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
_SAFE_ENUM_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_LOCAL_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

LIVE_SESSION_WINDOW_MS = 5 * 60 * 1000
RETENTION_DAYS = 45

AllowedActionKey = Literal[
    "add",
    "remove",
    "follow",
    "inferred_follow",
    "unfollow",
    "like",
    "dislike",
    "not_interested",
    "already_watched",
    "clear",
    "resume_failed",
    "fallback_attempt",
    "fallback_success",
    "cold_start",
    "warm_start",
    "repeat_exposure",
]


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
    # Safe, non-PII watch / retention / experimentation dimensions
    localDay: Optional[str] = Field(default=None, max_length=10)
    entryPoint: Optional[str] = Field(default=None, max_length=48)
    policyVersion: Optional[str] = Field(default=None, max_length=32)
    experimentId: Optional[str] = Field(default=None, max_length=64)
    experimentArm: Optional[str] = Field(default=None, max_length=32)
    actualWatchMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    runtimeMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    qualifiedWatch: Optional[bool] = None
    mediaKind: Optional[
        Literal["movie", "series", "tv_series", "short_drama", "episode", "video", "other"]
    ] = None
    resolveSource: Optional[str] = Field(default=None, max_length=48)
    failureCategory: Optional[str] = Field(default=None, max_length=48)
    apiLevel: Optional[int] = Field(default=None, ge=19, le=50)
    rail: Optional[str] = Field(default=None, max_length=64)
    position: Optional[int] = Field(default=None, ge=0, le=500)
    strategy: Optional[str] = Field(default=None, max_length=64)
    action: Optional[AllowedActionKey] = None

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

    @field_validator("localDay")
    @classmethod
    def _validate_local_day(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            return None
        if not _LOCAL_DAY_RE.match(clean):
            raise ValueError("localDay must use YYYY-MM-DD format.")
        try:
            datetime.strptime(clean, "%Y-%m-%d").date()
        except ValueError as exc:
            raise ValueError("localDay must be a valid calendar date.") from exc
        return clean

    @field_validator(
        "entryPoint",
        "policyVersion",
        "experimentId",
        "experimentArm",
        "resolveSource",
        "failureCategory",
        "rail",
        "strategy",
    )
    @classmethod
    def _validate_safe_dimension_token(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            return None
        if not _SAFE_ENUM_TOKEN_RE.match(clean):
            raise ValueError("Invalid dimension token format.")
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
        if self.coldStart is not None and not (
            self.eventType in ("app_session_started", "watch_session_started", "playback_prepared")
            or (self.eventType == "performance_metric" and self.metricName == "player_first_frame_ms")
        ):
            raise ValueError(
                "coldStart is only supported for app_session_started, watch_session_started, "
                "playback_prepared, or player_first_frame_ms performance_metric."
            )
        if self.eventType == "performance_metric" and (not self.metricName or self.durationMs is None):
            raise ValueError("metricName and durationMs are required when eventType is performance_metric.")
        if self.localDay is not None:
            parsed_date = datetime.strptime(self.localDay, "%Y-%m-%d").date()
            utc_today = datetime.now(timezone.utc).date()
            event_utc_date = datetime.fromtimestamp(self.timestampMs / 1000.0, tz=timezone.utc).date()
            if parsed_date > utc_today + timedelta(days=1) or parsed_date < utc_today - timedelta(days=RETENTION_DAYS):
                raise ValueError(
                    f"localDay must be within the last {RETENTION_DAYS} days and at most +1 day ahead of UTC."
                )
            if abs((parsed_date - event_utc_date).days) > 1:
                raise ValueError("localDay must be within +/- 1 day of event timestampMs UTC date.")
        return self


class AnalyticsIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: List[AnalyticsEventInput] = Field(min_length=1, max_length=50)


AnalyticsRange = Literal["24h", "4d", "7d", "30d"]
InstallHistoryRange = Literal["7d", "30d", "90d", "all"]
