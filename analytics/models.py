"""Strict Pydantic schemas and allowlists for anonymous first-party Laterbox analytics."""

from __future__ import annotations

import re
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

ALLOWED_EVENT_TYPES = {
    "app_session_started",
    "app_session_heartbeat",
    "app_session_ended",
    "screen_viewed",
    "feature_used",
    "application_version_seen",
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
    timestampMs: int = Field(ge=1_600_000_000_000, le=4_102_444_800_000)
    isOfflineReplay: bool = False

    @field_validator("eventId", "installId", "sessionId")
    @classmethod
    def _validate_id_token(cls, v: str) -> str:
        clean = v.strip()
        if not _UUID_OR_TOKEN_RE.match(clean):
            raise ValueError("Invalid anonymous identifier format.")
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


class AnalyticsIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: List[AnalyticsEventInput] = Field(min_length=1, max_length=50)


AnalyticsRange = Literal["24h", "4d", "7d", "30d"]
