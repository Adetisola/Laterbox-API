"""Strict Pydantic schemas and allowlists for privacy-safe Notification Intelligence telemetry."""

from __future__ import annotations

import re
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NotificationDomain = Literal[
    "movies_tv",
    "inbox",
    "collections",
    "downloads",
    "reminders",
    "system",
]

NotificationOutcome = Literal[
    "evaluated",
    "scheduled",
    "posted",
    "opened",
    "dismissed",
    "actioned",
    "suppressed",
]

NotificationsRange = Literal["24h", "4d", "7d", "30d"]

ALLOWED_NOTIFICATION_DOMAINS = {
    "movies_tv",
    "inbox",
    "collections",
    "downloads",
    "reminders",
    "system",
}

ALLOWED_NOTIFICATION_OUTCOMES = {
    "evaluated",
    "scheduled",
    "posted",
    "opened",
    "dismissed",
    "actioned",
    "suppressed",
}

ALLOWED_SUPPRESSION_REASONS = {
    "fatigue_cap",
    "daily_cap",
    "category_daily_cap",
    "spacing_cooldown",
    "category_spacing_cooldown",
    "global_anti_burst",
    "entity_cooldown",
    "quiet_hours",
    "low_relevance",
    "already_completed",
    "muted_or_hidden",
    "permission_denied",
    "os_permission_denied",
    "channel_disabled",
    "user_toggle_disabled",
    "admin_disabled",
    "missing_push_token",
    "global_paused",
    "feature_disabled",
    "domain_disabled",
    "timing_deferred",
    "candidate_expired",
    "duplicate_recent",
    "stale_candidate",
    "unspecified",
    "none",
}

ALLOWED_ACTION_TYPES = {
    "body_tap",
    "play",
    "open_title",
    "add_to_watchlist",
    "remind_later",
    "remind_when_available",
    "open_link",
    "not_interested",
    "explicit_dismiss",
    "system_dismiss",
}

RETENTION_DAYS = 90

_UUID_OR_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.:-]{4,96}$")
_SAFE_CATEGORY_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_UNSAFE_HTML_RE = re.compile(r"<\s*/?\s*(script|iframe|object|embed|svg|html|style)\b", re.IGNORECASE)


class NotificationEventInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eventId: str = Field(min_length=4, max_length=96)
    installId: str = Field(min_length=4, max_length=96)
    versionCode: int = Field(default=0, ge=0, le=1_000_000)
    domain: NotificationDomain
    category: str = Field(min_length=2, max_length=48)
    tier: Literal[1, 2, 3]
    outcome: NotificationOutcome
    suppressionReason: Optional[str] = Field(default=None, max_length=48)
    actionType: Optional[str] = Field(default=None, max_length=48)
    relevanceScore: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    fatigueScore: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    localHour: Optional[int] = Field(default=None, ge=0, le=23)
    explanation: str = Field(default="", max_length=160)
    timestampMs: int = Field(ge=1_600_000_000_000, le=4_102_444_800_000)

    @field_validator("eventId", "installId")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        clean = value.strip()
        if not _UUID_OR_TOKEN_RE.match(clean):
            raise ValueError("Invalid identifier token.")
        return clean

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SAFE_CATEGORY_RE.match(clean):
            raise ValueError("category must be lowercase snake_case.")
        return clean

    @field_validator("suppressionReason")
    @classmethod
    def _validate_suppression_reason(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        clean = value.strip().lower()
        if not clean:
            return None
        if clean not in ALLOWED_SUPPRESSION_REASONS:
            raise ValueError(f"Unsupported suppressionReason: {clean}")
        return clean

    @field_validator("actionType")
    @classmethod
    def _validate_action_type(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        clean = value.strip().lower()
        if not clean:
            return None
        if clean not in ALLOWED_ACTION_TYPES:
            raise ValueError(f"Unsupported actionType: {clean}")
        return clean

    @field_validator("explanation")
    @classmethod
    def _validate_explanation(cls, value: str) -> str:
        clean = value.strip()
        if _UNSAFE_HTML_RE.search(clean):
            raise ValueError("HTML/script markup is not permitted.")
        return clean

    @model_validator(mode="after")
    def _validate_outcome_fields(self) -> "NotificationEventInput":
        if self.outcome == "suppressed" and not self.suppressionReason:
            self.suppressionReason = "unspecified"
        return self


class NotificationEventsIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: List[NotificationEventInput] = Field(min_length=1, max_length=50)
