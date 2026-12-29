"""Pydantic v2 request and response schemas for Laterbox Watch Party V1."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class WatchPartyQueueItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content_type: Optional[str] = None
    provider_id: Optional[str] = None
    subject_id: Optional[str] = None
    season_number: Optional[int] = None
    episode_number: Optional[int] = None
    content_title: Optional[str] = None
    episode_title: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    release_year: Optional[str] = None
    canonical_duration_ms: Optional[int] = None


class CreateWatchPartyRequest(WatchPartyQueueItem):
    party_name: Optional[str] = None
    queue: List[WatchPartyQueueItem] = Field(default_factory=list, max_length=4)
    start_mode: Optional[str] = "now"
    scheduled_start_at_ms: Optional[int] = None
    passcode: Optional[str] = None
    alias: Optional[str] = None
    host_alias: Optional[str] = None


class QueueUpdateRequest(BaseModel):
    expected_revision: int = Field(ge=0)
    session_id: Optional[str] = Field(default=None, max_length=128)
    queue: List[WatchPartyQueueItem] = Field(default_factory=list, max_length=4)


class QueueAdvanceRequest(BaseModel):
    expected_revision: int = Field(ge=0)
    session_id: Optional[str] = Field(default=None, max_length=128)


class JoinWatchPartyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    alias: Optional[str] = None
    passcode: Optional[str] = Field(default=None, max_length=128)


class VerifyPasscodeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    passcode: Optional[str] = Field(default=None, max_length=128)


class HeartbeatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: Optional[str] = None
    reported_duration_ms: Optional[int] = None
    playback_position_ms: Optional[int] = None
    client_ended: Optional[bool] = None
    queue_position: Optional[int] = Field(default=None, ge=0)


class LeaveWatchPartyRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: Optional[str] = None


class SendReactionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    reaction_id: Optional[str] = None
    session_id: Optional[str] = None


class WatchPartyReactionEvent(BaseModel):
    event_id: int
    participant_id: str
    reaction_id: str
    created_at_ms: int


class WatchPartyReactionsResponse(BaseModel):
    events: List[WatchPartyReactionEvent] = Field(default_factory=list)
    latest_event_id: int
    room_state: str
    server_time_ms: int


class WatchPartyMyParticipant(BaseModel):
    participant_id: str
    display_alias: str
    is_anonymous: bool
    role: str
    presence: str
    joined_at_ms: int
    last_heartbeat_at_ms: int
    session_id: str


class WatchPartyParticipantPublic(BaseModel):
    participant_id: str
    display_alias: str
    is_anonymous: bool
    role: str
    presence: str
    is_me: bool


class WatchPartyRoomResponse(BaseModel):
    invite_token: str
    invite_url: str
    party_name: str
    state: str
    content_type: str
    provider_id: str
    subject_id: str
    season_number: Optional[int] = None
    episode_number: Optional[int] = None
    content_title: str
    episode_title: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    release_year: Optional[str] = None
    duration_ms: int
    duration_source: str
    scheduled_start_at_ms: int
    playback_started_at_ms: Optional[int] = None
    target_position_ms: int
    server_time_ms: int
    completed_at_ms: Optional[int] = None
    requires_passcode: bool
    host_alias: str
    active_participant_count: int
    is_member: bool
    can_rejoin: bool
    start_mode: Optional[str] = None
    my_participant: Optional[WatchPartyMyParticipant] = None
    queue: List[WatchPartyQueueItem] = Field(default_factory=list)
    queue_position: int = 0
    queue_revision: int = 0
    participants: List[WatchPartyParticipantPublic] = Field(default_factory=list)


class MyActiveRoomsResponse(BaseModel):
    rooms: List[WatchPartyRoomResponse] = Field(default_factory=list)
    server_time_ms: int


class WatchPartyHistoryItem(BaseModel):
    invite_token: str
    party_name: str
    state: str
    content_type: str
    provider_id: str
    subject_id: str
    season_number: Optional[int] = None
    episode_number: Optional[int] = None
    content_title: str
    episode_title: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    release_year: Optional[str] = None
    duration_ms: int
    duration_source: str = "fallback_default"
    start_mode: str
    requires_passcode: bool
    my_role: str
    my_alias: Optional[str] = None
    my_is_anonymous: bool = False
    host_alias: str
    created_at_ms: int
    scheduled_start_at_ms: int
    completed_at_ms: Optional[int] = None


class MyWatchPartyHistoryResponse(BaseModel):
    rooms: List[WatchPartyHistoryItem] = Field(default_factory=list)
    next_cursor: Optional[str] = None
    has_more: bool = False
    server_time_ms: int


class VerifyPasscodeResponse(BaseModel):
    valid: bool


class WatchPartyShareMetadataResponse(BaseModel):
    invite_token: str
    party_name: str
    state: str
    content_type: str
    content_title: str
    episode_title: Optional[str] = None
    season_number: Optional[int] = None
    episode_number: Optional[int] = None
    poster_url: Optional[str] = None
    scheduled_start_at_ms: int
    requires_passcode: bool
    active_participant_count: int
    server_time_ms: int
