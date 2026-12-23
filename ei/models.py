"""Strongly typed Pydantic v2 models for Laterbox Experience Intelligence 2.0."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EI_SCHEMA_VERSION = 2

SurfaceScope = Literal["ALL", "MOVIES", "LIBRARY"]
TitleReaction = Literal["LIKE", "DISLIKE"]
FacetType = Literal[
    "EXPLICIT_LIKE",
    "EXPLICIT_DISLIKE",
    "ENDURING_INTEREST",
    "ACTIVE_GOAL",
    "SHORT_TERM_INTENT",
    "TONAL_PREFERENCE",
    "NARRATIVE_PREFERENCE",
    "CHARACTER_PREFERENCE",
    "PACING_PREFERENCE",
    "SETTING_PREFERENCE",
    "REGIONAL_PREFERENCE",
    "AVOIDANCE",
]
AudienceClass = Literal["KIDS_FAMILY", "YOUNG_ADULT", "GENERAL", "MATURE", "UNKNOWN"]


class EiSignalEvent(BaseModel):
    model_config = ConfigDict(extra="ignore")

    eventId: str = Field(min_length=4, max_length=128)
    signalType: str = Field(min_length=2, max_length=64)
    surfaceScope: SurfaceScope = "MOVIES"
    targetKey: str = Field(default="", max_length=256)
    topics: List[str] = Field(default_factory=list, max_length=24)
    isMediaCue: bool = False
    strength: float = Field(default=1.0, ge=0.0, le=10.0)
    createdAtMs: int = Field(ge=0)
    deviceId: str = Field(default="", max_length=128)
    sourceSurface: str = Field(default="", max_length=64)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SignalBatchPushRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deviceId: str = Field(default="", max_length=128)
    events: List[EiSignalEvent] = Field(default_factory=list, max_length=200)
    refreshProfile: bool = True
    seedProfile: Optional["CloudUserProfile"] = None


class SignalBatchPushResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scopeKey: str
    acceptedCount: int
    deduplicatedCount: int
    profileVersion: int
    synthesizedWithCloudModel: bool = False
    profile: "CloudUserProfile"


class UserFacetRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    facetKey: str = Field(min_length=2, max_length=160)
    facetType: FacetType
    surfaceScope: SurfaceScope = "MOVIES"
    displayLabel: str = Field(min_length=1, max_length=120)
    score: float = Field(default=0.0, ge=-10.0, le=10.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    provenance: str = Field(default="cloud_ei", max_length=64)
    evidenceSummary: str = Field(default="", max_length=320)
    evidenceCount: int = Field(default=1, ge=1, le=100000)
    evidenceTypes: List[str] = Field(default_factory=list, max_length=32)
    sourceEventIds: List[str] = Field(default_factory=list, max_length=24)
    firstObservedAtMs: int = Field(default=0, ge=0)
    lastObservedAtMs: int = Field(default=0, ge=0)
    expiresAtMs: Optional[int] = Field(default=None, ge=0)
    hasBehavioralEvidence: bool = True
    decayHalfLifeDays: float = Field(default=21.0, ge=1.0, le=365.0)
    includeInAssistantContext: bool = False
    isSuppressedByUser: bool = False


class ExplicitTitleFeedbackRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    compositeId: str = Field(default="", max_length=160)
    providerId: str = Field(default="moviebox", max_length=64)
    titleId: str = Field(default="", max_length=128)
    canonicalId: str = Field(default="", max_length=160)
    kind: str = Field(default="movie", max_length=32)
    title: str = Field(default="", max_length=240)
    reaction: TitleReaction
    genres: List[str] = Field(default_factory=list, max_length=20)
    updatedAtMs: int = Field(default=0, ge=0)


class CloudUserProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scopeKey: str = Field(default="", max_length=180)
    schemaVersion: int = Field(default=EI_SCHEMA_VERSION, ge=1, le=10)
    profileVersion: int = Field(default=1, ge=0)
    modelVersion: str = Field(default="deterministic-v2", max_length=96)
    updatedAtMs: int = Field(default=0, ge=0)
    lastCloudSynthesisAtMs: int = Field(default=0, ge=0)
    totalSignalsProcessed: int = Field(default=0, ge=0)
    summaryNarrative: str = Field(default="", max_length=800)

    facets: List[UserFacetRecord] = Field(default_factory=list, max_length=200)
    explicitTitleFeedback: List[ExplicitTitleFeedbackRecord] = Field(default_factory=list, max_length=500)
    genrePreferences: Dict[str, float] = Field(default_factory=dict)
    narrativePreferences: Dict[str, float] = Field(default_factory=dict)
    tonalPreferences: Dict[str, float] = Field(default_factory=dict)
    characterDynamics: Dict[str, float] = Field(default_factory=dict)
    pacingPreferences: Dict[str, float] = Field(default_factory=dict)
    settingPreferences: Dict[str, float] = Field(default_factory=dict)
    regionalPreferences: Dict[str, float] = Field(default_factory=dict)
    avoidancePreferences: Dict[str, float] = Field(default_factory=dict)


class UnderstandingRefreshRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    forceCloudSynthesis: bool = False
    seedProfile: Optional[CloudUserProfile] = None


# ---------------------------------------------------------------------------
# Media Content Understanding v2
# ---------------------------------------------------------------------------


class MediaCatalogueItemInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    providerId: str = Field(default="moviebox", max_length=64)
    titleId: str = Field(default="", max_length=128)
    canonicalId: str = Field(default="", max_length=160)
    kind: str = Field(default="movie", max_length=32)
    title: str = Field(min_length=1, max_length=240)
    synopsis: str = Field(default="", max_length=4000)
    genres: List[str] = Field(default_factory=list, max_length=24)
    cast: List[str] = Field(default_factory=list, max_length=24)
    director: str = Field(default="", max_length=160)
    creator: str = Field(default="", max_length=160)
    country: str = Field(default="", max_length=96)
    language: str = Field(default="", max_length=64)
    releaseDate: str = Field(default="", max_length=32)
    imdbRating: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    runtimeMinutes: Optional[int] = Field(default=None, ge=0, le=2000)
    isPopular: bool = False
    addedAtMs: int = Field(default=0, ge=0)


class MediaContentProfileV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    title: str = Field(default="", max_length=240)
    kind: str = Field(default="movie", max_length=32)
    schemaVersion: int = Field(default=EI_SCHEMA_VERSION, ge=1, le=10)
    metadataVersion: str = Field(min_length=4, max_length=64)
    profileVersion: int = Field(default=2, ge=1)
    modelVersion: str = Field(default="deterministic-v2", max_length=96)
    enrichedBy: str = Field(default="deterministic", max_length=64)

    genres: List[str] = Field(default_factory=list, max_length=24)
    subgenres: List[str] = Field(default_factory=list, max_length=24)
    narrativeThemes: List[str] = Field(default_factory=list, max_length=24)
    emotionalTone: List[str] = Field(default_factory=list, max_length=16)
    storyStructure: List[str] = Field(default_factory=list, max_length=16)
    characterDynamics: List[str] = Field(default_factory=list, max_length=16)
    settings: List[str] = Field(default_factory=list, max_length=16)
    pacing: Literal["SLOW_BURN", "MEASURED", "BALANCED", "PROPULSIVE", "INTENSE", "UNKNOWN"] = "UNKNOWN"
    visualStyle: Literal["LIVE_ACTION", "ANIMATED", "DOCUMENTARY", "STYLIZED", "UNKNOWN"] = "UNKNOWN"
    audienceClass: AudienceClass = "UNKNOWN"
    regionalContext: str = Field(default="", max_length=96)
    languageCode: str = Field(default="", max_length=32)
    franchiseStem: str = Field(default="", max_length=128)
    synopsisEvidence: List[str] = Field(default_factory=list, max_length=12)
    synopsisTokens: List[str] = Field(default_factory=list, max_length=36)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    metadataQuality: float = Field(default=0.35, ge=0.0, le=1.0)
    decision1AudienceConfidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    updatedAtMs: int = Field(default=0, ge=0)


class MediaAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    items: List[MediaCatalogueItemInput] = Field(min_length=1, max_length=25)
    forceRefresh: bool = False
    useCloudEnrichment: bool = True


class MediaAnalyzeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profiles: List[MediaContentProfileV2]
    cacheHits: int = 0
    cloudEnrichedCount: int = 0


def compute_metadata_version(item: MediaCatalogueItemInput) -> str:
    payload = {
        "title": item.title.strip().lower(),
        "kind": item.kind.strip().lower(),
        "synopsis": item.synopsis.strip(),
        "genres": sorted(g.strip().lower() for g in item.genres if g.strip()),
        "cast": sorted(c.strip().lower() for c in item.cast if c.strip()),
        "director": item.director.strip().lower(),
        "creator": item.creator.strip().lower(),
        "country": item.country.strip().lower(),
        "language": item.language.strip().lower(),
        "releaseDate": item.releaseDate.strip(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Recommendation Intelligence 2.0
# ---------------------------------------------------------------------------


class RecommendationRequestV2(BaseModel):
    model_config = ConfigDict(extra="ignore")

    candidates: List[MediaCatalogueItemInput] = Field(min_length=1, max_length=160)
    watchHistoryKeys: List[str] = Field(default_factory=list, max_length=200)
    completedKeys: Optional[List[str]] = Field(default=None, max_length=200)
    watchlistKeys: List[str] = Field(default_factory=list, max_length=200)
    hiddenKeys: List[str] = Field(default_factory=list, max_length=200)
    mutedKeys: List[str] = Field(default_factory=list, max_length=200)
    sessionExposureCounts: Dict[str, int] = Field(default_factory=dict)
    surfaceKey: str = Field(default="movies_home", max_length=64)
    useCloudModels: bool = True
    seedProfile: Optional[CloudUserProfile] = None


class RankedRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mediaKey: str
    score: float
    deterministicScore: float
    decision1FitScore: Optional[float] = None
    decision1MismatchProb: Optional[float] = None
    semanticBoost: float = 0.0
    confidence: float = 0.5
    internalReason: str = ""
    matchedDimensions: List[str] = Field(default_factory=list)


class BecauseYouWatchedGroupResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anchorMediaKey: str
    anchorTitle: str
    items: List[RankedRecommendationItem]


class RecommendationResponseV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rankingVersion: str = "ei-rec-2.0"
    profileVersion: int = 1
    usedCloudModel: bool = False
    usedDecision1: bool = False
    degradedToDeterministic: bool = False
    pickedForYou: List[RankedRecommendationItem] = Field(default_factory=list)
    becauseYouWatchedGroups: List[BecauseYouWatchedGroupResponse] = Field(default_factory=list)
    surpriseMe: Optional[RankedRecommendationItem] = None
    recentlyAdded: List[RankedRecommendationItem] = Field(default_factory=list)
    enrichedProfiles: List[MediaContentProfileV2] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Cross-Device Account Synchronization
# ---------------------------------------------------------------------------


class SyncEntityEnvelope(BaseModel):
    model_config = ConfigDict(extra="ignore")

    entityType: Literal[
        "saved_link",
        "collection",
        "link_collection_ref",
        "movie_watchlist",
        "movie_watch_history",
        "movie_watch_cycle",
        "movie_recently_viewed",
        "movie_series_pref",
        "media_collection_ref",
        "movie_reminder",
        "hidden_title",
        "title_feedback",
        "suggestion_dismissal",
        "user_preferences",
    ]
    entityId: str = Field(min_length=1, max_length=180)
    updatedAtMs: int = Field(ge=0)
    deleted: bool = False
    payload: Dict[str, Any] = Field(default_factory=dict)


class AccountSyncPushRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deviceId: str = Field(default="", max_length=128)
    clientProfileVersion: int = Field(default=0, ge=0)
    operationId: str = Field(default="", max_length=128)
    items: List[SyncEntityEnvelope] = Field(default_factory=list, max_length=500)
    events: List[EiSignalEvent] = Field(default_factory=list, max_length=200)
    localProfileSnapshot: Optional[CloudUserProfile] = None


class AccountSyncPullResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scopeKey: str
    serverCursorMs: int
    nextCursorToken: Optional[str] = None
    profileVersion: int
    profile: CloudUserProfile
    items: List[SyncEntityEnvelope]
    hasMore: bool = False


class AccountSyncPushResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scopeKey: str
    serverCursorMs: int
    appliedItems: int
    acceptedSignals: int
    profileVersion: int
    profile: CloudUserProfile


class LinkGuestRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deviceId: str = Field(default="", max_length=128)


# ---------------------------------------------------------------------------
# Controlled Assistant EI Context
# ---------------------------------------------------------------------------


class AssistantEiContextRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    personalContextEnabled: bool = False
    remoteIntelligenceEnabled: bool = True
    intentHint: str = Field(default="", max_length=200)
    maxItems: int = Field(default=8, ge=1, le=20)


class AssistantEiContextResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    permitted: bool
    scopeKey: str
    summaryBlock: str = ""
    interests: List[str] = Field(default_factory=list)
    tonalAndNarrativeCues: List[str] = Field(default_factory=list)
    explicitLikes: List[str] = Field(default_factory=list)
    explicitDislikes: List[str] = Field(default_factory=list)
    profileVersion: int = 0
