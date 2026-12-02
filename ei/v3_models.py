"""Strongly typed Pydantic v2 contracts for Laterbox Experience Intelligence 3.0 (/ei/v3/*)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EI_V3_SCHEMA_VERSION = 3

SurfaceScopeV3 = Literal["ALL", "MOVIES", "LIBRARY", "HOME", "SEARCH", "PLAYER", "DOWNLOADS"]
RefreshStatusV3 = Literal["FRESH", "STALE_REFRESHING", "STALE", "PENDING", "DEGRADED", "NON_PERSONALIZED"]
FeedbackActionV3 = Literal[
    "impression",
    "open",
    "dismiss",
    "playback_start",
    "playback_progress",
    "playback_complete",
    "watchlist_add",
    "watchlist_remove",
    "explicit_like",
    "explicit_dislike",
]


# ---------------------------------------------------------------------------
# Consent & Account Privacy State
# ---------------------------------------------------------------------------


class ConsentStateV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scopeKey: str = ""
    cloudPersonalizationConsent: bool = True
    consentExplicitlySet: bool = False
    consentUpdatedAtMs: int = Field(default=0, ge=0)
    consentSource: str = Field(default="default", max_length=64)
    assistantPersonalContextEnabled: bool = False


class ConsentUpdateRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    cloudPersonalizationConsent: bool
    consentSource: str = Field(default="android_settings", max_length=64)
    invalidateSnapshot: bool = True


class ConsentResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scopeKey: str
    cloudPersonalizationConsent: bool
    consentExplicitlySet: bool
    consentUpdatedAtMs: int
    consentSource: str
    snapshotInvalidated: bool = False


class AccountDataDeletionStatusV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    deletionId: str
    scopeKey: str
    status: Literal["COMPLETED", "PARTIAL", "FAILED"]
    deletedSignals: int = 0
    deletedProfiles: int = 0
    deletedSnapshots: int = 0
    deletedFeedback: int = 0
    deletedSyncItems: int = 0
    deletedSearchRecords: int = 0
    idempotent: bool = True
    completedAtMs: int = 0
    retentionNote: str = (
        "Active personalization profiles, raw signals, search queries, snapshots, and feedback "
        "records have been purged from active storage; temporary encrypted backups expire on standard rotation."
    )


# ---------------------------------------------------------------------------
# Behavioural Signal Ingestion (/ei/v3/ingest)
# ---------------------------------------------------------------------------


class EiV3Event(BaseModel):
    model_config = ConfigDict(extra="ignore")

    eventId: str = Field(min_length=4, max_length=128)
    schemaVersion: int = Field(default=EI_V3_SCHEMA_VERSION, ge=1, le=20)
    signalType: str = Field(min_length=2, max_length=64)
    surfaceScope: SurfaceScopeV3 = "MOVIES"
    sourceSurface: str = Field(default="", max_length=64)
    entryPoint: str = Field(default="", max_length=64)
    sessionId: str = Field(default="", max_length=128)
    sequenceNumber: Optional[int] = Field(default=None, ge=0)
    targetKey: str = Field(default="", max_length=256)
    searchQuery: Optional[str] = Field(default=None, max_length=512)
    searchPosition: Optional[int] = Field(default=None, ge=0, le=500)
    searchFilters: Dict[str, Any] = Field(default_factory=dict)
    recommendationId: Optional[str] = Field(default=None, max_length=128)
    strategy: Optional[str] = Field(default=None, max_length=64)
    railId: Optional[str] = Field(default=None, max_length=64)
    topics: List[str] = Field(default_factory=list, max_length=32)
    isMediaCue: bool = False
    strength: float = Field(default=1.0, ge=0.0, le=10.0)
    actualWatchDurationMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    positionMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    durationMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    createdAtMs: int = Field(ge=0)
    deviceId: str = Field(default="", max_length=128)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class IngestBatchRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deviceId: str = Field(default="", max_length=128)
    sessionId: str = Field(default="", max_length=128)
    schemaVersion: int = Field(default=EI_V3_SCHEMA_VERSION, ge=1, le=20)
    clientConsentState: Optional[bool] = None
    events: List[EiV3Event] = Field(default_factory=list, max_length=250)


class RejectedEventV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    eventId: str
    reason: str


class IngestBatchResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    scopeKey: str
    consentActive: bool
    acceptedIds: List[str] = Field(default_factory=list)
    deduplicatedIds: List[str] = Field(default_factory=list)
    rejectedEvents: List[RejectedEventV3] = Field(default_factory=list)
    acceptedCount: int = 0
    deduplicatedCount: int = 0
    rejectedCount: int = 0
    profileDirty: bool = False
    snapshotDirty: bool = False
    dirtySignalCount: int = 0
    refreshRecommended: bool = False


# ---------------------------------------------------------------------------
# Cloud User Understanding (/ei/v3/understanding)
# ---------------------------------------------------------------------------


class ProfileEvidenceV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    eventId: str = ""
    signalType: str = ""
    summary: str = Field(default="", max_length=240)
    observedAtMs: int = Field(default=0, ge=0)


class EmergingInterestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = Field(min_length=1, max_length=96)
    kind: str = Field(default="theme", max_length=48)
    strength: float = Field(default=0.5, ge=0.0, le=5.0)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    firstSeenAtMs: int = Field(default=0, ge=0)
    lastSeenAtMs: int = Field(default=0, ge=0)
    evidence: List[ProfileEvidenceV3] = Field(default_factory=list, max_length=8)


class SessionIntentStateV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sessionId: str = ""
    intentLabel: str = Field(default="", max_length=160)
    intentConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    recentQueries: List[str] = Field(default_factory=list, max_length=20)
    exploredMediaKeys: List[str] = Field(default_factory=list, max_length=32)
    abandonedMediaKeys: List[str] = Field(default_factory=list, max_length=16)
    classification: Literal[
        "UNKNOWN",
        "CASUAL_BROWSING",
        "EXPLORING",
        "STRONG_VIEWING_INTENT",
        "REPEATED_INTEREST",
        "ABANDONED_EXPLORATION",
    ] = "UNKNOWN"
    updatedAtMs: int = Field(default=0, ge=0)


class UserUnderstandingProfileV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    scopeKey: str = ""
    profileVersion: int = Field(default=1, ge=0)
    modelVersion: str = Field(default="deterministic-v3", max_length=96)
    synthesizedByModel: str = Field(default="", max_length=96)
    fallbackUsed: bool = False
    consentActive: bool = True

    summaryNarrative: str = Field(default="", max_length=900)
    explorationAppetite: float = Field(default=0.5, ge=0.0, le=1.0)
    confidence: float = Field(default=0.35, ge=0.0, le=1.0)

    longTermInterests: Dict[str, float] = Field(default_factory=dict)
    recentInterests: Dict[str, float] = Field(default_factory=dict)
    explicitPreferences: Dict[str, float] = Field(default_factory=dict)
    inferredPreferences: Dict[str, float] = Field(default_factory=dict)
    negativePreferences: Dict[str, float] = Field(default_factory=dict)
    storytellingStyles: Dict[str, float] = Field(default_factory=dict)
    pacingPreferences: Dict[str, float] = Field(default_factory=dict)
    moodPreferences: Dict[str, float] = Field(default_factory=dict)
    creatorAffinities: Dict[str, float] = Field(default_factory=dict)
    franchiseAffinities: Dict[str, float] = Field(default_factory=dict)
    languagePreferences: Dict[str, float] = Field(default_factory=dict)
    emergingInterests: List[EmergingInterestV3] = Field(default_factory=list, max_length=24)
    sessionIntent: SessionIntentStateV3 = Field(default_factory=SessionIntentStateV3)
    evidenceRefs: List[ProfileEvidenceV3] = Field(default_factory=list, max_length=40)

    dirty: bool = False
    dirtySignalCount: int = 0
    totalSignalsProcessed: int = 0
    lastSignalAtMs: int = 0
    lastSynthesizedAtMs: int = 0
    updatedAtMs: int = 0


class UnderstandingRefreshRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    forceCloudSynthesis: bool = False
    reconstructionMode: Literal["incremental", "deep"] = "incremental"


class UnderstandingResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    scopeKey: str
    consentActive: bool
    exists: bool
    synthesizedWithCloudModel: bool = False
    refreshStatus: str = "OK"
    profile: Optional[UserUnderstandingProfileV3] = None


# ---------------------------------------------------------------------------
# Sharded Cloud Catalog Understanding Index
# ---------------------------------------------------------------------------


class CatalogRecordV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    canonicalId: str = Field(default="", max_length=160)
    imdbId: str = Field(default="", max_length=32)
    tmdbId: str = Field(default="", max_length=32)
    providerId: str = Field(default="moviebox", max_length=64)
    titleId: str = Field(default="", max_length=128)
    title: str = Field(min_length=1, max_length=240)
    originalTitle: str = Field(default="", max_length=240)
    synopsis: str = Field(default="", max_length=2000)
    genres: List[str] = Field(default_factory=list, max_length=16)
    themes: List[str] = Field(default_factory=list, max_length=16)
    keywords: List[str] = Field(default_factory=list, max_length=24)
    cast: List[str] = Field(default_factory=list, max_length=16)
    directors: List[str] = Field(default_factory=list, max_length=8)
    writers: List[str] = Field(default_factory=list, max_length=8)
    releaseDate: str = Field(default="", max_length=32)
    country: str = Field(default="", max_length=64)
    language: str = Field(default="", max_length=48)
    runtimeMinutes: Optional[int] = Field(default=None, ge=0, le=2000)
    format: str = Field(default="movie", max_length=32)
    franchiseStem: str = Field(default="", max_length=128)
    relatedKeys: List[str] = Field(default_factory=list, max_length=16)
    posterUrl: str = Field(default="", max_length=512)
    imdbRating: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    popularityScore: float = Field(default=0.0, ge=0.0)
    available: bool = True
    metadataVersion: str = Field(default="", max_length=64)
    embedding256: Optional[List[float]] = Field(default=None, max_length=1536)
    embeddingModel: str = Field(default="", max_length=64)
    updatedAtMs: int = Field(default=0, ge=0)


class CatalogShardV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    shardId: str
    schemaVersion: int = EI_V3_SCHEMA_VERSION
    version: int = 1
    updatedAtMs: int = 0
    records: Dict[str, CatalogRecordV3] = Field(default_factory=dict)


class CatalogIndexStatsV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shardCount: int = 0
    totalRecords: int = 0
    embeddedRecords: int = 0
    firestoreReads: int = 0
    firestoreWrites: int = 0
    inMemoryCacheHits: int = 0
    inMemoryCacheMisses: int = 0


# ---------------------------------------------------------------------------
# Cloud Homepage Composition (/ei/v3/compose)
# ---------------------------------------------------------------------------


class HomepageRailItemV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    canonicalId: str = Field(default="", max_length=160)
    titleId: str = Field(default="", max_length=128)
    kind: str = Field(default="movie", max_length=32)
    title: str = Field(default="", max_length=240)
    posterUrl: str = Field(default="", max_length=512)
    releaseDate: str = Field(default="", max_length=32)
    genres: List[str] = Field(default_factory=list, max_length=12)
    imdbRating: Optional[float] = None
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    recommendationId: str = Field(default="", max_length=128)
    reason: str = Field(default="", max_length=240)
    matchedThemes: List[str] = Field(default_factory=list, max_length=8)


class HomepageRailV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    strategy: str = Field(default="personalized_discovery", max_length=64)
    priority: int = Field(default=0, ge=0, le=100)
    maxItems: int = Field(default=14, ge=1, le=50)
    recommendationId: str = Field(default="", max_length=128)
    reasoning: str = Field(default="", max_length=280)
    anchorMediaKey: Optional[str] = Field(default=None, max_length=160)
    items: List[HomepageRailItemV3] = Field(default_factory=list, max_length=50)


class HomepageCompositionV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    version: int = EI_V3_SCHEMA_VERSION
    snapshotId: str
    scopeKey: str = ""
    generatedAtMs: int = Field(default=0, ge=0)
    expiresAtMs: int = Field(default=0, ge=0)
    staleUntilMs: int = Field(default=0, ge=0)
    profileVersion: int = Field(default=0, ge=0)
    sessionContextVersion: str = Field(default="", max_length=128)
    consentActive: bool = True
    personalized: bool = False
    refreshStatus: RefreshStatusV3 = "FRESH"
    usedCloudModel: bool = False
    usedDecision1: bool = False
    modelUsed: str = Field(default="", max_length=96)
    fallbackUsed: bool = False
    catalogSource: str = Field(default="cloud_catalog", max_length=64)
    rails: List[HomepageRailV3] = Field(default_factory=list, max_length=20)
    surpriseMe: Optional[HomepageRailItemV3] = None


class ComposeRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    surfaceKey: str = Field(default="movies_home", max_length=64)
    sessionId: str = Field(default="", max_length=128)
    refresh: bool = False
    watchHistoryKeys: List[str] = Field(default_factory=list, max_length=200)
    completedKeys: List[str] = Field(default_factory=list, max_length=200)
    watchlistKeys: List[str] = Field(default_factory=list, max_length=200)
    hiddenKeys: List[str] = Field(default_factory=list, max_length=200)
    mutedKeys: List[str] = Field(default_factory=list, max_length=200)
    recentSearchHints: List[str] = Field(default_factory=list, max_length=12)


class ComposeResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    composition: HomepageCompositionV3
    servedFromCache: bool = False
    refreshTriggered: bool = False
    leaseActive: bool = False


# ---------------------------------------------------------------------------
# Recommendation Impressions & Outcomes Feedback (/ei/v3/feedback)
# ---------------------------------------------------------------------------


class FeedbackEventV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    feedbackId: str = Field(min_length=4, max_length=128)
    recommendationId: str = Field(min_length=1, max_length=128)
    snapshotId: str = Field(default="", max_length=128)
    railId: str = Field(default="", max_length=64)
    strategy: str = Field(default="", max_length=64)
    mediaKey: str = Field(min_length=1, max_length=160)
    action: FeedbackActionV3
    positionIndex: Optional[int] = Field(default=None, ge=0, le=200)
    visibleMs: Optional[int] = Field(default=None, ge=0, le=3_600_000)
    watchDurationMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    completed: bool = False
    genres: List[str] = Field(default_factory=list, max_length=12)
    themes: List[str] = Field(default_factory=list, max_length=12)
    createdAtMs: int = Field(ge=0)


class FeedbackBatchRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    events: List[FeedbackEventV3] = Field(default_factory=list, max_length=200)


class FeedbackBatchResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    scopeKey: str
    acceptedIds: List[str] = Field(default_factory=list)
    deduplicatedIds: List[str] = Field(default_factory=list)
    acceptedCount: int = 0
    deduplicatedCount: int = 0
    profileDirty: bool = False


class EvaluationMetricsV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    impressions: int = 0
    opens: int = 0
    dismissals: int = 0
    playbackStarts: int = 0
    completions: int = 0
    watchlistAdds: int = 0
    totalWatchDurationMs: int = 0
    openRate: float = 0.0
    playbackConversionRate: float = 0.0
    completionContributionRate: float = 0.0
    watchlistConversionRate: float = 0.0
    dismissalRate: float = 0.0
    uniqueRecommendedCount: int = 0
    uniqueGenresExploredCount: int = 0
    strategyBreakdown: Dict[str, Dict[str, int]] = Field(default_factory=dict)
