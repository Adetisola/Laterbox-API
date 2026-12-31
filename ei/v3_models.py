"""Strongly typed Pydantic v2 contracts for Laterbox Experience Intelligence 3.0 (/ei/v3/*)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EI_V3_SCHEMA_VERSION = 3
MAX_PROCESSED_EVENT_IDS = 250
MAX_SEMANTIC_DEDUPE_KEYS = 500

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
    "reaction_cleared",
    "unhide",
]

_LEGACY_FEEDBACK_ACTION_MAP: Dict[str, str] = {
    "like": "explicit_like",
    "dislike": "explicit_dislike",
    "hide": "dismiss",
}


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
    assistantPersonalContextEnabled: bool = True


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
    seasonNumber: Optional[int] = Field(default=None, ge=0, le=200)
    episodeNumber: Optional[int] = Field(default=None, ge=0, le=5000)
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

    @field_validator("recentQueries", mode="before")
    @classmethod
    def _clamp_recent_queries(cls, value: Any) -> Any:
        return value[-20:] if isinstance(value, list) else value

    @field_validator("exploredMediaKeys", mode="before")
    @classmethod
    def _clamp_explored_keys(cls, value: Any) -> Any:
        return value[-32:] if isinstance(value, list) else value

    @field_validator("abandonedMediaKeys", mode="before")
    @classmethod
    def _clamp_abandoned_keys(cls, value: Any) -> Any:
        return value[-16:] if isinstance(value, list) else value

    @field_validator("intentLabel", mode="before")
    @classmethod
    def _clamp_intent_label(cls, value: Any) -> Any:
        return value[:160] if isinstance(value, str) else value


class RegionalPreferenceEntryV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    weight: float = Field(default=0.0, ge=-5.0, le=6.0)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    evidenceCount: int = Field(default=0, ge=0)
    firstObservedAtMs: int = Field(default=0, ge=0)
    lastObservedAtMs: int = Field(default=0, ge=0)
    recentWeight: float = Field(default=0.0, ge=0.0, le=5.0)
    longTermWeight: float = Field(default=0.0, ge=0.0, le=6.0)
    negativeWeight: float = Field(default=0.0, ge=0.0, le=5.0)
    provenance: List[str] = Field(default_factory=list, max_length=12)

    @field_validator("provenance", mode="before")
    @classmethod
    def _clamp_provenance(cls, value: Any) -> Any:
        return value[-12:] if isinstance(value, list) else value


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
    negativeGenreAttribution: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    storytellingStyles: Dict[str, float] = Field(default_factory=dict)
    pacingPreferences: Dict[str, float] = Field(default_factory=dict)
    moodPreferences: Dict[str, float] = Field(default_factory=dict)
    creatorAffinities: Dict[str, float] = Field(default_factory=dict)
    franchiseAffinities: Dict[str, float] = Field(default_factory=dict)
    languagePreferences: Dict[str, float] = Field(default_factory=dict)
    originalLanguagePreferences: Dict[str, RegionalPreferenceEntryV3] = Field(default_factory=dict)
    productionCountryPreferences: Dict[str, RegionalPreferenceEntryV3] = Field(default_factory=dict)
    cinemaIndustryPreferences: Dict[str, RegionalPreferenceEntryV3] = Field(default_factory=dict)
    audioTrackPreferences: Dict[str, float] = Field(default_factory=dict)
    subtitleLanguagePreferences: Dict[str, float] = Field(default_factory=dict)
    emergingInterests: List[EmergingInterestV3] = Field(default_factory=list, max_length=24)
    sessionIntent: SessionIntentStateV3 = Field(default_factory=SessionIntentStateV3)
    evidenceRefs: List[ProfileEvidenceV3] = Field(default_factory=list, max_length=40)
    processedEventIds: List[str] = Field(default_factory=list, max_length=MAX_PROCESSED_EVENT_IDS)
    processedSemanticKeys: List[str] = Field(default_factory=list, max_length=MAX_SEMANTIC_DEDUPE_KEYS)

    @field_validator("processedEventIds", mode="before")
    @classmethod
    def _clamp_processed_event_ids(cls, value: Any) -> Any:
        return value[-MAX_PROCESSED_EVENT_IDS:] if isinstance(value, list) else value

    @field_validator("processedSemanticKeys", mode="before")
    @classmethod
    def _clamp_processed_semantic_keys(cls, value: Any) -> Any:
        return value[-MAX_SEMANTIC_DEDUPE_KEYS:] if isinstance(value, list) else value

    @field_validator("evidenceRefs", mode="before")
    @classmethod
    def _clamp_evidence_refs(cls, value: Any) -> Any:
        return value[-40:] if isinstance(value, list) else value

    @field_validator("emergingInterests", mode="before")
    @classmethod
    def _clamp_emerging_interests(cls, value: Any) -> Any:
        return value[:24] if isinstance(value, list) else value

    @field_validator("summaryNarrative", mode="before")
    @classmethod
    def _clamp_summary_narrative(cls, value: Any) -> Any:
        return value[:900] if isinstance(value, str) else value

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


StreamStatusV3 = Literal["UNKNOWN", "PLAYABLE", "UNAVAILABLE"]
HydrationStatusV3 = Literal["BASIC", "PARTIAL", "COMPLETE"]
EnrichmentStatusV3 = Literal["PENDING", "COMPLETED", "FAILED"]


class ProviderPresenceV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    providerId: str = Field(min_length=1, max_length=64)
    providerItemId: str = Field(min_length=1, max_length=128)
    mediaKey: str = Field(default="", max_length=160)
    detailPath: str = Field(default="", max_length=256)
    catalogAvailable: bool = True
    providerAvailable: bool = True
    streamStatus: StreamStatusV3 = "UNKNOWN"
    streamVerifiedAtMs: int = Field(default=0, ge=0)
    lastPlaybackSuccessAtMs: int = Field(default=0, ge=0)
    lastPlaybackFailureAtMs: int = Field(default=0, ge=0)
    lastFailureCategory: str = Field(default="", max_length=64)
    consecutiveEmptyFailures: int = Field(default=0, ge=0)
    hasResourceFlag: Optional[bool] = Field(default=None)
    resourceRecoveredAtMs: int = Field(default=0, ge=0)
    availabilityVersion: int = Field(default=1, ge=1)
    metadataVersion: str = Field(default="", max_length=64)
    lastVerifiedAtMs: int = Field(default=0, ge=0)
    dubs: List[Dict[str, str]] = Field(default_factory=list, max_length=16)


class SeasonSummaryV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    seasonNumber: int = Field(ge=1, le=500)
    episodeCount: int = Field(default=0, ge=0, le=5000)
    allEpisodes: List[int] = Field(default_factory=list, max_length=2000)


class CatalogRecordV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    canonicalId: str = Field(default="", max_length=160)
    mediaKey: str = Field(min_length=1, max_length=160)
    imdbId: str = Field(default="", max_length=32)
    tmdbId: str = Field(default="", max_length=32)
    providerId: str = Field(default="moviebox", max_length=64)
    titleId: str = Field(default="", max_length=128)
    title: str = Field(min_length=1, max_length=240)
    normalizedTitle: str = Field(default="", max_length=240)
    originalTitle: str = Field(default="", max_length=240)
    alternativeTitles: List[str] = Field(default_factory=list, max_length=16)
    synopsis: str = Field(default="", max_length=2000)
    genres: List[str] = Field(default_factory=list, max_length=16)
    themes: List[str] = Field(default_factory=list, max_length=16)
    narrativeCharacteristics: List[str] = Field(default_factory=list, max_length=16)
    keywords: List[str] = Field(default_factory=list, max_length=24)
    cast: List[str] = Field(default_factory=list, max_length=16)
    directors: List[str] = Field(default_factory=list, max_length=8)
    creators: List[str] = Field(default_factory=list, max_length=8)
    writers: List[str] = Field(default_factory=list, max_length=8)
    seasons: List[SeasonSummaryV3] = Field(default_factory=list, max_length=100)
    episodeCount: Optional[int] = Field(default=None, ge=0, le=20000)
    releaseDate: str = Field(default="", max_length=32)
    releaseYear: Optional[int] = Field(default=None, ge=1880, le=2100)
    country: str = Field(default="", max_length=64)
    language: str = Field(default="", max_length=48)
    originalLanguageCode: str = Field(default="", max_length=32)
    originalLanguageName: str = Field(default="", max_length=48)
    audioLanguages: List[str] = Field(default_factory=list, max_length=16)
    subtitleLanguages: List[str] = Field(default_factory=list, max_length=16)
    productionCountries: List[str] = Field(default_factory=list, max_length=8)
    cinemaIndustryClusters: List[str] = Field(default_factory=list, max_length=6)
    regionalOriginConfidence: float = Field(default=0.0, ge=0.0, le=1.0)
    regionalOriginSources: List[str] = Field(default_factory=list, max_length=8)

    @field_validator("productionCountries", mode="before")
    @classmethod
    def _clamp_production_countries(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return list(value)[:8]
        return value

    @field_validator("cinemaIndustryClusters", mode="before")
    @classmethod
    def _clamp_cinema_industry_clusters(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return list(value)[:6]
        return value

    @field_validator("regionalOriginSources", mode="before")
    @classmethod
    def _clamp_regional_origin_sources(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return list(value)[:8]
        return value
    runtimeMinutes: Optional[int] = Field(default=None, ge=0, le=2000)
    format: str = Field(default="", max_length=32)
    contentType: str = Field(default="", max_length=32)
    franchiseStem: str = Field(default="", max_length=128)
    relatedKeys: List[str] = Field(default_factory=list, max_length=16)
    relatedCanonicalIds: List[str] = Field(default_factory=list, max_length=16)
    posterUrl: str = Field(default="", max_length=512)
    posterWidth: Optional[int] = Field(default=None, ge=1, le=20000)
    posterHeight: Optional[int] = Field(default=None, ge=1, le=20000)
    backdropUrl: str = Field(default="", max_length=512)
    backdropWidth: Optional[int] = Field(default=None, ge=1, le=20000)
    backdropHeight: Optional[int] = Field(default=None, ge=1, le=20000)
    artworkRefs: Dict[str, str] = Field(default_factory=dict)
    imdbRating: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    imdbRatingCount: Optional[int] = Field(default=None, ge=0)
    popularityScore: float = Field(default=0.0, ge=0.0)

    providers: Dict[str, ProviderPresenceV3] = Field(default_factory=dict)
    available: bool = True

    metadataConfidence: float = Field(default=0.5, ge=0.0, le=1.0)
    metadataVersion: str = Field(default="", max_length=64)
    hydrationStatus: HydrationStatusV3 = "BASIC"
    hydrationAttempts: int = Field(default=0, ge=0)
    lastHydrationAttemptAtMs: int = Field(default=0, ge=0)
    lastHydrationError: str = Field(default="", max_length=128)
    hydratedAtMs: int = Field(default=0, ge=0)

    enrichmentStatus: EnrichmentStatusV3 = "PENDING"
    enrichmentAttempts: int = Field(default=0, ge=0)
    enrichedAtMs: int = Field(default=0, ge=0)
    enrichmentModel: str = Field(default="", max_length=64)
    enrichmentError: str = Field(default="", max_length=128)
    enrichmentSources: List[str] = Field(default_factory=list, max_length=12)

    embedding256: Optional[List[float]] = Field(default=None, max_length=1536)
    embeddingModel: str = Field(default="", max_length=64)
    embeddingVersion: int = Field(default=1, ge=1)
    embeddingDimensionality: int = Field(default=256, ge=64, le=1536)
    embeddingSourceMetadataVersion: str = Field(default="", max_length=64)
    embeddingGeneratedAtMs: int = Field(default=0, ge=0)

    lastIndexedAtMs: int = Field(default=0, ge=0)
    updatedAtMs: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _populate_canonical_defaults(self) -> "CatalogRecordV3":
        if not self.canonicalId:
            self.canonicalId = self.mediaKey
        fmt = (self.contentType or self.format or "movie").strip().lower()
        if fmt in ("tv", "tv_series", "tv-series", "series", "show"):
            fmt = "series"
        elif fmt in ("film", "feature"):
            fmt = "movie"
        self.contentType = fmt
        self.format = fmt
        if not self.normalizedTitle and self.title:
            self.normalizedTitle = " ".join(
                "".join(ch.lower() if ch.isalnum() else " " for ch in self.title).split()
            )
        if not self.titleId and ":" in self.mediaKey:
            _, item_part = self.mediaKey.split(":", 1)
            self.titleId = item_part
        if self.releaseYear is None and self.releaseDate:
            digits = self.releaseDate[:4]
            if digits.isdigit() and 1880 <= int(digits) <= 2100:
                self.releaseYear = int(digits)
        if self.providerId and (self.titleId or self.mediaKey) and self.providerId not in self.providers:
            item_id = self.titleId or (self.mediaKey.split(":", 1)[1] if ":" in self.mediaKey else self.mediaKey)
            if item_id:
                self.providers[self.providerId] = ProviderPresenceV3(
                    providerId=self.providerId,
                    providerItemId=item_id,
                    mediaKey=self.mediaKey or f"{self.providerId}:{item_id}",
                    catalogAvailable=self.available,
                    providerAvailable=self.available,
                )
        return self


class CatalogShardV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    shardId: str
    schemaVersion: int = EI_V3_SCHEMA_VERSION
    version: int = 1
    updatedAtMs: int = 0
    migratedToPerRecordDocs: bool = False
    recordCount: int = 0
    canonicalIds: List[str] = Field(default_factory=list)
    lookupIndex: Dict[str, str] = Field(default_factory=dict)
    records: Dict[str, CatalogRecordV3] = Field(default_factory=dict)


class CatalogIndexStatsV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shardCount: int = 0
    totalRecords: int = 0
    totalProviderMappings: int = 0
    hydratedRecords: int = 0
    enrichedRecords: int = 0
    embeddedRecords: int = 0
    playableVerifiedRecords: int = 0
    unavailableRecords: int = 0
    unknownStreamRecords: int = 0
    hydrationFailures: int = 0
    embeddingFailures: int = 0
    migratedShardCount: int = 0
    perRecordStorageActive: bool = False
    firestoreReads: int = 0
    firestoreWrites: int = 0
    inMemoryCacheHits: int = 0
    inMemoryCacheMisses: int = 0


class CatalogSyncCursorV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sliceIndex: int = Field(default=0, ge=0)
    page: int = Field(default=1, ge=1, le=500)
    categoryLabel: str = Field(default="home", max_length=64)
    channelId: int = Field(default=0, ge=0, le=10)
    sort: str = Field(default="ForYou", max_length=32)
    genre: Optional[str] = Field(default=None, max_length=64)
    lastPageSignature: str = Field(default="", max_length=64)
    completedFullCycleCount: int = Field(default=0, ge=0)


class CatalogIngestionStatusV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    status: Literal["IDLE", "RUNNING", "PARTIAL", "RATE_LIMITED", "COMPLETED", "FAILED"] = "IDLE"
    lastSuccessfulSyncAtMs: int = 0
    lastAttemptAtMs: int = 0
    lastError: str = ""
    cursor: CatalogSyncCursorV3 = Field(default_factory=CatalogSyncCursorV3)
    pagesProcessedTotal: int = 0
    titlesDiscoveredTotal: int = 0
    titlesUpdatedTotal: int = 0
    detailsHydratedTotal: int = 0
    pendingHydrationCount: int = 0
    enrichedCompletedCount: int = 0
    enrichedPendingCount: int = 0
    enrichedFailedCount: int = 0
    embeddedCount: int = 0
    upstream429Count: int = 0
    upstream5xxCount: int = 0
    retryCount: int = 0
    failedJobsCount: int = 0
    lastRunLatencyMs: int = 0
    lockOwner: str = ""
    lockExpiresAtMs: int = 0


class AdminCatalogSyncRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    categories: List[str] = Field(default_factory=list, max_length=16)
    maxPages: Optional[int] = Field(default=None, ge=1, le=60)
    hydrateDetails: bool = True
    maxHydrateItems: Optional[int] = Field(default=None, ge=0, le=60)
    runEnrichment: bool = True
    maxEnrichItems: Optional[int] = Field(default=None, ge=0, le=20)
    runEmbeddings: bool = True
    maxEmbedItems: Optional[int] = Field(default=None, ge=0, le=100)
    verifyStreams: bool = True
    maxVerifyStreams: Optional[int] = Field(default=None, ge=0, le=30)
    resetCursor: bool = False


class AdminCatalogSyncResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool = True
    alreadyRunning: bool = False
    stoppedEarlyReason: str = ""
    pagesProcessed: int = 0
    titlesDiscovered: int = 0
    titlesUpdated: int = 0
    detailsHydrated: int = 0
    enrichedCount: int = 0
    embeddedCount: int = 0
    streamsVerified: int = 0
    latencyMs: int = 0
    status: CatalogIngestionStatusV3
    indexStats: CatalogIndexStatsV3


# ---------------------------------------------------------------------------
# Cloud Homepage Composition (/ei/v3/compose)
# ---------------------------------------------------------------------------


class HomepageRailItemV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    canonicalId: str = Field(default="", max_length=160)
    titleId: str = Field(default="", max_length=128)
    providerId: str = Field(default="moviebox", max_length=64)
    providerItemId: str = Field(default="", max_length=128)
    detailPath: str = Field(default="", max_length=256)
    kind: str = Field(default="movie", max_length=32)
    title: str = Field(default="", max_length=240)
    posterUrl: str = Field(default="", max_length=512)
    posterWidth: Optional[int] = Field(default=None, ge=1, le=20000)
    posterHeight: Optional[int] = Field(default=None, ge=1, le=20000)
    backdropUrl: str = Field(default="", max_length=512)
    backdropWidth: Optional[int] = Field(default=None, ge=1, le=20000)
    backdropHeight: Optional[int] = Field(default=None, ge=1, le=20000)
    releaseDate: str = Field(default="", max_length=32)
    releaseYear: Optional[int] = None
    runtimeMinutes: Optional[int] = None
    overview: str = Field(default="", max_length=600)
    genres: List[str] = Field(default_factory=list, max_length=12)
    originalLanguageCode: str = Field(default="", max_length=32)
    originalLanguageName: str = Field(default="", max_length=48)
    productionCountries: List[str] = Field(default_factory=list, max_length=8)
    cinemaIndustryClusters: List[str] = Field(default_factory=list, max_length=6)
    imdbRating: Optional[float] = None
    imdbRatingCount: Optional[int] = Field(default=None, ge=0)
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    recommendationId: str = Field(default="", max_length=128)
    reason: str = Field(default="", max_length=240)
    matchedThemes: List[str] = Field(default_factory=list, max_length=8)
    matchedDimensions: List[str] = Field(default_factory=list, max_length=12)
    available: bool = True
    streamStatus: StreamStatusV3 = "UNKNOWN"
    providers: Dict[str, ProviderPresenceV3] = Field(default_factory=dict)
    seasonNumber: Optional[int] = None
    episodeNumber: Optional[int] = None
    episodeId: Optional[str] = None
    episodeTitle: Optional[str] = None
    airDate: Optional[str] = None


class HomepageRailV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=120)
    strategy: str = Field(default="personalized_discovery", max_length=64)
    priority: int = Field(default=0, ge=0, le=100)
    maxItems: int = Field(default=10, ge=1, le=50)
    recommendationId: str = Field(default="", max_length=128)
    reasoning: str = Field(default="", max_length=280)
    anchorMediaKey: Optional[str] = Field(default=None, max_length=160)
    items: List[HomepageRailItemV3] = Field(default_factory=list, max_length=50)
    reserveItems: List[HomepageRailItemV3] = Field(default_factory=list, max_length=12)


class NextBestWatchDecisionV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mediaKey: str = Field(min_length=1, max_length=160)
    canonicalId: str = Field(default="", max_length=160)
    title: str = Field(default="", max_length=240)
    posterUrl: str = Field(default="", max_length=512)
    backdropUrl: str = Field(default="", max_length=512)
    kind: str = Field(default="movie", max_length=32)
    runtimeMinutes: Optional[int] = None
    genres: List[str] = Field(default_factory=list, max_length=12)
    moodTags: List[str] = Field(default_factory=list, max_length=12)
    streamStatus: StreamStatusV3 = "UNKNOWN"
    whyThisReason: str = Field(default="", max_length=240)
    evidenceType: str = Field(default="catalogue_popular", max_length=64)
    confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    score: float = Field(default=0.0)


class TonightsPickV3(NextBestWatchDecisionV3):
    slotRole: str = Field(default="tonight_anchor", max_length=64)
    reasonTag: str = Field(default="", max_length=64)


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
    eiHeroPicks: List[HomepageRailItemV3] = Field(default_factory=list, max_length=4)
    surpriseMe: Optional[HomepageRailItemV3] = None
    nextBestWatch: Optional[NextBestWatchDecisionV3] = None
    tonightsThree: List[TonightsPickV3] = Field(default_factory=list, max_length=6)
    tonightsBackups: List[TonightsPickV3] = Field(default_factory=list, max_length=6)
    experimentId: Optional[str] = None
    experimentArm: Optional[str] = None
    policyVersion: Optional[str] = None


class ComposeRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    surfaceKey: str = Field(default="movies_home", max_length=64)
    sessionId: str = Field(default="", max_length=128)
    refresh: bool = False
    watchHistoryKeys: List[str] = Field(default_factory=list, max_length=200)
    completedKeys: Optional[List[str]] = Field(default=None, max_length=200)
    activeSeriesAnchorKeys: List[str] = Field(default_factory=list, max_length=32)
    watchlistKeys: List[str] = Field(default_factory=list, max_length=200)
    recentExposedKeys: List[str] = Field(default_factory=list, max_length=120)
    hiddenKeys: List[str] = Field(default_factory=list, max_length=200)
    mutedKeys: List[str] = Field(default_factory=list, max_length=200)
    recentSearchHints: List[str] = Field(default_factory=list, max_length=12)
    includeTonightsThree: Optional[bool] = None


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
    positionMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    durationMs: Optional[int] = Field(default=None, ge=0, le=86_400_000)
    seasonNumber: Optional[int] = Field(default=None, ge=0, le=200)
    episodeNumber: Optional[int] = Field(default=None, ge=0, le=5000)
    completed: bool = False
    genres: List[str] = Field(default_factory=list, max_length=12)
    themes: List[str] = Field(default_factory=list, max_length=12)
    createdAtMs: int = Field(ge=0)

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_legacy_action(cls, value: Any) -> Any:
        if isinstance(value, str):
            norm = value.strip().lower()
            return _LEGACY_FEEDBACK_ACTION_MAP.get(norm, norm)
        return value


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


class CatalogBatchResolveRequestV3(BaseModel):
    model_config = ConfigDict(extra="ignore")

    keys: List[str] = Field(default_factory=list, max_length=40)


class CatalogBatchResolveResponseV3(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: int = EI_V3_SCHEMA_VERSION
    items: Dict[str, HomepageRailItemV3] = Field(default_factory=dict)
    missingKeys: List[str] = Field(default_factory=list)
