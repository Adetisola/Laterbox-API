"""Strongly typed, versioned configuration models and allowlists for the Laterbox Remote Control Plane."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

_GATEWAY_MODEL_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+$")

CONFIG_SCHEMA_VERSION = 1

MaintenanceMode = Literal["none", "partial", "full"]
BannerTone = Literal["success", "info", "warning", "critical"]
VersionEnforcementMode = Literal["disabled", "monitor", "enforce"]
AnnouncementSeverity = Literal["info", "warning", "critical"]
UiComponentType = Literal[
    "announcement_banner",
    "hero_carousel",
    "content_rail",
    "featured_callout_card",
]
UiSurface = Literal[
    "home",
    "inbox",
    "movies",
    "profile",
    "collections",
    "downloads",
    "archive",
    "assistant",
]
AllowedDestination = Literal[
    "home",
    "movies",
    "downloads",
    "collections",
    "inbox",
    "profile",
    "archive",
    "assistant",
    "settings",
]
AllowedRailId = Literal[
    "continue_watching",
    "watchlist",
    "recently_viewed",
    "because_you_watched",
    "recently_added",
    "top_rated",
    "discovery_sections",
    "new_episodes",
]


class FeatureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    default_enabled: bool
    description: str
    min_supported_version_code: int = 62
    safe_to_disable: bool = True
    fallback_behaviour: str


ALLOWLISTED_FEATURE_SPECS: Dict[str, FeatureSpec] = {
    "movies_tv_enabled": FeatureSpec(
        key="movies_tv_enabled",
        default_enabled=True,
        description="Controls access to the Watch Tab discovery hub.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Hides the Watch Tab while keeping local Home, Inbox, Reader, Collections, and Downloads active.",
    ),
    "provider_moviebox_enabled": FeatureSpec(
        key="provider_moviebox_enabled",
        default_enabled=True,
        description="Enables live MovieBox streaming catalogue and playback resolution.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Falls back to Internet Archive, TV Series Guide, and already-downloaded local files.",
    ),
    "provider_internet_archive_enabled": FeatureSpec(
        key="provider_internet_archive_enabled",
        default_enabled=True,
        description="Enables Internet Archive public-domain movies provider.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Skips Internet Archive queries and retains cached/local entries.",
    ),
    "provider_tvmaze_enabled": FeatureSpec(
        key="provider_tvmaze_enabled",
        default_enabled=True,
        description="Enables TVMaze series metadata and episode guide provider.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Skips TVMaze series metadata lookups while preserving local library entries.",
    ),
    "movies_recommendations_enabled": FeatureSpec(
        key="movies_recommendations_enabled",
        default_enabled=True,
        description="Shows Picked For You, Because You Watched, and Surprise Me recommendation rails.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Omits recommendation rails without affecting Watchlist, Continue Watching, or Catalogue browsing.",
    ),
    "ai_assistant_enabled": FeatureSpec(
        key="ai_assistant_enabled",
        default_enabled=True,
        description="Enables the optional Gemini-backed Laterbox Assistant dock and chat.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Hides the Assistant action button while keeping local search, saving, and Reader intact.",
    ),
    "smart_reminders_enabled": FeatureSpec(
        key="smart_reminders_enabled",
        default_enabled=True,
        description="Enables Smart Digest and contextual reminder scheduling.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Pauses automated smart digest nudges while preserving user's manual per-link reminders.",
    ),
    "player_intro_skip_enabled": FeatureSpec(
        key="player_intro_skip_enabled",
        default_enabled=True,
        description="Shows Skip Intro and Skip Recap overlay controls when verified markers exist.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Plays episodes continuously without displaying skip overlay buttons.",
    ),
    "segments_introdb_enabled": FeatureSpec(
        key="segments_introdb_enabled",
        default_enabled=True,
        description="Enables read-only IntroDB segment timestamp lookups for intro, recap, outro, and post-credits.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Falls back to source-native markers or standard end-of-playback behavior.",
    ),
    "segments_skipdb_enabled": FeatureSpec(
        key="segments_skipdb_enabled",
        default_enabled=True,
        description="Enables read-only SkipDB duration-aware segment timestamp lookups for intro, recap, outro, and preview (ODbL 1.0 + reciprocity).",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Uses IntroDB and source-native markers without calling SkipDB.",
    ),
    "ytdlp_auto_update_enabled": FeatureSpec(
        key="ytdlp_auto_update_enabled",
        default_enabled=True,
        description="Allows background yt-dlp extractor binary update checks.",
        min_supported_version_code=62,
        safe_to_disable=True,
        fallback_behaviour="Uses bundled/installed local yt-dlp runtime without background GitHub checks.",
    ),
    "experience_intelligence_enabled": FeatureSpec(
        key="experience_intelligence_enabled",
        default_enabled=True,
        description="Enables always-on 100% on-device Experience Intelligence learning, Like/Dislike feedback, and Picked For You ranking.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Falls back immediately to non-personalized catalogue ranking and hides the Picked For You shelf.",
    ),
    "contextual_notification_governor_enabled": FeatureSpec(
        key="contextual_notification_governor_enabled",
        default_enabled=True,
        description="Enables Tier-3 proactive contextual digests, helpful tips, and Watch Tab discovery nudges under NotificationGovernor.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Halts Tier-3 proactive nudges while leaving Tier-1 user-scheduled reminders and Tier-2 alerts unaffected.",
    ),
    "next_best_watch_enabled": FeatureSpec(
        key="next_best_watch_enabled",
        default_enabled=True,
        description="Enables Next Best Watch continuation and resumption hero card on Watch Tab.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Falls back to the standard Continue Watching rail order.",
    ),
    "tonights_three_enabled": FeatureSpec(
        key="tonights_three_enabled",
        default_enabled=True,
        description="Enables the Tonight's Three curated pick module reducing watch decision paralysis.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Hides Tonight's Three while leaving standard discovery shelves intact.",
    ),
    "mood_intent_filters_enabled": FeatureSpec(
        key="mood_intent_filters_enabled",
        default_enabled=True,
        description="Enables mood and session-length intent filter chips on Watch Tab.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Shows unfiltered catalogue shelves.",
    ),
    "personalised_notification_ranking_enabled": FeatureSpec(
        key="personalised_notification_ranking_enabled",
        default_enabled=True,
        description="Enables personalised relevance and timing ranking for proactive notifications.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Uses deterministic default notification priority and spacing.",
    ),
    "series_following_enabled": FeatureSpec(
        key="series_following_enabled",
        default_enabled=True,
        description="Enables explicit and inferred series following controls for returning shows.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Hides Follow controls while keeping Watchlist intact.",
    ),
    "release_radar_enabled": FeatureSpec(
        key="release_radar_enabled",
        default_enabled=True,
        description="Enables Release Radar view for upcoming episodes and followed series drops.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Hides Release Radar entry points cleanly.",
    ),
    "watch_week_enabled": FeatureSpec(
        key="watch_week_enabled",
        default_enabled=True,
        description="Enables weekly Watch Week recap view and shareable summary card.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Hides Watch Week recap without affecting Viewing History.",
    ),
    "recommendation_feedback_v2_enabled": FeatureSpec(
        key="recommendation_feedback_v2_enabled",
        default_enabled=True,
        description="Enables structured recommendation feedback (like, dislike, not interested, already watched).",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Falls back to legacy dismiss/reaction handling.",
    ),
    "retention_analytics_enabled": FeatureSpec(
        key="retention_analytics_enabled",
        default_enabled=True,
        description="Enables privacy-safe watch, funnel, QoS, and retention cohort telemetry.",
        min_supported_version_code=84,
        safe_to_disable=True,
        fallback_behaviour="Pauses watch retention telemetry without affecting core playback or app use.",
    ),
}

ALLOWLISTED_UI_COMPONENT_TYPES = (
    "announcement_banner",
    "hero_carousel",
    "content_rail",
    "featured_callout_card",
)

ALLOWLISTED_RAIL_IDS = (
    "continue_watching",
    "watchlist",
    "recently_viewed",
    "because_you_watched",
    "recently_added",
    "top_rated",
    "discovery_sections",
    "new_episodes",
)

ALLOWLISTED_DESTINATIONS = (
    "home",
    "movies",
    "downloads",
    "collections",
    "inbox",
    "profile",
    "archive",
    "assistant",
    "settings",
)


class GeneralPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minRefreshIntervalSeconds: int = Field(default=15, ge=15, le=86400)
    staleCacheMaxAgeSeconds: int = Field(default=604800, ge=300, le=2592000)


class VersionPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    minimumSupportedVersionCode: int = Field(default=0, ge=0, le=1000000)
    recommendLatestRelease: bool = False
    recommendedVersionCode: int = Field(default=0, ge=0, le=1000000)
    enforcementEnabled: bool = False
    enforcementMode: VersionEnforcementMode = "disabled"
    minimumSupportedTag: str = Field(default="", max_length=32)
    recommendedTag: str = Field(default="", max_length=32)
    updateMessage: str = Field(default="", max_length=500)


class AnalyticsControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collectionEnabled: bool = True
    pausedReason: str = Field(default="", max_length=240)


class MaintenanceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    mode: MaintenanceMode = "none"
    title: str = Field(default="", max_length=120)
    message: str = Field(default="", max_length=600)
    allowLocalOfflineAccess: bool = True
    showBannerInNormalMode: bool = False
    bannerTone: BannerTone = "success"
    duration_hours: float = Field(default=0.0, ge=0.0, le=8760.0)
    starts_at: Optional[str] = Field(default=None, max_length=64)
    ends_at: Optional[str] = Field(default=None, max_length=64)
    expires_at: Optional[str] = Field(default=None, max_length=64)


class AnnouncementItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    title: str = Field(default="", max_length=120)
    message: str = Field(min_length=1, max_length=500)
    severity: AnnouncementSeverity = "info"
    surface: UiSurface = "inbox"
    surfaces: List[UiSurface] = Field(default_factory=list, max_length=8)
    dismissible: bool = True
    actionLabel: str = Field(default="", max_length=40)
    actionDestination: str = Field(default="", max_length=256)
    minVersionCode: int = Field(default=0, ge=0, le=1000000)
    maxVersionCode: int = Field(default=0, ge=0, le=1000000)
    enabled: bool = True
    duration_hours: float = Field(default=0.0, ge=0.0, le=8760.0)
    starts_at: Optional[str] = Field(default=None, max_length=64)
    ends_at: Optional[str] = Field(default=None, max_length=64)
    expires_at: Optional[str] = Field(default=None, max_length=64)


class HeroSlideItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    imageUrl: str = Field(default="", max_length=512)
    heading: str = Field(default="", max_length=120)
    subtitle: str = Field(default="", max_length=240)
    actionLabel: str = Field(default="", max_length=40)
    actionDestination: str = Field(default="", max_length=256)
    enabled: bool = True
    order: int = Field(default=0, ge=0, le=500)


class HeroAssetMetadata(BaseModel):
    assetId: str
    url: str
    contentType: str
    width: int
    height: int
    sizeBytes: int
    sha256: str
    filename: str
    uploadedAt: str
    uploadedByEmail: str = ""


class UiComponentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    type: UiComponentType
    surface: UiSurface = "movies"
    visible: bool = True
    order: int = Field(default=0, ge=0, le=500)
    minVersionCode: int = Field(default=0, ge=0, le=1000000)
    maxVersionCode: int = Field(default=0, ge=0, le=1000000)
    # Typed component-specific configuration fields
    railId: Optional[AllowedRailId] = None
    title: str = Field(default="", max_length=120)
    subtitle: str = Field(default="", max_length=300)
    severity: AnnouncementSeverity = "info"
    dismissible: bool = True
    maxItems: int = Field(default=12, ge=1, le=50)
    autoAdvanceMs: int = Field(default=6000, ge=2000, le=30000)
    actionLabel: str = Field(default="", max_length=40)
    actionDestination: str = Field(default="", max_length=256)
    slides: List[HeroSlideItem] = Field(default_factory=list, max_length=12)


class UiConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    components: List[UiComponentConfig] = Field(default_factory=list, max_length=20)


class TaskRouteSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primaryModel: str = Field(min_length=1, max_length=96, pattern=r"^[a-zA-Z0-9._-]+$")
    fallbackModels: List[str] = Field(default_factory=list, max_length=6)
    timeoutSec: float = Field(default=25.0, ge=2.0, le=55.0)
    maxConcurrency: int = Field(default=6, ge=1, le=64)
    thinkingLevel: Optional[str] = Field(default=None, max_length=16)

    @field_validator("fallbackModels")
    @classmethod
    def _validate_fallback_models(cls, value: List[str]) -> List[str]:
        out: List[str] = []
        for item in value:
            clean = item.strip()
            if not clean or len(clean) > 96 or not _GATEWAY_MODEL_ID_RE.match(clean):
                raise ValueError(f"Invalid fallback model identifier: {item!r}")
            out.append(clean)
        return out


class IntelligenceGatewayControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    globalPaused: bool = False
    pausedReason: str = Field(default="", max_length=240)
    disabledModels: List[str] = Field(default_factory=list, max_length=32)

    @field_validator("disabledModels")
    @classmethod
    def _validate_disabled_models(cls, value: List[str]) -> List[str]:
        out: List[str] = []
        for item in value:
            clean = item.strip()
            if not clean or len(clean) > 96 or not _GATEWAY_MODEL_ID_RE.match(clean):
                raise ValueError(f"Invalid disabled model identifier: {item!r}")
            out.append(clean)
        return out
    dailyTokenBudget: int = Field(default=2_000_000, ge=0, le=500_000_000)
    monthlyCostBudgetUsd: float = Field(default=50.0, ge=0.0, le=50_000.0)
    maxRetriesPerModel: int = Field(default=1, ge=0, le=4)
    circuitFailureThreshold: int = Field(default=4, ge=2, le=20)
    circuitCooldownSec: float = Field(default=45.0, ge=5.0, le=600.0)
    projectQuotaCooldownSec: float = Field(default=20.0, ge=5.0, le=300.0)
    taskRoutes: Dict[str, TaskRouteSpec] = Field(default_factory=dict)
    decision1FitConfidenceMin: float = Field(default=0.55, ge=0.0, le=0.99)
    decision1ClassificationConfidenceMin: float = Field(default=0.60, ge=0.0, le=0.99)

    # EI 3.0 Cloud Intelligence & Refresh Policies (managed via Control Centre, kept internal to backend)
    eiV3Enabled: bool = True
    includeTonightsThreeInCompose: bool = False
    userUnderstandingRefreshIntervalSec: int = Field(default=1800, ge=60, le=604800)
    userUnderstandingMinSignalsForRefresh: int = Field(default=3, ge=1, le=100)
    homepageCompositionTtlSec: int = Field(default=1800, ge=60, le=604800)
    homepageCompositionStaleMaxSec: int = Field(default=86400, ge=300, le=2592000)
    catalogIndexingEnabled: bool = True
    semanticRetrievalEnabled: bool = True
    embeddingDimensionality: int = Field(default=256, ge=64, le=1536)
    maxComposeRefreshesPerUserPerHour: int = Field(default=12, ge=1, le=240)
    refreshLeaseTtlSec: int = Field(default=45, ge=5, le=300)
    refreshMaxConcurrency: int = Field(default=4, ge=1, le=32)

    # EI 3.0 Unified Catalog Understanding, Ingestion & Availability Controls
    catalogSweepPagesPerInvocation: int = Field(default=15, ge=1, le=60)
    catalogRefreshIntervalSec: int = Field(default=3600, ge=300, le=604800)
    metadataFreshnessTtlSec: int = Field(default=86400, ge=600, le=2592000)
    hydrationMaxItemsPerInvocation: int = Field(default=15, ge=0, le=60)
    hydrationCooldownSec: int = Field(default=900, ge=60, le=86400)
    geminiCatalogEnrichmentEnabled: bool = True
    catalogEnrichmentMaxPerInvocation: int = Field(default=3, ge=0, le=20)
    catalogEnrichmentMinPopularity: float = Field(default=5.5, ge=0.0, le=10.0)
    catalogEnrichmentRefreshSec: int = Field(default=604800, ge=3600, le=5184000)
    catalogWebSearchGroundingEnabled: bool = False
    embeddingMaxPerInvocation: int = Field(default=30, ge=0, le=100)
    streamVerificationEnabled: bool = True
    streamVerificationTtlSec: int = Field(default=21600, ge=300, le=604800)
    streamVerificationMaxChecksPerCompose: int = Field(default=2, ge=0, le=8)
    streamVerificationCronBudget: int = Field(default=8, ge=0, le=30)
    allowUnknownStreamStatusInRecommendations: bool = True
    catalogProviders: Dict[str, Dict[str, Any]] = Field(
        default_factory=lambda: {
            "moviebox": {
                "providerId": "moviebox",
                "enabled": True,
                "priority": 100,
                "requestsPerMinute": 45,
                "maxConcurrency": 3,
            }
        }
    )


class NotificationCategoryWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")

    movies_tv: float = Field(default=1.0, ge=0.0, le=2.0)
    inbox_digest: float = Field(default=1.0, ge=0.0, le=2.0)
    collections: float = Field(default=1.0, ge=0.0, le=2.0)
    downloads: float = Field(default=1.0, ge=0.0, le=2.0)
    reminders: float = Field(default=1.0, ge=0.0, le=2.0)
    system: float = Field(default=1.0, ge=0.0, le=2.0)


class NotificationIntelligenceControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    globalPaused: bool = False
    pausedReason: str = Field(default="", max_length=240)
    timingPersonalizationEnabled: bool = True
    moviesTvNotificationsEnabled: bool = True
    defaultDailyTier3Cap: int = Field(default=2, ge=0, le=10)
    dailyTier3Cap: int = Field(default=4, ge=0, le=20)
    dailyMoviesTvCap: int = Field(default=3, ge=0, le=10)
    dailyInboxCap: int = Field(default=2, ge=0, le=10)
    minTier3SpacingSeconds: int = Field(default=21600, ge=300, le=604800)
    minMoviesTvSpacingSeconds: int = Field(default=14400, ge=300, le=604800)
    minInboxSpacingSeconds: int = Field(default=21600, ge=300, le=604800)
    globalAntiBurstSpacingSeconds: int = Field(default=7200, ge=0, le=86400)
    moviesNudgeCooldownSeconds: int = Field(default=64800, ge=3600, le=2592000)
    fatigueCooldownMultiplier: float = Field(default=1.5, ge=1.0, le=5.0)
    minRelevanceThreshold: float = Field(default=0.45, ge=0.0, le=1.0)
    maxPendingDeferredPerCategory: int = Field(default=2, ge=1, le=10)
    categoryWeights: NotificationCategoryWeights = Field(default_factory=NotificationCategoryWeights)


class RetentionPolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    qualifiedWatchMinMs: int = Field(default=120000, ge=10000, le=3600000)
    qualifiedWatchMaxMs: int = Field(default=600000, ge=30000, le=7200000)
    qualifiedWatchRatio: float = Field(default=0.25, ge=0.05, le=1.0)
    minCohortSize: int = Field(default=10, ge=10, le=1000)


class ExperimentPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=2, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    name: str = Field(min_length=1, max_length=120)
    enabled: bool = False
    rolloutPercent: int = Field(default=0, ge=0, le=100)
    variants: List[str] = Field(default_factory=lambda: ["control", "treatment"], min_length=1, max_length=8)
    primaryMetric: str = Field(default="weekly_qualified_return_watchers", max_length=80)
    guardrails: List[str] = Field(default_factory=list, max_length=12)
    minSampleSize: int = Field(default=100, ge=10, le=1_000_000)
    policyVersion: str = Field(default="v1", max_length=32)


class ExperimentControlConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiments: List[ExperimentPolicy] = Field(default_factory=list, max_length=32)


class SeasonalCategoryRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=64)
    label: str = Field(default="", max_length=80)
    months: List[int] = Field(default_factory=list, max_length=12)
    startMonth: Optional[int] = Field(default=None, ge=1, le=12)
    startDay: int = Field(default=1, ge=1, le=31)
    endMonth: Optional[int] = Field(default=None, ge=1, le=12)
    endDay: int = Field(default=31, ge=1, le=31)
    keywords: List[str] = Field(default_factory=list, max_length=20)
    boost: float = Field(default=1.5, ge=0.0, le=100.0)
    enabled: bool = True


class WinterAtmosphereConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    snowEnabled: bool = True
    snowIntensity: int = Field(default=35, ge=0, le=100)
    frostedHeaderEnabled: bool = True
    frostedDockEnabled: bool = True
    startMonthDay: str = Field(default="12-18", max_length=5)
    endMonthDay: str = Field(default="01-01", max_length=5)


class ChristmasModalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    headline: str = Field(default="Merry Christmas", max_length=80)
    message: str = Field(
        default="Wishing you warmth, joy and unforgettable moments this Christmas. Thank you for being part of Laterbox.",
        max_length=400,
    )
    oncePerEventYear: bool = True


class ChristmasCampaignConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    startMonthDay: str = Field(default="12-18", max_length=5)
    endMonthDay: str = Field(default="12-26", max_length=5)
    visualEffectsEnabled: bool = True
    santaHatEnabled: bool = True
    greetingEnabled: bool = True
    greetingText: str = Field(default="Merry Christmas", max_length=48)
    greetingStartMonthDay: str = Field(default="12-25", max_length=5)
    greetingEndMonthDay: str = Field(default="12-26", max_length=5)
    modal: ChristmasModalConfig = Field(default_factory=ChristmasModalConfig)


class NewYearCountdownConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    leadDays: int = Field(default=7, ge=1, le=30)
    headerPresentationEnabled: bool = True
    headerRotationIntervalSeconds: int = Field(default=8, ge=4, le=30)


class NewYearCelebrationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    headlineLine1: str = Field(default="HAPPY", max_length=24)
    headlineLine2: str = Field(default="NEW YEAR", max_length=24)
    message: str = Field(
        default="A new year, new memories and more moments worth keeping.",
        max_length=400,
    )
    fireworksEnabled: bool = True
    fireworksIntensity: int = Field(default=50, ge=0, le=100)
    oncePerEventYear: bool = True


class NewYearCampaignConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    countdown: NewYearCountdownConfig = Field(default_factory=NewYearCountdownConfig)
    celebration: NewYearCelebrationConfig = Field(default_factory=NewYearCelebrationConfig)


class FestiveExperienceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    winterAtmosphere: WinterAtmosphereConfig = Field(default_factory=WinterAtmosphereConfig)
    christmas: ChristmasCampaignConfig = Field(default_factory=ChristmasCampaignConfig)
    newYear: NewYearCampaignConfig = Field(default_factory=NewYearCampaignConfig)


class ConfigPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schemaVersion: int = Field(default=CONFIG_SCHEMA_VERSION, ge=1, le=CONFIG_SCHEMA_VERSION)
    expiresAt: Optional[str] = Field(default=None, max_length=64)
    general: GeneralPolicy = Field(default_factory=GeneralPolicy)
    versionPolicy: VersionPolicy = Field(default_factory=VersionPolicy)
    maintenance: MaintenanceConfig = Field(default_factory=MaintenanceConfig)
    analytics: AnalyticsControlConfig = Field(default_factory=AnalyticsControlConfig)
    intelligence: IntelligenceGatewayControlConfig = Field(default_factory=IntelligenceGatewayControlConfig)
    notifications: NotificationIntelligenceControlConfig = Field(
        default_factory=NotificationIntelligenceControlConfig
    )
    retention: RetentionPolicyConfig = Field(default_factory=RetentionPolicyConfig)
    experiments: ExperimentControlConfig = Field(default_factory=ExperimentControlConfig)
    announcements: List[AnnouncementItem] = Field(default_factory=list, max_length=5)
    seasonalCategoryRules: List[SeasonalCategoryRule] = Field(default_factory=list, max_length=24)
    festiveExperience: FestiveExperienceConfig = Field(default_factory=FestiveExperienceConfig)
    features: Dict[str, bool] = Field(default_factory=dict)
    ui: UiConfiguration = Field(default_factory=UiConfiguration)


class AdminPrincipal(BaseModel):
    uid: str
    email: str = ""
    auth_time: Optional[int] = None
    claims: Dict[str, Any] = Field(default_factory=dict)


class PublishedConfigRecord(BaseModel):
    schemaVersion: int = CONFIG_SCHEMA_VERSION
    revision: int = 0
    etag: str
    publishedAt: str
    publishedByUid: str = "system"
    publishedByEmail: str = "system"
    summary: str = "Initial default configuration"
    rollbackFromRevision: Optional[int] = None
    config: ConfigPayload


class DraftConfigRecord(BaseModel):
    schemaVersion: int = CONFIG_SCHEMA_VERSION
    baseRevision: int = 0
    updatedAt: str
    updatedByUid: str = "system"
    updatedByEmail: str = "system"
    validationStatus: str = "valid"
    config: ConfigPayload


class RevisionRecord(BaseModel):
    schemaVersion: int = CONFIG_SCHEMA_VERSION
    revision: int
    publishedAt: str
    publishedByUid: str
    publishedByEmail: str
    summary: str
    rollbackFromRevision: Optional[int] = None
    config: ConfigPayload


class AuditEventRecord(BaseModel):
    id: str
    timestamp: str
    actorUid: str
    actorEmail: str
    action: str
    revision: Optional[int] = None
    summary: str
    diffSummary: List[str] = Field(default_factory=list)


def default_features_map() -> Dict[str, bool]:
    return {k: spec.default_enabled for k, spec in ALLOWLISTED_FEATURE_SPECS.items()}


def default_ui_configuration() -> UiConfiguration:
    return UiConfiguration(
        components=[
            UiComponentConfig(
                id="movies_hero_default",
                type="hero_carousel",
                surface="movies",
                visible=True,
                order=10,
                maxItems=8,
                autoAdvanceMs=6000,
                slides=[],
            ),
        ]
    )


def default_config_payload() -> ConfigPayload:
    return ConfigPayload(
        schemaVersion=CONFIG_SCHEMA_VERSION,
        expiresAt=None,
        general=GeneralPolicy(),
        versionPolicy=VersionPolicy(),
        maintenance=MaintenanceConfig(),
        analytics=AnalyticsControlConfig(),
        notifications=NotificationIntelligenceControlConfig(),
        retention=RetentionPolicyConfig(),
        experiments=ExperimentControlConfig(),
        announcements=[],
        festiveExperience=FestiveExperienceConfig(),
        features=default_features_map(),
        ui=default_ui_configuration(),
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
