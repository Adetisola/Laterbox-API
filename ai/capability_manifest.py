"""Versioned & hashed Laterbox Product Capability Manifest + runtime capability evaluation."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

from config.models import ConfigPayload


class CapabilityAvailability(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONDITIONALLY_AVAILABLE = "CONDITIONALLY_AVAILABLE"
    DISABLED = "DISABLED"
    UNAVAILABLE = "UNAVAILABLE"
    UNKNOWN = "UNKNOWN"


class FailureRecoveryPath(BaseModel):
    model_config = ConfigDict(extra="ignore")

    condition: str
    explanation: str
    recoveryDestination: str


class ProductCapabilityItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    section: str
    title: str
    description: str
    defaultStatus: CapabilityAvailability = CapabilityAvailability.SUPPORTED
    minVersionCode: int = 1
    remoteFeatureKey: Optional[str] = None
    conditionNote: Optional[str] = None
    availableActions: List[str] = Field(default_factory=list)
    preconditions: List[str] = Field(default_factory=list)
    requiresBackend: bool = False
    aiCopyRequiresBackend: bool = False
    reversible: bool = True
    requiresConfirmation: bool = False
    sideEffects: List[str] = Field(default_factory=list)
    failureRecoveryPaths: List[FailureRecoveryPath] = Field(default_factory=list)


class ResolvedCapabilityItem(BaseModel):
    id: str
    section: str
    title: str
    description: str
    status: CapabilityAvailability
    reason: Optional[str] = None


class ProductCapabilityManifest(BaseModel):
    manifestVersion: int = 3
    manifestRevision: str
    manifestHash: str
    items: List[ProductCapabilityItem]


class RuntimeCapabilitySnapshot(BaseModel):
    model_config = ConfigDict(extra="allow")

    clientVersionCode: Optional[int] = Field(default=None, ge=1)
    clientVersionName: Optional[str] = None
    manifestVersion: Optional[int] = None
    manifestRevision: Optional[str] = None
    manifestHash: Optional[str] = None
    ytDlpState: str = "NOT_INITIALIZED"
    ytDlpVersion: Optional[str] = None
    quickJsReady: bool = False
    quickJsVersion: Optional[str] = None
    ffmpegState: str = "NOT_INITIALIZED"
    youtubeTranscriptsReady: bool = True
    transcriptClipboardCopySupported: bool = True
    downloadsLibraryDocumentsSupported: bool = True
    storedDocumentCount: int = 0
    configuredExportFolderName: Optional[str] = None
    configuredExportFolderWritable: bool = False
    assistantEnabled: bool = True
    smartRemindersEnabled: bool = True
    quietHoursSummary: str = "Enabled (22:00–08:00)"
    onlineServicesPaused: Optional[bool] = None
    moviesTvEnabled: Optional[bool] = None
    providerMovieboxEnabled: Optional[bool] = None
    providerInternetArchiveEnabled: Optional[bool] = None
    providerTvmazeEnabled: Optional[bool] = None
    moviesRecommendationsEnabled: Optional[bool] = None
    playerIntroSkipEnabled: Optional[bool] = None
    moviesProvidersSummary: str = "Live Streaming Catalogue, Internet Archive, TV Series Guide"
    moviesWatchlistCount: int = 0
    moviesInProgressCount: int = 0
    moviesCompletedCount: int = 0
    moviesOfflineCount: int = 0
    collectionsCount: int = 0
    moviesActiveRemindersCount: int = 0


MANIFEST_VERSION = 3
MANIFEST_REVISION = "2026.11.27-v3"
MANIFEST_V2_HASH = "6ed39aead335cfd17c4e8525a4d7bcb16fc00fd6750ffbca1b51ca4d04ff9edc"

ONLINE_BLOCKED_CAPABILITY_IDS = frozenset(
    {
        "movies.discovery_and_library",
        "movies.recommendations",
        "movies.pip_and_mini_player",
        "assistant.chat_and_actions",
        "downloads.youtube_transcripts",
    }
)

_DEFAULT_CAPABILITY_ITEMS: List[ProductCapabilityItem] = [
    ProductCapabilityItem(
        id="inbox.save_organize",
        section="Inbox",
        title="Save, Search & Organize Links",
        description="Save links via Share sheet, text-selection pill, Clipboard detection, or in-app sheet with offline Room search, filters, and layouts.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        availableActions=["SEARCH_LINKS", "OPEN_LINK_DETAIL", "REFRESH_METADATA", "RETRY_INSPECTION"],
        preconditions=["Non-empty URL or link query", "Network access only when refreshing remote link metadata"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Writes saved link records and enriched metadata into local Room storage"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="metadata_fetch_failed",
                explanation="Link is saved locally offline, but remote preview metadata could not be fetched.",
                recoveryDestination="inbox",
            ),
            FailureRecoveryPath(
                condition="social_resolver_unavailable",
                explanation="Social media link resolution is offline or rate-limited; basic URL saving still succeeds.",
                recoveryDestination="settings/capture_shortcuts",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="collections.unified",
        section="Collections",
        title="Unified Collections",
        description="Create, rename, and delete custom collections holding both saved links and Movies & TV titles.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        availableActions=["OPEN_COLLECTIONS", "ADD_MOVIE_TO_COLLECTION"],
        preconditions=["Target collection name or existing collection ID"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Updates local Room collection memberships for saved links or Movies & TV titles"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="collection_not_found",
                explanation="The requested collection does not exist yet; open Collections to create or select one.",
                recoveryDestination="collections",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="downloads.media_extraction",
        section="Downloads",
        title="Media Downloader & Offline Library",
        description="Inspect and download video/audio formats on-device with Queue and Library tabs plus optional folder export.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        availableActions=["OPEN_DOWNLOADS", "RETRY_DOWNLOAD", "DELETE_DOWNLOAD"],
        preconditions=["Initialized yt-dlp runtime for extraction", "Network connectivity for remote media inspection or download"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=False,
        requiresConfirmation=True,
        sideEffects=[
            "Downloads media files to device storage",
            "Deleting a download permanently removes the local file",
        ],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="ytdlp_not_initialized",
                explanation="On-device media extractor failed to initialize; retry extraction or check Media & Downloads settings.",
                recoveryDestination="settings/media_downloads",
            ),
            FailureRecoveryPath(
                condition="online_services_paused",
                explanation="On-device extraction still runs for supported URLs, while backend social link resolvers are paused.",
                recoveryDestination="downloads",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="downloads.youtube_transcripts",
        section="Downloads",
        title="YouTube Captions & Transcript Export",
        description="Extract available YouTube captions for videos or playlists without downloading video/audio, copy to clipboard, and export Markdown (.md), Plain Text (.txt), or PDF (.pdf).",
        defaultStatus=CapabilityAvailability.CONDITIONALLY_AVAILABLE,
        conditionNote="Requires accessible caption tracks on the YouTube video or playlist; local Whisper speech transcription is not built in.",
        availableActions=["OPEN_YOUTUBE_TRANSCRIPTS", "OPEN_DOWNLOADS"],
        preconditions=["Valid YouTube video or playlist URL", "Accessible YouTube caption tracks on the target video"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Saves extracted Markdown, Plain Text, or PDF transcript documents to Downloads Library"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="no_captions_available",
                explanation="This video has no accessible YouTube captions; Laterbox does not perform local Whisper speech transcription.",
                recoveryDestination="downloads",
            ),
            FailureRecoveryPath(
                condition="extractor_degraded",
                explanation="On-device extractor hit an error; watch-page caption fallback is attempted when available.",
                recoveryDestination="settings/media_downloads",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="downloads.saf_export",
        section="Downloads",
        title="Automatic Folder Export",
        description="Export downloaded media or transcript documents to a user-selected Android folder.",
        defaultStatus=CapabilityAvailability.CONDITIONALLY_AVAILABLE,
        conditionNote="Requires granting access to an export folder in Settings.",
        availableActions=["OPEN_DOWNLOADS", "OPEN_SETTINGS"],
        preconditions=["User-granted Storage Access Framework (SAF) directory URI", "Target folder remains writable"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Copies exported media or transcript documents into the user-selected Android folder"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="export_folder_not_configured",
                explanation="No SAF export folder is selected; choose one in Media & Downloads settings.",
                recoveryDestination="settings/media_downloads",
            ),
            FailureRecoveryPath(
                condition="export_folder_permission_lost",
                explanation="Android folder permission expired or the folder moved; re-select the export folder.",
                recoveryDestination="settings/media_downloads",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="movies.discovery_and_library",
        section="Movies & TV",
        title="Movies & TV Discovery and Library",
        description="Browse curated rails, search catalogue providers, manage Watchlist, Continue Watching, Collections, and watch history.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="movies_tv_enabled",
        availableActions=[
            "OPEN_MOVIES_HOME",
            "SEARCH_MOVIES",
            "OPEN_MOVIE_DETAIL",
            "OPEN_MOVIE_PLAYER",
            "TOGGLE_MOVIE_WATCHLIST",
            "MARK_MOVIE_WATCHED",
        ],
        preconditions=[
            "Remote feature movies_tv_enabled is active",
            "At least one online catalogue provider enabled for remote search",
        ],
        requiresBackend=True,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Updates local watchlist, watch history, and episode progress in Room"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="movies_tv_disabled",
                explanation="Movies & TV is turned off in Remote Configuration or app settings.",
                recoveryDestination="settings/movies_tv",
            ),
            FailureRecoveryPath(
                condition="online_maintenance",
                explanation="Online catalogue search and streaming are paused during maintenance; local watchlist, history, and offline downloads remain usable.",
                recoveryDestination="downloads",
            ),
            FailureRecoveryPath(
                condition="provider_disabled",
                explanation="One or more online catalogue providers are disabled; remaining active providers and local library still work.",
                recoveryDestination="movies",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="movies.recommendations",
        section="Movies & TV",
        title="Personalized Recommendations & Surprise Me",
        description="Shows Picked For You, content-aware Because You Watched & More Like This, Surprise Me, and Like/Dislike feedback powered by always-on local Experience Intelligence.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="movies_recommendations_enabled",
        availableActions=["OPEN_MOVIES_HOME", "SEARCH_MOVIES", "OPEN_MOVIE_DETAIL"],
        preconditions=[
            "Remote feature movies_recommendations_enabled is active",
            "On-device Experience Intelligence learns continuously from likes, dislikes, watch completions, collections, reminders, and searches",
        ],
        requiresBackend=True,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Computes discovery rails locally in Room from behavioral signals, feedback, and content understanding"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="recommendations_disabled",
                explanation="Personalized recommendations are currently disabled in Remote Configuration.",
                recoveryDestination="movies",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="movies.pip_and_mini_player",
        section="Movies & TV",
        title="Picture-in-Picture & Mini-Player",
        description="Pressing Home or Back during active playback enters system Picture-in-Picture; pressing Back after pausing playback returns to Laterbox with its in-app mini-player.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        minVersionCode=62,
        remoteFeatureKey="movies_tv_enabled",
        availableActions=["OPEN_MOVIE_PLAYER"],
        preconditions=["App version build 62+", "Movies & TV enabled", "Active or paused video playback session"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Transitions player into system Picture-in-Picture or in-app mini-player overlay"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="pip_permission_denied",
                explanation="Picture-in-Picture is disabled in Android system app settings; paused playback still falls back to the in-app mini-player.",
                recoveryDestination="settings/movies_tv",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="movies.intro_skip",
        section="Movies & TV",
        title="Skip Intro & Skip Recap",
        description="Shows skip buttons in the player when verified timestamps exist in source metadata.",
        defaultStatus=CapabilityAvailability.CONDITIONALLY_AVAILABLE,
        remoteFeatureKey="player_intro_skip_enabled",
        conditionNote="Appears only when verified intro or recap timestamps are provided by the stream source.",
        availableActions=["OPEN_MOVIE_PLAYER"],
        preconditions=[
            "Remote feature player_intro_skip_enabled is active",
            "Verified intro or recap timestamps provided in episode metadata",
        ],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Seeks active playback to the verified end timestamp when tapped"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="timestamps_unavailable",
                explanation="Skip Intro and Skip Recap only appear when verified timestamps exist in source metadata.",
                recoveryDestination="settings/movies_tv",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="sharing.deep_links_and_files",
        section="Sharing",
        title="Share Titles & Downloaded Files",
        description="Share Movie or TV Series links directly to Laterbox web/app links, and share generic downloaded files safely via Android FileProvider (individual downloaded episodes share the series link instead).",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        minVersionCode=62,
        availableActions=["OPEN_MOVIE_DETAIL", "OPEN_DOWNLOADS"],
        preconditions=["App version build 62+", "Target title ID or local downloaded file"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Invokes Android share sheet with a Laterbox deep link or FileProvider URI"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="file_missing",
                explanation="Downloaded file could not be found on disk; share the title link or re-download instead.",
                recoveryDestination="downloads",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="reminders.smart_and_scheduled",
        section="Reminders",
        title="Scheduled & Smart Reminders",
        description="Per-link reminders, Movies & TV viewing alerts, Quiet Hours, and notification history.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="smart_reminders_enabled",
        availableActions=["SCHEDULE_MOVIE_REMINDER", "MUTE_SERIES_REMINDERS", "OPEN_SETTINGS"],
        preconditions=[
            "android.permission.POST_NOTIFICATIONS on Android 13+",
            "Smart Reminders enabled for proactive nudges",
        ],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=True,
        sideEffects=["Schedules local AlarmManager reminder broadcasts and posts local notifications"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="notification_permission_denied",
                explanation="Notifications are disabled in Android system settings.",
                recoveryDestination="settings/reminders_ai",
            ),
            FailureRecoveryPath(
                condition="exact_alarm_denied",
                explanation="Exact alarms are restricted; Laterbox falls back to a flexible reminder window.",
                recoveryDestination="settings/reminders_ai",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="assistant.chat_and_actions",
        section="Assistant",
        title="Laterbox Assistant & Actions",
        description="Streaming Q&A, live web search grounding for outside facts, and permission-aware in-app actions.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="ai_assistant_enabled",
        availableActions=["OPEN_SETTINGS", "RENAME_CONVERSATION", "DELETE_CONVERSATION"],
        preconditions=[
            "Remote feature ai_assistant_enabled is active",
            "Assistant enabled in Reminders & AI settings",
            "Authenticated backend session or user Gemini key",
        ],
        requiresBackend=True,
        aiCopyRequiresBackend=True,
        reversible=False,
        requiresConfirmation=True,
        sideEffects=[
            "Sends bounded prompt context to backend AI",
            "Mutating actions update local state or delete conversation history when confirmed",
        ],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="assistant_disabled",
                explanation="Laterbox Assistant is disabled in settings or Remote Configuration.",
                recoveryDestination="settings/reminders_ai",
            ),
            FailureRecoveryPath(
                condition="online_maintenance",
                explanation="Assistant AI streaming is temporarily paused during online maintenance.",
                recoveryDestination="settings/reminders_ai",
            ),
        ],
    ),
    ProductCapabilityItem(
        id="archive.saved_links",
        section="Archive",
        title="Archived Links",
        description="Store finished links out of the active Inbox with search and one-tap restore.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        availableActions=["SEARCH_LINKS", "OPEN_LINK_DETAIL"],
        preconditions=["At least one archived link in local Room storage"],
        requiresBackend=False,
        aiCopyRequiresBackend=False,
        reversible=True,
        requiresConfirmation=False,
        sideEffects=["Moves links between Inbox and Archive in local Room storage"],
        failureRecoveryPaths=[
            FailureRecoveryPath(
                condition="archive_empty",
                explanation="No archived links exist yet; archive read items from Inbox to store them here.",
                recoveryDestination="inbox",
            ),
        ],
    ),
]


def compute_manifest_hash(items: List[ProductCapabilityItem], manifest_version: int = MANIFEST_VERSION) -> str:
    canonical = {
        "manifestVersion": manifest_version,
        "items": [item.model_dump(mode="json") for item in sorted(items, key=lambda i: i.id)],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_DEFAULT_MANIFEST = ProductCapabilityManifest(
    manifestVersion=MANIFEST_VERSION,
    manifestRevision=MANIFEST_REVISION,
    manifestHash=compute_manifest_hash(_DEFAULT_CAPABILITY_ITEMS, MANIFEST_VERSION),
    items=_DEFAULT_CAPABILITY_ITEMS,
)
_DEFAULT_MANIFEST_ITEMS_JSON: Tuple[Dict[str, Any], ...] = tuple(
    item.model_dump(mode="json") for item in _DEFAULT_MANIFEST.items
)


def get_default_manifest() -> ProductCapabilityManifest:
    return _DEFAULT_MANIFEST.model_copy(deep=True)


def get_default_manifest_readonly() -> ProductCapabilityManifest:
    return _DEFAULT_MANIFEST


def get_default_manifest_items_json() -> List[Dict[str, Any]]:
    return list(_DEFAULT_MANIFEST_ITEMS_JSON)


def is_manifest_hash_synced(
    client_hash: Optional[str],
    client_manifest_version: Optional[int] = None,
    allow_v2_without_version: bool = False,
) -> bool:
    clean_hash = (client_hash or "").strip()
    if not clean_hash:
        return True
    if clean_hash == _DEFAULT_MANIFEST.manifestHash:
        return client_manifest_version in (None, MANIFEST_VERSION)
    if clean_hash == MANIFEST_V2_HASH:
        if client_manifest_version == 2:
            return True
        if client_manifest_version is None and allow_v2_without_version:
            return True
    return False


def evaluate_capabilities(
    *,
    runtime: Optional[RuntimeCapabilitySnapshot] = None,
    remote_config: Optional[ConfigPayload] = None,
) -> Dict[str, Any]:
    """Resolve effective live capability states from static manifest + remote config + Android runtime snapshot."""
    from config.validation import is_notice_active_at

    manifest = _DEFAULT_MANIFEST
    features = remote_config.features if (remote_config and remote_config.features) else {}
    maint = remote_config.maintenance if remote_config else None
    online_maintenance = bool(
        maint
        and maint.enabled
        and maint.mode in ("partial", "full")
        and is_notice_active_at(maint.starts_at, maint.ends_at, maint.expires_at)
    )
    services_paused = online_maintenance or (
        runtime is not None and runtime.onlineServicesPaused is True
    )
    if online_maintenance and maint:
        maint_reason = (
            (maint.message or "").strip()
            or "Temporarily unavailable while Laterbox online services are in maintenance."
        )
    elif services_paused:
        maint_reason = "Temporarily unavailable while Laterbox online services are paused."
    else:
        maint_reason = ""

    online_blocked_ids = ONLINE_BLOCKED_CAPABILITY_IDS

    moviebox_on = (features.get("provider_moviebox_enabled") is not False) and (
        runtime.providerMovieboxEnabled is not False if runtime is not None else True
    )
    ia_on = (features.get("provider_internet_archive_enabled") is not False) and (
        runtime.providerInternetArchiveEnabled is not False if runtime is not None else True
    )
    tvmaze_on = (features.get("provider_tvmaze_enabled") is not False) and (
        runtime.providerTvmazeEnabled is not False if runtime is not None else True
    )

    manifest_synced = True
    if runtime and runtime.manifestHash:
        manifest_synced = is_manifest_hash_synced(
            runtime.manifestHash,
            client_manifest_version=runtime.manifestVersion,
            allow_v2_without_version=False,
        )

    resolved: List[ResolvedCapabilityItem] = []
    client_ver = runtime.clientVersionCode if runtime else None

    for item in manifest.items:
        status = item.defaultStatus
        reason: Optional[str] = item.conditionNote

        if client_ver is not None and client_ver < item.minVersionCode:
            status = CapabilityAvailability.UNAVAILABLE
            reason = f"Requires a newer app version (build {item.minVersionCode}+)."
        elif services_paused and item.id in online_blocked_ids:
            status = CapabilityAvailability.DISABLED
            reason = maint_reason
        elif services_paused and item.id == "downloads.media_extraction":
            status = CapabilityAvailability.CONDITIONALLY_AVAILABLE
            reason = (
                "On-device extraction works, while online metadata/social link services are in maintenance."
                if online_maintenance
                else "On-device extraction works, while online metadata and social link services are paused."
            )
        elif item.remoteFeatureKey and features.get(item.remoteFeatureKey) is False:
            status = CapabilityAvailability.DISABLED
            reason = "Currently turned off in Remote Configuration."
        elif runtime is not None and item.id == "assistant.chat_and_actions" and not runtime.assistantEnabled:
            status = CapabilityAvailability.DISABLED
            reason = "Disabled in your Laterbox Assistant settings."
        elif runtime is not None and item.id == "reminders.smart_and_scheduled" and not runtime.smartRemindersEnabled:
            status = CapabilityAvailability.DISABLED
            reason = "Smart Reminders are turned off in Settings."
        elif (
            runtime is not None
            and item.id in ("movies.discovery_and_library", "movies.pip_and_mini_player")
            and runtime.moviesTvEnabled is False
        ):
            status = CapabilityAvailability.DISABLED
            reason = "Movies & TV section is currently disabled."
        elif runtime is not None and item.id == "movies.recommendations" and runtime.moviesRecommendationsEnabled is False:
            status = CapabilityAvailability.DISABLED
            reason = "Personalized recommendations are turned off."
        elif item.id == "movies.recommendations" and (
            features.get("movies_tv_enabled") is False
            or (runtime is not None and runtime.moviesTvEnabled is False)
        ):
            status = CapabilityAvailability.DISABLED
            reason = "Movies & TV section is currently disabled."
        elif runtime is not None and item.id == "movies.intro_skip" and runtime.playerIntroSkipEnabled is False:
            status = CapabilityAvailability.DISABLED
            reason = "Skip intro controls are turned off."
        elif item.id == "movies.intro_skip" and (
            features.get("movies_tv_enabled") is False
            or (runtime is not None and runtime.moviesTvEnabled is False)
        ):
            status = CapabilityAvailability.DISABLED
            reason = "Movies & TV section is currently disabled."
        elif item.id == "movies.discovery_and_library":
            provider_states = [
                ("Streaming Catalogue", moviebox_on),
                ("Classic Film Catalogue", ia_on),
                ("TV Episode Guide", tvmaze_on),
            ]
            enabled_providers = [name for name, on in provider_states if on]
            disabled_providers = [name for name, on in provider_states if not on]
            if not enabled_providers:
                status = CapabilityAvailability.CONDITIONALLY_AVAILABLE
                reason = "All online catalogue services are currently disabled; local Watchlist, history, and offline downloads remain available."
            elif disabled_providers:
                status = CapabilityAvailability.CONDITIONALLY_AVAILABLE
                reason = (
                    f"Active catalogue services: {', '.join(enabled_providers)}. "
                    f"Disabled: {', '.join(disabled_providers)}."
                )
        elif runtime is not None and item.id == "downloads.youtube_transcripts":
            if not runtime.youtubeTranscriptsReady:
                status = CapabilityAvailability.UNAVAILABLE
                reason = "YouTube transcript extraction is unavailable right now."
            elif runtime.ytDlpState == "FAILED":
                status = CapabilityAvailability.CONDITIONALLY_AVAILABLE
                reason = "On-device extractor initialization failed; watch-page captions fallback may still work when captions exist."
        elif runtime is not None and item.id == "downloads.saf_export":
            if runtime.configuredExportFolderWritable and runtime.configuredExportFolderName:
                status = CapabilityAvailability.SUPPORTED
                reason = f'Export folder "{runtime.configuredExportFolderName}" is ready.'
            elif runtime.configuredExportFolderName:
                status = CapabilityAvailability.CONDITIONALLY_AVAILABLE
                reason = f'Export folder "{runtime.configuredExportFolderName}" needs permission re-selection.'

        resolved.append(
            ResolvedCapabilityItem(
                id=item.id,
                section=item.section,
                title=item.title,
                description=item.description,
                status=status,
                reason=reason,
            )
        )

    provider_summary_line = (
        "- Active Laterbox Catalogue Services: "
        f"Streaming Catalogue={'on' if moviebox_on else 'off'}, "
        f"Classic Film Catalogue={'on' if ia_on else 'off'}, "
        f"TV Episode Guide={'on' if tvmaze_on else 'off'}"
    )
    summary_lines = [
        "Effective Laterbox Feature Availability (Respect Strictly):",
        f"- Manifest Revision: {manifest.manifestRevision} (synced={str(manifest_synced).lower()})",
        provider_summary_line,
    ]
    for r in resolved:
        reason_part = f" — {r.reason}" if r.reason else ""
        summary_lines.append(f"- [{r.section}] {r.title}: {r.status.value}{reason_part}")

    return {
        "manifestRevision": manifest.manifestRevision,
        "manifestHash": manifest.manifestHash,
        "manifestSynced": manifest_synced,
        "capabilities": [r.model_dump(mode="json") for r in resolved],
        "summaryBlock": "\n".join(summary_lines),
    }
