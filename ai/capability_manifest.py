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


class ResolvedCapabilityItem(BaseModel):
    id: str
    section: str
    title: str
    description: str
    status: CapabilityAvailability
    reason: Optional[str] = None


class ProductCapabilityManifest(BaseModel):
    manifestVersion: int = 2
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


MANIFEST_VERSION = 2
MANIFEST_REVISION = "2026.11.21-v2"

_DEFAULT_CAPABILITY_ITEMS: List[ProductCapabilityItem] = [
    ProductCapabilityItem(
        id="inbox.save_organize",
        section="Inbox",
        title="Save, Search & Organize Links",
        description="Save links via Share sheet, text-selection pill, Clipboard detection, or in-app sheet with offline Room search, filters, and layouts.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
    ),
    ProductCapabilityItem(
        id="collections.unified",
        section="Collections",
        title="Unified Collections",
        description="Create, rename, and delete custom collections holding both saved links and Movies & TV titles.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
    ),
    ProductCapabilityItem(
        id="downloads.media_extraction",
        section="Downloads",
        title="Media Downloader & Offline Library",
        description="Inspect and download video/audio formats on-device with Queue and Library tabs plus optional folder export.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
    ),
    ProductCapabilityItem(
        id="downloads.youtube_transcripts",
        section="Downloads",
        title="YouTube Captions & Transcript Export",
        description="Extract available YouTube captions for videos or playlists without downloading video/audio, copy to clipboard, and export Markdown (.md), Plain Text (.txt), or PDF (.pdf).",
        defaultStatus=CapabilityAvailability.CONDITIONALLY_AVAILABLE,
        conditionNote="Requires accessible caption tracks on the YouTube video or playlist; local Whisper speech transcription is not built in.",
    ),
    ProductCapabilityItem(
        id="downloads.saf_export",
        section="Downloads",
        title="Automatic Folder Export",
        description="Export downloaded media or transcript documents to a user-selected Android folder.",
        defaultStatus=CapabilityAvailability.CONDITIONALLY_AVAILABLE,
        conditionNote="Requires granting access to an export folder in Settings.",
    ),
    ProductCapabilityItem(
        id="movies.discovery_and_library",
        section="Movies & TV",
        title="Movies & TV Discovery and Library",
        description="Browse curated rails, search catalogue providers, manage Watchlist, Continue Watching, Collections, and watch history.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="movies_tv_enabled",
    ),
    ProductCapabilityItem(
        id="movies.recommendations",
        section="Movies & TV",
        title="Personalized Recommendations & Surprise Me",
        description="Shows Because You Watched, More Like This, and Surprise Me suggestions.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="movies_recommendations_enabled",
    ),
    ProductCapabilityItem(
        id="movies.pip_and_mini_player",
        section="Movies & TV",
        title="Picture-in-Picture & Mini-Player",
        description="Pressing Home or Back during active playback enters system Picture-in-Picture; pressing Back after pausing playback returns to Laterbox with its in-app mini-player.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        minVersionCode=62,
        remoteFeatureKey="movies_tv_enabled",
    ),
    ProductCapabilityItem(
        id="movies.intro_skip",
        section="Movies & TV",
        title="Skip Intro & Skip Recap",
        description="Shows skip buttons in the player when verified timestamps exist in source metadata.",
        defaultStatus=CapabilityAvailability.CONDITIONALLY_AVAILABLE,
        remoteFeatureKey="player_intro_skip_enabled",
        conditionNote="Appears only when verified intro or recap timestamps are provided by the stream source.",
    ),
    ProductCapabilityItem(
        id="sharing.deep_links_and_files",
        section="Sharing",
        title="Share Titles & Downloaded Files",
        description="Share Movie or TV Series links directly to Laterbox web/app links, and share generic downloaded files safely via Android FileProvider (individual downloaded episodes share the series link instead).",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        minVersionCode=62,
    ),
    ProductCapabilityItem(
        id="reminders.smart_and_scheduled",
        section="Reminders",
        title="Scheduled & Smart Reminders",
        description="Per-link reminders, Movies & TV viewing alerts, Quiet Hours, and notification history.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="smart_reminders_enabled",
    ),
    ProductCapabilityItem(
        id="assistant.chat_and_actions",
        section="Assistant",
        title="Laterbox Assistant & Actions",
        description="Streaming Q&A, live web search grounding for outside facts, and permission-aware in-app actions.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
        remoteFeatureKey="ai_assistant_enabled",
    ),
    ProductCapabilityItem(
        id="archive.saved_links",
        section="Archive",
        title="Archived Links",
        description="Store finished links out of the active Inbox with search and one-tap restore.",
        defaultStatus=CapabilityAvailability.SUPPORTED,
    ),
]


def compute_manifest_hash(items: List[ProductCapabilityItem], manifest_version: int = MANIFEST_VERSION) -> str:
    canonical = {
        "manifestVersion": manifest_version,
        "items": [item.model_dump(mode="json") for item in sorted(items, key=lambda i: i.id)],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


_DEFAULT_MANIFEST = ProductCapabilityManifest(
    manifestVersion=MANIFEST_VERSION,
    manifestRevision=MANIFEST_REVISION,
    manifestHash=compute_manifest_hash(_DEFAULT_CAPABILITY_ITEMS, MANIFEST_VERSION),
    items=_DEFAULT_CAPABILITY_ITEMS,
)


def get_default_manifest() -> ProductCapabilityManifest:
    return _DEFAULT_MANIFEST.model_copy(deep=True)


def evaluate_capabilities(
    *,
    runtime: Optional[RuntimeCapabilitySnapshot] = None,
    remote_config: Optional[ConfigPayload] = None,
) -> Dict[str, Any]:
    """Resolve effective live capability states from static manifest + remote config + Android runtime snapshot."""
    manifest = get_default_manifest()
    features = dict(remote_config.features) if remote_config and remote_config.features else {}
    maint = remote_config.maintenance if remote_config else None
    online_maintenance = bool(maint and maint.enabled and maint.mode in ("partial", "full"))
    maint_reason = (
        (maint.message or "").strip()
        or "Temporarily unavailable while Laterbox online services are in maintenance."
    ) if online_maintenance and maint else ""
    online_blocked_ids = {
        "movies.discovery_and_library",
        "movies.streaming_and_trailers",
        "movies.recommendations",
        "assistant.chat_and_actions",
        "downloads.youtube_transcripts",
        "downloads.media_and_web_articles",
    }

    manifest_synced = True
    if runtime and runtime.manifestHash:
        manifest_synced = runtime.manifestHash == manifest.manifestHash

    resolved: List[ResolvedCapabilityItem] = []
    client_ver = runtime.clientVersionCode if runtime else None

    for item in manifest.items:
        status = item.defaultStatus
        reason: Optional[str] = item.conditionNote

        if client_ver is not None and client_ver < item.minVersionCode:
            status = CapabilityAvailability.UNAVAILABLE
            reason = f"Requires a newer app version (build {item.minVersionCode}+)."
        elif online_maintenance and item.id in online_blocked_ids:
            status = CapabilityAvailability.DISABLED
            reason = maint_reason
        elif item.remoteFeatureKey and features.get(item.remoteFeatureKey) is False:
            status = CapabilityAvailability.DISABLED
            reason = "Currently turned off in Remote Configuration."
        elif runtime is not None:
            if item.id == "assistant.chat_and_actions" and not runtime.assistantEnabled:
                status = CapabilityAvailability.DISABLED
                reason = "Disabled in your Laterbox Assistant settings."
            elif item.id == "reminders.smart_and_scheduled" and not runtime.smartRemindersEnabled:
                status = CapabilityAvailability.DISABLED
                reason = "Smart Reminders are turned off in Settings."
            elif item.id == "movies.discovery_and_library" and runtime.moviesTvEnabled is False:
                status = CapabilityAvailability.DISABLED
                reason = "Movies & TV section is currently disabled."
            elif item.id == "movies.recommendations" and runtime.moviesRecommendationsEnabled is False:
                status = CapabilityAvailability.DISABLED
                reason = "Personalized recommendations are turned off."
            elif item.id == "downloads.youtube_transcripts":
                if not runtime.youtubeTranscriptsReady:
                    status = CapabilityAvailability.UNAVAILABLE
                    reason = "YouTube transcript extraction is unavailable right now."
                elif runtime.ytDlpState == "FAILED":
                    status = CapabilityAvailability.CONDITIONALLY_AVAILABLE
                    reason = "On-device extractor initialization failed; watch-page captions fallback may still work when captions exist."
            elif item.id == "downloads.saf_export":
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

    summary_lines = [
        "Effective Laterbox Feature Availability (Respect Strictly):",
        f"- Manifest Revision: {manifest.manifestRevision} (synced={str(manifest_synced).lower()})",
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
