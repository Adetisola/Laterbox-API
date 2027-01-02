"""Backend AI chat orchestrator with SSE streaming, Gemini Google Search grounding, capability awareness, and action handshake."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ai import capability_manifest, titles, voice_policy
from config import models as config_models, service as config_service

logger = logging.getLogger("laterbox_ai.orchestrator")


def _get_httpx():
    mod = globals().get("httpx")
    if mod is None:
        import httpx as _httpx
        globals()["httpx"] = _httpx
        return _httpx
    return mod


def __getattr__(name: str):
    if name == "httpx":
        return _get_httpx()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

DEFAULT_GEMINI_CHAT_MODEL = "gemini-4-hydrogen"
FALLBACK_GEMINI_CHAT_MODELS: Tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-flash-lite-latest",
    "gemini-3.6-flash",
)
_GOOGLE_SEARCH_COOLDOWN_UNTIL: float = 0.0
_GOOGLE_SEARCH_COOLDOWN_SEC: float = 60.0
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_ACTIONS_BLOCK_RE = re.compile(r"\[ACTIONS\]\s*([\s\S]*?)\s*\[/ACTIONS\]", re.IGNORECASE)
_ACTIONS_OPEN_RE = re.compile(r"\[ACTIONS\]", re.IGNORECASE)
_ALLOWED_SETTINGS_ROUTES = {
    "settings",
    "settings/appearance_profile",
    "settings/reminders_ai",
    "settings/reading_behavior",
    "settings/capture_shortcuts",
    "settings/media_downloads",
    "settings/movies",
    "settings/movies_tv",
    "settings/app_storage",
    "settings/data_storage",
    "settings/about_privacy",
}

ACTION_CATEGORY_MAP: Dict[str, str] = {
    "SEARCH_LINKS": "NAVIGATION_DISCOVERY",
    "OPEN_LINK_DETAIL": "NAVIGATION_DISCOVERY",
    "OPEN_DOWNLOADS": "NAVIGATION_DISCOVERY",
    "OPEN_YOUTUBE_TRANSCRIPTS": "NAVIGATION_DISCOVERY",
    "OPEN_COLLECTIONS": "NAVIGATION_DISCOVERY",
    "OPEN_SETTINGS": "NAVIGATION_DISCOVERY",
    "OPEN_MOVIES_HOME": "NAVIGATION_DISCOVERY",
    "SEARCH_MOVIES": "NAVIGATION_DISCOVERY",
    "OPEN_MOVIE_DETAIL": "NAVIGATION_DISCOVERY",
    "OPEN_MOVIE_PLAYER": "PLAYBACK_CONTROL",
    "RETRY_INSPECTION": "LIBRARY_MANAGEMENT",
    "RETRY_DOWNLOAD": "LIBRARY_MANAGEMENT",
    "REFRESH_METADATA": "LIBRARY_MANAGEMENT",
    "TOGGLE_MOVIE_WATCHLIST": "LIBRARY_MANAGEMENT",
    "ADD_MOVIE_TO_COLLECTION": "LIBRARY_MANAGEMENT",
    "MARK_MOVIE_WATCHED": "LIBRARY_MANAGEMENT",
    "SCHEDULE_MOVIE_REMINDER": "REMINDER_MANAGEMENT",
    "MUTE_SERIES_REMINDERS": "REMINDER_MANAGEMENT",
    "RENAME_CONVERSATION": "CONVERSATION_MANAGEMENT",
    "REMEMBER_MEMORY": "CONVERSATION_MANAGEMENT",
    "DELETE_CONVERSATION": "CONVERSATION_MANAGEMENT",
    "DELETE_DOWNLOAD": "LIBRARY_MANAGEMENT",
}

ALWAYS_AUTO_ALLOWED_CATEGORIES: set[str] = {"NAVIGATION_DISCOVERY", "PLAYBACK_CONTROL"}
IRREVERSIBLE_DESTRUCTIVE_ACTIONS = {"DELETE_CONVERSATION", "DELETE_DOWNLOAD"}

_CASUAL_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hello+|hey+|yo+|sup|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+doing)?|what'?s\s+up|thanks?(?:\s+you)?|thank\s+you|"
    r"okay|ok|cool|nice|great|awesome|bye|goodbye|see\s+ya)[!?.~\s]*$",
    re.IGNORECASE,
)


def is_casual_or_greeting_prompt(prompt: str) -> bool:
    """Returns True when the prompt is purely casual chat or greeting with no explicit task intent."""
    clean = (prompt or "").strip()
    return bool(clean and _CASUAL_GREETING_RE.match(clean))


class ChatTurnInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str = Field(pattern="^(user|model)$")
    text: str = Field(min_length=1, max_length=16000)


class RecentActionReceipt(BaseModel):
    model_config = ConfigDict(extra="ignore")

    actionId: Optional[str] = Field(default=None, max_length=128)
    actionType: str = Field(min_length=1, max_length=64)
    status: str = Field(pattern="^(executed|denied|failed)$")
    detail: str = Field(default="", max_length=500)


class ChatStreamRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    conversationId: str = Field(min_length=1, max_length=128)
    messages: List[ChatTurnInput] = Field(min_length=1, max_length=32)
    runtimeSnapshot: Optional[capability_manifest.RuntimeCapabilitySnapshot] = None
    runtimeContextBlock: str = Field(default="", max_length=32000)
    actionSpecBlock: str = Field(default="", max_length=8000)
    grantedCategories: List[str] = Field(default_factory=list)
    recentActionResults: List[RecentActionReceipt] = Field(default_factory=list, max_length=10)
    enableWebSearch: bool = True


class ActionResultReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversationId: str = Field(min_length=1, max_length=128)
    actionId: Optional[str] = Field(default=None, max_length=128)
    actionType: str = Field(min_length=1, max_length=64)
    category: Optional[str] = Field(default=None, max_length=64)
    status: str = Field(pattern="^(executed|denied|failed)$")
    detail: str = Field(default="", max_length=500)


_RECENT_ACTION_LOCK = threading.Lock()
_RECENT_ACTION_RESULTS: Dict[tuple[str, str], List[Dict[str, str]]] = {}


def _format_action_receipt_line(
    *,
    action_type: str,
    status: str,
    detail: str = "",
    action_id: Optional[str] = None,
) -> str:
    clean_id = (action_id or "").strip()
    clean_detail = detail.strip()
    parts = [f"- action={action_type}", f"status={status}"]
    if clean_detail:
        parts.append(f"detail={clean_detail}")
    if clean_id:
        parts.append(f"id={clean_id}")
    return " ".join(parts)


def record_action_result(report: ActionResultReport, *, scope_key: str = "anonymous") -> Dict[str, Any]:
    action_type = report.actionType.strip().upper()
    if action_type not in ACTION_CATEGORY_MAP:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported actionType: {report.actionType}",
        )
    category = report.category or ACTION_CATEGORY_MAP[action_type]
    detail = report.detail.strip()
    action_id = (report.actionId or "").strip()
    entry = {
        "actionId": action_id,
        "actionType": action_type,
        "status": report.status,
        "detail": detail,
    }
    bucket_key = ((scope_key or "anonymous").strip() or "anonymous", report.conversationId)
    with _RECENT_ACTION_LOCK:
        bucket = _RECENT_ACTION_RESULTS.setdefault(bucket_key, [])
        if action_id:
            bucket[:] = [item for item in bucket if item.get("actionId") != action_id]
        bucket.append(entry)
        if len(bucket) > 10:
            del bucket[:-10]
        if len(_RECENT_ACTION_RESULTS) > 500:
            oldest_key = next(iter(_RECENT_ACTION_RESULTS))
            if oldest_key != bucket_key:
                _RECENT_ACTION_RESULTS.pop(oldest_key, None)

    follow_up = detail
    if not follow_up:
        if report.status == "executed":
            follow_up = f"{action_type.replace('_', ' ').title()} completed."
        elif report.status == "denied":
            follow_up = f"{action_type.replace('_', ' ').title()} was not allowed. Nothing was changed."
        else:
            follow_up = f"{action_type.replace('_', ' ').title()} could not complete."

    return {
        "accepted": True,
        "conversationId": report.conversationId,
        "actionId": report.actionId,
        "actionType": action_type,
        "category": category,
        "status": report.status,
        "followUpMessage": follow_up,
    }


def get_recent_action_context(
    conversation_id: str,
    client_receipts: Optional[List[RecentActionReceipt]] = None,
    *,
    scope_key: str = "anonymous",
) -> str:
    merged: List[Dict[str, str]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    # Prefer verified local receipts sent by client first, then merge server in-memory receipts.
    for receipt in (client_receipts or []):
        action_id = (receipt.actionId or "").strip()
        action_type = receipt.actionType.strip().upper()
        status = receipt.status.strip().lower()
        detail = receipt.detail.strip()
        dedupe_key = (action_id or detail, action_type, status)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        merged.append(
            {
                "actionId": action_id,
                "actionType": action_type,
                "status": status,
                "detail": detail,
            }
        )

    bucket_key = ((scope_key or "anonymous").strip() or "anonymous", conversation_id)
    with _RECENT_ACTION_LOCK:
        stored_entries = [dict(item) for item in _RECENT_ACTION_RESULTS.get(bucket_key, [])]

    for entry in stored_entries:
        action_id = entry.get("actionId", "").strip()
        action_type = entry.get("actionType", "").strip().upper()
        status = entry.get("status", "").strip().lower()
        detail = entry.get("detail", "").strip()
        dedupe_key = (action_id or detail, action_type, status)
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        merged.append(entry)

    if not merged:
        return ""
    lines = [
        _format_action_receipt_line(
            action_type=item["actionType"],
            status=item["status"],
            detail=item.get("detail", ""),
            action_id=item.get("actionId"),
        )
        for item in merged[-10:]
    ]
    return "Recent Recorded Device Action Outcomes (treat strictly as factual outcomes):\n" + "\n".join(lines)


def get_gemini_chat_model() -> str:
    val = os.environ.get("GEMINI_MODEL", "").strip()
    return val or DEFAULT_GEMINI_CHAT_MODEL


_LEAKED_BRACKET_ID_RE = re.compile(
    r"\s*\[(?:providerId|titleId|linkId|taskId|assetId|collectionId)\s*=[^\]]*\]",
    re.IGNORECASE,
)
_LEAKED_PAREN_ID_RE = re.compile(
    r"\s*\((?:(?:providerId|titleId|linkId|taskId|assetId|collectionId)\s*[:=][^)]*)\)",
    re.IGNORECASE,
)
_LEAKED_INLINE_ID_RE = re.compile(
    r"\b(?:providerId|titleId|linkId|taskId|assetId|collectionId)\s*[:=]\s*['\"]?[A-Za-z0-9_:\-]+['\"]?",
    re.IGNORECASE,
)
_LEAKED_PROVIDER_RE = re.compile(r"\b(?:MovieBox|TVMaze|TVmaze|TMDB)\b")


def sanitize_assistant_display_text(text: str) -> str:
    """Strip accidentally leaked internal IDs or provider brand names from visible assistant prose."""
    if not text:
        return ""
    cleaned = _LEAKED_BRACKET_ID_RE.sub("", text)
    cleaned = _LEAKED_PAREN_ID_RE.sub("", cleaned)
    cleaned = _LEAKED_INLINE_ID_RE.sub("", cleaned)
    cleaned = _LEAKED_PROVIDER_RE.sub("Laterbox", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([,.;:!?])", r"\1", cleaned)
    return cleaned


def redact_sensitive_text(text: str, api_key: Optional[str] = None) -> str:
    if not text:
        return ""
    cleaned = text
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    try:
        from gateway.adapters import redact_secrets

        cleaned = redact_secrets(cleaned, secret=api_key)
    except Exception:
        cleaned = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", cleaned)
    return cleaned


def _is_valid_action_entry(action_type: str, entry: Dict[str, Any]) -> bool:
    """Validate required fields for each allowlisted action type."""
    if action_type in {
        "OPEN_MOVIE_DETAIL",
        "OPEN_MOVIE_PLAYER",
        "TOGGLE_MOVIE_WATCHLIST",
        "MARK_MOVIE_WATCHED",
        "MUTE_SERIES_REMINDERS",
    }:
        return bool(str(entry.get("titleId") or "").strip())
    if action_type == "ADD_MOVIE_TO_COLLECTION":
        return bool(str(entry.get("titleId") or "").strip() and str(entry.get("collectionName") or "").strip())
    if action_type == "SCHEDULE_MOVIE_REMINDER":
        tid = str(entry.get("titleId") or "").strip()
        try:
            trig = int(entry.get("triggerAtMillis") or 0)
        except Exception:
            trig = 0
        return bool(tid and trig > 0)
    if action_type in {"OPEN_LINK_DETAIL", "RETRY_INSPECTION", "REFRESH_METADATA"}:
        return bool(str(entry.get("linkId") or "").strip())
    if action_type == "RETRY_DOWNLOAD":
        return bool(str(entry.get("taskId") or "").strip())
    if action_type == "DELETE_DOWNLOAD":
        return bool(str(entry.get("taskId") or "").strip() or str(entry.get("assetId") or "").strip())
    if action_type in {"SEARCH_LINKS", "SEARCH_MOVIES"}:
        return bool(str(entry.get("query") or "").strip())
    if action_type == "RENAME_CONVERSATION":
        return bool(str(entry.get("newTitle") or "").strip())
    if action_type == "REMEMBER_MEMORY":
        return bool(str(entry.get("note") or "").strip())
    if action_type == "OPEN_SETTINGS":
        route = str(entry.get("route") or "settings").strip()
        if route not in _ALLOWED_SETTINGS_ROUTES:
            entry["route"] = "settings"
        return True
    return True


def _clean_actions_json_blob(raw_blob: str) -> str:
    cleaned = (raw_blob or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Remove trailing commas before closing brackets/braces
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
    return cleaned.strip()


def extract_actions_and_display_text(full_text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract optional [ACTIONS] JSON block from model output and strip it from display text."""
    raw = (full_text or "").strip()
    match = _ACTIONS_BLOCK_RE.search(raw)
    if not match:
        partial_match = _ACTIONS_OPEN_RE.search(raw)
        if partial_match:
            return raw[: partial_match.start()].strip(), []
        return raw, []

    actions: List[Dict[str, Any]] = []
    try:
        parsed = json.loads(_clean_actions_json_blob(match.group(1)))
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict) and isinstance(entry.get("type"), str):
                    action_type = entry.get("type", "").strip().upper()
                    if action_type not in ACTION_CATEGORY_MAP:
                        continue
                    normalized_entry = dict(entry)
                    normalized_entry["type"] = action_type
                    if not _is_valid_action_entry(action_type, normalized_entry):
                        logger.warning("Dropping invalid %s action missing required fields", action_type)
                        continue
                    actions.append(normalized_entry)
                    if len(actions) >= 4:
                        break
    except Exception as exc:
        logger.warning("Failed to parse [ACTIONS] JSON block: %s", exc)
        actions = []

    display = (raw[: match.start()] + raw[match.end() :]).strip()
    return display, actions


def classify_action_approval(
    action: Dict[str, Any],
    granted_categories: List[str],
) -> Tuple[str, bool]:
    action_type = str(action.get("type") or "").strip().upper()
    category = ACTION_CATEGORY_MAP.get(action_type, "LIBRARY_MANAGEMENT")
    if action_type in IRREVERSIBLE_DESTRUCTIVE_ACTIONS:
        return category, True
    if category in ALWAYS_AUTO_ALLOWED_CATEGORIES:
        return category, False
    if category in granted_categories:
        return category, False
    return category, True


def _format_sse_event(event_name: str, data: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _sanitize_catalog_attr(value: Any) -> str:
    return re.sub(r"[\r\n\t]+", " ", str(value or "")).strip().replace('"', "'")


_NON_MEDIA_OPEN_RE = re.compile(
    r"\b(?:settings?|preferences?|downloads?|inbox|collections?|bookmarks?|links?|articles?|transcripts?|profile|archive|reminders?|notifications?|theme|storage|privacy|help)\b",
    re.IGNORECASE,
)
_EXPLICIT_MEDIA_INTENT_RE = re.compile(
    r"\b(?:movie|movies|film|films|series|tv\s+show|tv\s+series|episode|episodes|season|seasons|"
    r"watchlist|watch|watching|stream|streaming|catalog|catalogue|trailer|cast|imdb|cinema|anime|binge|"
    r"similar\s+to|recommend(?:\s+me)?\s+(?:a\s+)?(?:movie|film|show|series|anime|something\s+to\s+watch)|"
    r"continue\s+watching|mark\s+.+\s+watched|add\s+.+\s+to\s+(?:my\s+)?watchlist)\b",
    re.IGNORECASE,
)
_MEDIA_ACTION_LEAD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:play|resume|watch|stream|open(?:\s+details?)?(?:\s+(?:for|of))?|find\s+(?:the\s+)?(?:movie|show|series|film)|search\s+(?:for\s+)?(?:movie|show|series|film)|download)\s+(.+)$",
    re.IGNORECASE,
)
_ANAPHORA_FOLLOWUP_RE = re.compile(
    r"^\s*(?:please\s+)?(?:can\s+you\s+)?(?:play|watch|resume|open|download|add|mark|remind\s+me(?:\s+about)?)\s+(?:it|that|this|the\s+(?:first|second|third|last)\s+one|season\s+\d+|episode\s+\d+|s\d+e\d+)\b",
    re.IGNORECASE,
)
_LOCAL_ONLY_WEB_SKIP_RE = re.compile(
    r"\b(?:my\s+(?:inbox|links?|saves?|saved|collections?|downloads?|watchlist|reminders?|history|settings?|transcripts?|notes?)|"
    r"open\s+(?:settings?|downloads?|collections?|inbox|transcripts?)|"
    r"rename\s+this\s+(?:chat|conversation)|delete\s+this\s+(?:chat|conversation)|"
    r"remember\s+that\s+i)\b",
    re.IGNORECASE,
)


def _should_enable_web_search(request_enabled: bool, last_user_prompt: str) -> bool:
    if not request_enabled:
        return False
    clean = (last_user_prompt or "").strip()
    if not clean or is_casual_or_greeting_prompt(clean):
        return False
    # Skip web search for purely local Laterbox library/app commands unless user explicitly asks an external/web question
    if _LOCAL_ONLY_WEB_SKIP_RE.search(clean) and not re.search(
        r"\b(?:web|google|online|news|release\s+date|when\s+did|come\s+out|came\s+out|released|what\s+year|cast|director|review|who\s+is|who\s+directed)\b",
        clean,
        re.IGNORECASE,
    ):
        return False
    return True


def _extract_media_search_query(prompt: str) -> str:
    """Extract a clean movie/series title query while preserving stopwords inside real titles (e.g. 'The Last of Us', 'Good Omens')."""
    raw = (prompt or "").split("[Attached Titles]")[0].split("[ATTACHED TITLES]")[0]
    raw = raw.split("[Referenced Saved Links]")[0].split("[REFERENCED SAVED LINKS]")[0].strip()
    if not raw:
        return ""
    # Strip trailing episode/season specifiers
    cleaned = re.sub(r"\bseason\s+\d+\b", " ", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bepisode\s+\d+\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bs\d+e\d+\b", " ", cleaned, flags=re.IGNORECASE)
    # Strip leading conversational command/question prefixes WITHOUT stripping inner title words
    cleaned = re.sub(
        r"^\s*(?:hey\s+laterbox[,!\s]*|yes[,!\s]+|yeah[,!\s]+|ok(?:ay)?[,!\s]+|please\s+|can\s+you\s+(?:please\s+)?|could\s+you\s+(?:please\s+)?|"
        r"i\s+want\s+to\s+|let'?s\s+|help\s+me\s+)*"
        r"(?:open\s+up(?:\s+like)?|play|watch|resume|stream|download|open(?:\s+details?)?(?:\s+(?:for|of))?|"
        r"show(?:\s+me)?(?:\s+details?)?(?:\s+(?:for|of))?|find(?:\s+me)?|search(?:\s+for)?|"
        r"add|mark|remind\s+me\s+(?:to\s+watch|about)?|tell\s+me\s+(?:about|the\s+(?:current\s+)?(?:state|status)\s+of)|"
        r"do\s+you\s+know\s+(?:about|anything\s+about)|"
        r"what'?s\s+(?:the\s+)?(?:current\s+)?(?:state|status|latest(?:\s+news)?|update|release\s+date)\s+(?:of|on|for)|"
        r"what\s+is\s+(?:the\s+)?(?:current\s+)?(?:state|status|latest(?:\s+news)?|update|release\s+date)\s+(?:of|on|for)|"
        r"what\s+is|is)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip a second nested conversational question lead if present (e.g., "open up what's the current state of ...")
    cleaned = re.sub(
        r"^(?:like\s+)?(?:what'?s|what\s+is)\s+(?:the\s+)?(?:current\s+)?(?:state|status|latest(?:\s+news)?|update|release\s+date)\s+(?:of|on|for)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip leading generic media nouns only at the start (e.g., "the movie Inception" -> "Inception")
    cleaned = re.sub(
        r"^(?:the\s+)?(?:movie|film|series|tv\s+show|tv\s+series|show|anime)\s+(?:called\s+|titled\s+)?",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip leading "the " before a single/short title ending with "movie/film/series" (e.g., "the Doomsday movie" -> "Doomsday")
    cleaned = re.sub(
        r"^the\s+(.+?)\s+(?:movie|film|series|tv\s+show|tv\s+series|show|anime)(?:\s+is)?\s*[?.!]*$",
        r"\1",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Strip trailing generic media noun or command suffixes (e.g., "Doomsday movie", "to my watchlist", "as watched", "on laterbox")
    cleaned = re.sub(
        r"\s+(?:(?:movie|film|series|tv\s+show|tv\s+series|show|anime)(?:\s+is)?|"
        r"to\s+(?:my\s+)?(?:watchlist|collection\s+.*)|from\s+(?:my\s+)?watchlist|"
        r"as\s+watched|on\s+laterbox|in\s+laterbox|for\s+me|please|tonight|tomorrow|good\??|worth\s+watching\??)\s*[?.!]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Normalize punctuation, keep alphanumeric and spaces
    cleaned = re.sub(r"[^a-zA-Z0-9\s']", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    tokens = cleaned.split()
    # Reject purely generic single-word pronouns/fillers
    if len(tokens) == 1 and tokens[0].lower() in {
        "it", "that", "this", "something", "anything", "movie", "movies", "series", "show", "shows", "film", "films", "one", "good", "best"
    }:
        return ""
    return " ".join(tokens[:6])


def _fetch_catalog_context_with_sources(
    last_user_prompt: str,
    *,
    runtime_snapshot: Optional[capability_manifest.RuntimeCapabilitySnapshot] = None,
    remote_config: Optional[config_models.ConfigPayload] = None,
    conversation_messages: Optional[List[ChatTurnInput]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Safely inspect active catalog items matching a media/action prompt and return (context_block, structured_sources)."""
    from config.validation import is_notice_active_at

    features = dict(remote_config.features) if remote_config and remote_config.features else {}
    maint = remote_config.maintenance if remote_config else None
    online_maintenance = bool(
        maint
        and maint.enabled
        and maint.mode in ("partial", "full")
        and is_notice_active_at(maint.starts_at, maint.ends_at, maint.expires_at)
    )
    services_paused = online_maintenance or (
        runtime_snapshot is not None and runtime_snapshot.onlineServicesPaused is True
    )
    movies_tv_on = (features.get("movies_tv_enabled") is not False) and (
        runtime_snapshot.moviesTvEnabled is not False if runtime_snapshot is not None else True
    )
    if services_paused or not movies_tv_on:
        return "", []

    moviebox_on = (features.get("provider_moviebox_enabled") is not False) and (
        runtime_snapshot.providerMovieboxEnabled is not False if runtime_snapshot is not None else True
    )
    ia_on = (features.get("provider_internet_archive_enabled") is not False) and (
        runtime_snapshot.providerInternetArchiveEnabled is not False if runtime_snapshot is not None else True
    )
    tvmaze_on = (features.get("provider_tvmaze_enabled") is not False) and (
        runtime_snapshot.providerTvmazeEnabled is not False if runtime_snapshot is not None else True
    )
    if not (moviebox_on or ia_on or tvmaze_on):
        return "", []

    raw_prompt = (last_user_prompt or "").strip()
    lower = raw_prompt.lower()
    if not raw_prompt or is_casual_or_greeting_prompt(raw_prompt):
        return "", []

    has_attached_titles = "[attached titles]" in lower
    has_explicit_media = bool(_EXPLICIT_MEDIA_INTENT_RE.search(raw_prompt))
    has_media_action_lead = bool(_MEDIA_ACTION_LEAD_RE.match(raw_prompt)) and not bool(_NON_MEDIA_OPEN_RE.search(raw_prompt))
    is_anaphora = bool(_ANAPHORA_FOLLOWUP_RE.match(raw_prompt))

    if not (has_attached_titles or has_explicit_media or has_media_action_lead or is_anaphora):
        return "", []

    query = _extract_media_search_query(raw_prompt)
    # Multi-turn entity carryover: if user said "play it" / "add that to watchlist", look back 1-2 turns
    if (not query or is_anaphora) and conversation_messages:
        for prior in reversed(conversation_messages[:-1][-4:]):
            prior_text = (prior.text or "").strip()
            if not prior_text:
                continue
            # Prefer quoted or bolded title from prior assistant reply, or extract from prior user turn
            bold_matches = re.findall(r"\*\*([^*]{2,50})\*\*", prior_text)
            if prior.role == "model" and bold_matches:
                candidate = _extract_media_search_query(bold_matches[0])
                if candidate:
                    query = candidate
                    break
            elif prior.role == "user":
                candidate = _extract_media_search_query(prior_text)
                if candidate:
                    query = candidate
                    break
    if not query:
        return "", []

    def _norm_title(t: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", (t or "").lower())).strip()

    norm_query = _norm_title(query)
    norm_query_no_the = re.sub(r"^the\s+", "", norm_query).strip()

    def _score_candidate(title: str, rating_raw: Any = None) -> float:
        nt = _norm_title(title)
        nt_no_the = re.sub(r"^the\s+", "", nt).strip()
        score = 0.0
        if nt == norm_query or (norm_query_no_the and nt_no_the == norm_query_no_the):
            score += 100.0
        elif nt.startswith(norm_query) or (norm_query_no_the and nt_no_the.startswith(norm_query_no_the)):
            score += 65.0
        elif norm_query in nt or (norm_query_no_the and norm_query_no_the in nt_no_the):
            score += 40.0
        else:
            q_set = set(norm_query.split())
            t_set = set(nt.split())
            if q_set and t_set:
                score += 30.0 * (len(q_set & t_set) / float(len(q_set)))
        try:
            rating_val = float(str(rating_raw or "").strip())
            if 0.0 < rating_val <= 10.0:
                score += min(rating_val, 10.0)
        except Exception:
            pass
        return score

    from concurrent.futures import ThreadPoolExecutor, as_completed

    hx = _get_httpx()

    def _fetch_moviebox() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        scored_items: List[Tuple[float, Dict[str, Any]]] = []
        try:
            import api as main_api

            engine = main_api._get_engine()
            raw = engine.search(query=query, page=1, per_page=8)
            # api.py engine.search() returns List[Dict] with snake_case keys; also support legacy {"items": [...]}
            if isinstance(raw, list):
                items = raw
            elif isinstance(raw, dict):
                items = raw.get("items") or raw.get("list") or []
            else:
                items = []
            if isinstance(items, list):
                for item in items[:8]:
                    if not isinstance(item, dict):
                        continue
                    sid = _sanitize_catalog_attr(item.get("subject_id") or item.get("subjectId") or item.get("id"))
                    title = _sanitize_catalog_attr(item.get("title"))
                    if not sid or not title:
                        continue
                    release = _sanitize_catalog_attr(item.get("release_date") or item.get("releaseDate"))[:4]
                    raw_stype = str(item.get("subject_type") or item.get("subjectType") or "").strip()
                    raw_type_label = str(item.get("type") or "").strip().lower()
                    is_series = raw_stype == "2" or raw_type_label in ("series", "tv", "tv_series", "tv series")
                    stype = "TV Series" if is_series else "Movie"
                    cover = item.get("cover")
                    poster = ""
                    if isinstance(cover, dict):
                        poster = str(cover.get("url") or "").strip()
                    elif isinstance(cover, str):
                        poster = cover.strip()
                    if not poster:
                        poster = str(item.get("poster") or item.get("posterUrl") or "").strip()
                    rating_raw = item.get("imdb_rating") or item.get("imdbRatingValue") or item.get("rating")
                    sc = _score_candidate(title, rating_raw)
                    scored_items.append((
                        sc,
                        {
                            "kind": "title",
                            "providerId": "moviebox",
                            "titleId": sid,
                            "title": title,
                            "year": release or None,
                            "mediaKind": "tv_series" if is_series else "movie",
                            "typeLabel": stype,
                            "posterUrl": poster or None,
                            "score": sc,
                        },
                    ))
        except Exception:
            pass
        scored_items.sort(key=lambda pair: pair[0], reverse=True)
        top_sources = [entry for _, entry in scored_items[:5]]
        return top_sources, top_sources

    def _fetch_ia() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        out_sources: List[Dict[str, Any]] = []
        try:
            ia_query = (
                "(collection:feature_films OR collection:film_noir OR collection:sci_fi_horror "
                "OR collection:comedy_films OR collection:animationandcartoons) "
                f"AND mediatype:movies AND format:h.264 AND ({query})"
            )
            with hx.Client(timeout=1.4) as client:
                resp = client.get(
                    "https://archive.org/advancedsearch.php",
                    params={
                        "q": ia_query,
                        "fl[]": ["identifier", "title", "year"],
                        "sort[]": "downloads desc",
                        "rows": 3,
                        "page": 1,
                        "output": "json",
                    },
                    headers={"User-Agent": "LaterboxAPI/1.0"},
                )
                if resp.status_code < 400:
                    payload = resp.json()
                    docs = ((payload.get("response") or {}).get("docs")) if isinstance(payload, dict) else None
                    if isinstance(docs, list):
                        for doc in docs[:3]:
                            if not isinstance(doc, dict):
                                continue
                            ident = _sanitize_catalog_attr(doc.get("identifier"))
                            raw_title = doc.get("title")
                            if isinstance(raw_title, list):
                                raw_title = raw_title[0] if raw_title else ""
                            title = _sanitize_catalog_attr(raw_title)
                            if not ident or not title:
                                continue
                            raw_year = doc.get("year")
                            if isinstance(raw_year, list):
                                raw_year = raw_year[0] if raw_year else ""
                            year = _sanitize_catalog_attr(raw_year)[:4]
                            out_sources.append({
                                "kind": "title",
                                "providerId": "ia",
                                "titleId": ident,
                                "title": title,
                                "year": year or None,
                                "mediaKind": "movie",
                                "typeLabel": "Movie",
                                "posterUrl": f"https://archive.org/services/img/{ident}",
                                "score": _score_candidate(title),
                            })
        except Exception:
            pass
        return out_sources, out_sources

    mb_sources: List[Dict[str, Any]] = []
    ia_sources: List[Dict[str, Any]] = []

    # Sequential fallback: query MovieBox first (primary source of truth).
    # Only query Internet Archive if MovieBox is disabled or returned zero results,
    # avoiding a wasted 1.4s parallel IA wait on every MovieBox hit.
    if moviebox_on:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(_fetch_moviebox)
            _, mb_sources = fut.result(timeout=2.4)
        except Exception:
            mb_sources = []
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    if not mb_sources and ia_on:
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            fut = pool.submit(_fetch_ia)
            _, ia_sources = fut.result(timeout=1.6)
        except Exception:
            ia_sources = []
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    # MovieBox is the primary source of truth for playable/downloadable titles.
    # Secondary metadata providers (TVmaze/TMDB) must never replace MovieBox destinations.
    primary_sources = mb_sources if mb_sources else (ia_sources if ia_sources else [])
    if not primary_sources:
        return "", []

    confidence_tag = ""
    if len(primary_sources) == 1 and primary_sources[0].get("score", 0.0) >= 65.0:
        confidence_tag = "[HIGH_CONFIDENCE_MATCH]"
    elif len(primary_sources) >= 2:
        top_score = float(primary_sources[0].get("score", 0.0))
        second_score = float(primary_sources[1].get("score", 0.0))
        if top_score >= 100.0 and (top_score - second_score) >= 20.0:
            confidence_tag = "[HIGH_CONFIDENCE_MATCH]"
        elif top_score >= 65.0 and second_score >= 65.0 and abs(top_score - second_score) < 20.0:
            confidence_tag = "[AMBIGUOUS_MATCHES]"

    source_label = "Laterbox Catalogue" if mb_sources else "Laterbox Classic Catalogue"
    header = f'Active {source_label} Search Snapshot for "{query}"'
    if confidence_tag:
        header = f"{header} {confidence_tag}"
    lines = [
        f"{header} (use exact providerId/titleId ONLY inside hidden [ACTIONS] JSON — NEVER print IDs or provider names in visible prose):"
    ]

    clean_sources: List[Dict[str, Any]] = []
    for src in primary_sources[:5]:
        pid = src["providerId"]
        tid = src["titleId"]
        title = src["title"]
        stype = src.get("typeLabel") or ("TV Series" if src.get("mediaKind") == "tv_series" else "Movie")
        year = src.get("year") or ""
        lines.append(
            f'- providerId="{pid}" titleId="{tid}" type="{stype}" title="{title}" year="{year}"'
        )
        clean_sources.append({
            "kind": "title",
            "providerId": pid,
            "titleId": tid,
            "title": title,
            "year": src.get("year"),
            "mediaKind": src.get("mediaKind"),
            "posterUrl": src.get("posterUrl"),
        })

    return ("\n".join(lines) if len(lines) > 1 else ""), clean_sources[:6]


def _maybe_fetch_catalog_context(
    last_user_prompt: str,
    *,
    runtime_snapshot: Optional[capability_manifest.RuntimeCapabilitySnapshot] = None,
    remote_config: Optional[config_models.ConfigPayload] = None,
) -> str:
    context_text, _ = _fetch_catalog_context_with_sources(
        last_user_prompt,
        runtime_snapshot=runtime_snapshot,
        remote_config=remote_config,
    )
    return context_text


def get_gemini_chat_model_candidates() -> List[str]:
    primary = get_gemini_chat_model()
    seen: List[str] = []
    for candidate in (primary, *FALLBACK_GEMINI_CHAT_MODELS):
        clean = (candidate or "").strip()
        if clean and clean not in seen:
            seen.append(clean)
    return seen


def _build_gemini_payload(
    request: ChatStreamRequest,
    system_instruction: str,
    include_web_search: Optional[bool] = None,
    thinking_level: Optional[str] = None,
) -> Dict[str, Any]:
    contents = [
        {"role": turn.role, "parts": [{"text": turn.text}]}
        for turn in request.messages[-16:]
    ]
    generation_config: Dict[str, Any] = {
        "temperature": 0.65,
        "maxOutputTokens": 4096,
    }
    if thinking_level:
        generation_config["thinkingConfig"] = {"thinkingLevel": thinking_level}
    payload: Dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": generation_config,
    }
    use_search = request.enableWebSearch if include_web_search is None else include_web_search
    if use_search:
        payload["tools"] = [{"google_search": {}}]
    return payload


async def stream_chat_events(request: ChatStreamRequest, *, scope_key: str = "anonymous") -> AsyncIterator[str]:
    remote_cfg = None
    try:
        policy_rec = await asyncio.to_thread(config_service.get_published_policy_cached)
        remote_cfg = policy_rec.config
    except Exception:
        remote_cfg = None

    cap_eval = capability_manifest.evaluate_capabilities(
        runtime=request.runtimeSnapshot,
        remote_config=remote_cfg,
    )

    yield _format_sse_event(
        "response_start",
        {
            "conversationId": request.conversationId,
            "manifestRevision": cap_eval["manifestRevision"],
            "manifestSynced": cap_eval["manifestSynced"],
            "voicePolicyVersion": voice_policy.VOICE_POLICY_VERSION,
        },
    )

    api_key = titles.get_gemini_api_key()
    if not api_key:
        yield _format_sse_event(
            "response_error",
            {
                "code": "AI_NOT_CONFIGURED",
                "message": "Laterbox Assistant isn't configured on this server yet.",
                "retryable": False,
            },
        )
        return

    last_user_prompt = next(
        (m.text for m in reversed(request.messages) if m.role == "user"),
        "",
    )
    catalog_context, catalog_sources = await asyncio.to_thread(
        _fetch_catalog_context_with_sources,
        last_user_prompt,
        runtime_snapshot=request.runtimeSnapshot,
        remote_config=remote_cfg,
        conversation_messages=request.messages,
    )
    recent_action_context = get_recent_action_context(
        request.conversationId,
        client_receipts=request.recentActionResults,
        scope_key=scope_key,
    )
    runtime_ctx_str = request.runtimeContextBlock.strip()
    time_fallback_block = ""
    if "currentepochmillis" not in runtime_ctx_str.lower():
        now_utc = datetime.now(timezone.utc)
        time_fallback_block = (
            f"Server reference UTC time: {now_utc.isoformat().replace('+00:00', 'Z')} "
            f"(epochMillis={int(now_utc.timestamp() * 1000)})"
        )
    combined_runtime_context = "\n\n".join(
        block
        for block in (runtime_ctx_str, time_fallback_block, recent_action_context, catalog_context)
        if block
    )

    use_web_search = _should_enable_web_search(bool(request.enableWebSearch), last_user_prompt)

    system_instruction = voice_policy.build_system_prompt(
        effective_capabilities_block=cap_eval["summaryBlock"],
        runtime_context_block=combined_runtime_context,
        action_spec_block=request.actionSpecBlock,
        external_search_enabled=use_web_search,
        use_server_action_spec=True,
    )

    from gateway import GatewayError, GatewayErrorKind, get_model_gateway
    import time as _time

    gw = get_model_gateway()
    gw_policy = await asyncio.to_thread(gw.get_policy)
    if gw_policy.globalPaused:
        yield _format_sse_event(
            "response_error",
            {
                "code": "GATEWAY_PAUSED",
                "message": gw_policy.pausedReason or "Laterbox Assistant is temporarily paused for maintenance.",
                "retryable": True,
            },
        )
        return

    route_cfg = gw_policy.taskRoutes.get("assistant_reasoning")
    check_gate = getattr(gw, "_check_gate_and_budget", None)
    if callable(check_gate):
        try:
            from gateway.models import GatewayRequestOptions, TaskPriority

            gate_opts = GatewayRequestOptions(
                task="assistant_reasoning",
                priority=TaskPriority.USER_FACING,
            )
            check_gate(gate_opts, gw_policy)
        except GatewayError as gate_err:
            yield _format_sse_event(
                "response_error",
                {
                    "code": gate_err.kind.value.upper(),
                    "message": gate_err.message or "Laterbox Assistant is temporarily unavailable.",
                    "retryable": gate_err.kind in (GatewayErrorKind.RATE_LIMITED, GatewayErrorKind.QUOTA_EXHAUSTED, GatewayErrorKind.GATEWAY_PAUSED),
                },
            )
            return
        except Exception:
            pass

    disabled_models = set(gw_policy.disabledModels or [])
    if route_cfg is not None:
        raw_candidates = [route_cfg.primaryModel, *route_cfg.fallbackModels, *FALLBACK_GEMINI_CHAT_MODELS]
    else:
        raw_candidates = get_gemini_chat_model_candidates()
    base_candidates: List[str] = []
    for candidate in raw_candidates:
        clean = (candidate or "").strip()
        if clean and clean not in base_candidates:
            base_candidates.append(clean)
    model_candidates = [m for m in base_candidates if m not in disabled_models and not gw._is_circuit_open(m)]
    if not model_candidates:
        model_candidates = [m for m in base_candidates if m not in disabled_models]
    if not model_candidates:
        yield _format_sse_event(
            "response_error",
            {
                "code": "MODEL_DISABLED",
                "message": "Laterbox Assistant models are currently disabled by policy.",
                "retryable": False,
            },
        )
        return

    route_thinking_level = (getattr(route_cfg, "thinkingLevel", None) or "low") if route_cfg is not None else "low"

    accumulated_raw: List[str] = []
    sent_display_len = 0
    pending_tail = ""
    actions_tag_seen = False
    grounding_sources: List[Dict[str, str]] = []
    seen_urls: set[str] = set()
    finish_reason: Optional[str] = None
    stream_usage_in = 0
    stream_usage_out = 0
    stream_usage_cached = 0
    active_model_used = model_candidates[0]
    stream_started_at = _time.monotonic()
    attempt_started_at = stream_started_at

    backoff_index = 0
    last_status_code: Optional[int] = None
    last_error_kind: Optional[GatewayErrorKind] = None
    last_retry_after_sec: Optional[float] = None
    last_timed_out = False
    project_quota_blocked = False
    attempted_any_model = False
    all_models_quota_exhausted = False
    recorded_final_error = False
    succeeded = False

    try:
        global _GOOGLE_SEARCH_COOLDOWN_UNTIL
        from gateway.adapters import classify_http_error, parse_retry_after_header

        hx = _get_httpx()
        route_timeout = float(getattr(route_cfg, "timeoutSec", 22.0) or 22.0) if route_cfg is not None else 22.0
        read_timeout = max(12.0, min(route_timeout, 25.0))
        timeout = hx.Timeout(connect=8.0, read=read_timeout, write=15.0, pool=8.0)

        now_mono = _time.monotonic()
        search_in_cooldown = use_web_search and (now_mono < _GOOGLE_SEARCH_COOLDOWN_UNTIL)
        search_passes: List[bool] = (
            [False]
            if (not use_web_search or search_in_cooldown)
            else [True, False]
        )

        async with hx.AsyncClient(timeout=timeout) as client:
            for pass_idx, pass_web_search in enumerate(search_passes):
                if pass_idx > 0:
                    # Grounded pass exhausted all models (e.g. Google Search grounding quota 429).
                    # Briefly cool down grounding so follow-up turns succeed immediately via ungrounded models.
                    if last_status_code == 429 and last_error_kind != GatewayErrorKind.QUOTA_EXHAUSTED:
                        _GOOGLE_SEARCH_COOLDOWN_UNTIL = _time.monotonic() + _GOOGLE_SEARCH_COOLDOWN_SEC
                    logger.warning(
                        "All models failed with web_search=True (last_status=%s); falling back to ungrounded pass",
                        last_status_code,
                    )
                    yield ": keepalive\n\n"

                idx = 0
                pass_attempted_models: set[str] = set()
                pass_quota_hits = 0
                while idx < len(model_candidates):
                    now_mono = _time.monotonic()
                    proj_open_until = float(getattr(gw, "_project_quota_open_until", 0.0) or 0.0)
                    if now_mono < proj_open_until:
                        last_status_code = 429
                        last_error_kind = GatewayErrorKind.QUOTA_EXHAUSTED
                        last_retry_after_sec = max(1.0, round(proj_open_until - now_mono, 1))
                        last_timed_out = False
                        project_quota_blocked = True
                        break
                    model = model_candidates[idx]
                    if gw._is_circuit_open(model):
                        idx += 1
                        continue
                    active_model_used = model
                    url = f"{GEMINI_API_BASE}/{model}:streamGenerateContent?alt=sse"
                    model_web_search = pass_web_search
                    model_thinking_level: Optional[str] = route_thinking_level

                    advance_to_next_model = False
                    while True:
                        # Reset per-attempt buffers before each model/retry attempt so fallback models
                        # never inherit partial [ACTIONS] flags, pending bracket tails, or stale usage.
                        if sent_display_len == 0:
                            accumulated_raw.clear()
                            pending_tail = ""
                            actions_tag_seen = False
                            grounding_sources.clear()
                            seen_urls.clear()
                            finish_reason = None
                            stream_usage_in = 0
                            stream_usage_out = 0
                            stream_usage_cached = 0
                        attempt_started_at = _time.monotonic()
                        payload = _build_gemini_payload(
                            request,
                            system_instruction,
                            include_web_search=model_web_search,
                            thinking_level=model_thinking_level,
                        )
                        try:
                            admit = getattr(gw, "admit_attempt", None)
                            if callable(admit):
                                await asyncio.to_thread(admit, model, "assistant_reasoning", background=False)
                            attempted_any_model = True
                            pass_attempted_models.add(model)
                            recorded_final_error = False
                            async with client.stream(
                                "POST",
                                url,
                                headers={
                                    "Content-Type": "application/json",
                                    "Accept": "text/event-stream",
                                    "x-goog-api-key": api_key,
                                },
                                json=payload,
                            ) as resp:
                                if resp.status_code >= 400:
                                    err_body = (await resp.aread()).decode("utf-8", errors="replace")
                                    err_clean = redact_sensitive_text(err_body, api_key)[:240]
                                    resp_headers = getattr(resp, "headers", None)
                                    raw_ra = resp_headers.get("retry-after") if hasattr(resp_headers, "get") else None
                                    retry_after_sec = parse_retry_after_header(raw_ra)
                                    classified_err = classify_http_error(
                                        resp.status_code,
                                        err_body,
                                        model=model,
                                        retry_after_sec=retry_after_sec,
                                        secret_to_redact=api_key,
                                    )
                                    logger.warning(
                                        "Gemini stream (%s, web_search=%s, thinking=%s) returned HTTP %s (%s): %s",
                                        model,
                                        model_web_search,
                                        model_thinking_level,
                                        resp.status_code,
                                        classified_err.kind.value,
                                        err_clean,
                                    )
                                    last_status_code = resp.status_code
                                    last_error_kind = classified_err.kind
                                    last_retry_after_sec = classified_err.retry_after_sec
                                    last_timed_out = False

                                    # If a model rejects thinkingConfig (HTTP 400), retry this same model without it.
                                    if resp.status_code == 400 and model_thinking_level is not None:
                                        model_thinking_level = None
                                        continue

                                    # If a model rejects google_search tool (HTTP 400/403) or hits search-grounding-specific
                                    # 429 quota, cool down search grounding and retry this same model ungrounded without
                                    # poisoning model circuit breakers.
                                    err_lower = (err_body or "").lower()
                                    is_grounding_429 = resp.status_code == 429 and any(
                                        marker in err_lower
                                        for marker in (
                                            "google_search",
                                            "search_grounding",
                                            "grounding_with_google_search",
                                            "grounding",
                                            "web_search",
                                        )
                                    )
                                    if model_web_search and (resp.status_code in (400, 403) or is_grounding_429):
                                        if is_grounding_429:
                                            _GOOGLE_SEARCH_COOLDOWN_UNTIL = _time.monotonic() + _GOOGLE_SEARCH_COOLDOWN_SEC
                                        model_web_search = False
                                        continue

                                    # On 429 / 404 / 5xx: record failure and advance to the next LLM in the fallback chain.
                                    if classified_err.kind == GatewayErrorKind.QUOTA_EXHAUSTED:
                                        pass_quota_hits += 1
                                    should_advance = idx + 1 < len(model_candidates) and resp.status_code in (
                                        400,
                                        403,
                                        404,
                                        429,
                                        500,
                                        502,
                                        503,
                                        504,
                                    )
                                    # Record QUOTA_EXHAUSTED immediately even on the final model of a pass
                                    # (including grounded passes) so its model cooldown opens promptly.
                                    should_record_now = (
                                        (should_advance and (not model_web_search or resp.status_code != 429 or classified_err.kind == GatewayErrorKind.QUOTA_EXHAUSTED))
                                        or classified_err.kind == GatewayErrorKind.QUOTA_EXHAUSTED
                                    )
                                    if should_record_now:
                                        try:
                                            gw.record_external_call(
                                                task="assistant_reasoning",
                                                model=model,
                                                latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                                                error_kind=classified_err.kind,
                                                retry_after_sec=classified_err.retry_after_sec,
                                            )
                                        except TypeError:
                                            gw.record_external_call(
                                                task="assistant_reasoning",
                                                model=model,
                                                latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                                                error_kind=classified_err.kind,
                                            )
                                        if not should_advance:
                                            recorded_final_error = True
                                    if should_advance:
                                        recorded_final_error = False
                                        yield ": keepalive\n\n"
                                        if resp.status_code not in (404, 429):
                                            await asyncio.sleep(min(0.3 * (2 ** backoff_index), 1.2))
                                            backoff_index += 1
                                        advance_to_next_model = True
                                        break

                                    break

                                async for line in resp.aiter_lines():
                                    if not line or not line.startswith("data:"):
                                        continue
                                    data_str = line[5:].strip()
                                    if not data_str or data_str == "[DONE]":
                                        continue
                                    try:
                                        chunk_json = json.loads(data_str)
                                    except Exception:
                                        continue

                                    u_meta = chunk_json.get("usageMetadata")
                                    if isinstance(u_meta, dict):
                                        stream_usage_in = int(u_meta.get("promptTokenCount") or stream_usage_in)
                                        out_cand = int(u_meta.get("candidatesTokenCount") or 0) + int(u_meta.get("thoughtsTokenCount") or 0)
                                        if out_cand > 0:
                                            stream_usage_out = out_cand
                                        stream_usage_cached = int(u_meta.get("cachedContentTokenCount") or stream_usage_cached)

                                    candidates = chunk_json.get("candidates") or []
                                    if not candidates or not isinstance(candidates[0], dict):
                                        continue
                                    cand = candidates[0]
                                    if cand.get("finishReason"):
                                        finish_reason = str(cand["finishReason"])

                                    grounding_meta = cand.get("groundingMetadata") or {}
                                    for chunk_src in grounding_meta.get("groundingChunks") or []:
                                        web = chunk_src.get("web") if isinstance(chunk_src, dict) else None
                                        if isinstance(web, dict):
                                            src_url = str(web.get("uri") or "").strip()
                                            src_title = str(web.get("title") or "").strip()
                                            if src_url.startswith("https://") and src_url not in seen_urls:
                                                seen_urls.add(src_url)
                                                grounding_sources.append({"title": src_title or src_url, "url": src_url})

                                    parts = ((cand.get("content") or {}).get("parts")) or []
                                    delta_text = "".join(
                                        str(p.get("text", ""))
                                        for p in parts
                                        if isinstance(p, dict) and p.get("text") and not p.get("thought")
                                    )
                                    if delta_text:
                                        accumulated_raw.append(delta_text)
                                        # Scan only the small unsent tail (O(1) per token instead of O(N^2) full-string join + regex)
                                        pending_tail = pending_tail + delta_text
                                        if not actions_tag_seen:
                                            open_match = _ACTIONS_OPEN_RE.search(pending_tail)
                                            if open_match:
                                                actions_tag_seen = True
                                                emit_part = pending_tail[:open_match.start()]
                                                pending_tail = ""
                                            else:
                                                safe_cut = len(pending_tail)
                                                last_bracket = pending_tail.rfind("[")
                                                if last_bracket >= 0:
                                                    tail_suffix = pending_tail[last_bracket:]
                                                    if len(tail_suffix) <= len("[actions]") and "[actions]".startswith(tail_suffix.lower()):
                                                        safe_cut = last_bracket
                                                emit_part = pending_tail[:safe_cut]
                                                pending_tail = pending_tail[safe_cut:]
                                            if emit_part:
                                                new_chunk = sanitize_assistant_display_text(
                                                    redact_sensitive_text(emit_part, api_key)
                                                )
                                                if new_chunk:
                                                    sent_display_len += len(new_chunk)
                                                    yield _format_sse_event("text_delta", {"chunk": new_chunk})

                                # Flush any trailing non-[ACTIONS] bracket prefix held back at EOF
                                if not actions_tag_seen and pending_tail:
                                    tail_chunk = sanitize_assistant_display_text(
                                        redact_sensitive_text(pending_tail, api_key)
                                    )
                                    pending_tail = ""
                                    if tail_chunk:
                                        sent_display_len += len(tail_chunk)
                                        yield _format_sse_event("text_delta", {"chunk": tail_chunk})

                                # Guard against empty completions (e.g., thinking exhausted tokens, blank candidate,
                                # or a truncated/invalid [ACTIONS] block with no complete validated action).
                                has_valid_action_output = False
                                if sent_display_len == 0 and actions_tag_seen and not is_casual_or_greeting_prompt(last_user_prompt):
                                    _, candidate_actions = extract_actions_and_display_text(
                                        redact_sensitive_text("".join(accumulated_raw), api_key)
                                    )
                                    has_valid_action_output = bool(candidate_actions)
                                if (
                                    sent_display_len == 0
                                    and not has_valid_action_output
                                    and finish_reason != "SAFETY"
                                    and idx + 1 < len(model_candidates)
                                ):
                                    logger.warning(
                                        "Gemini stream (%s) returned empty text/actions (finishReason=%s); falling back to next model",
                                        model,
                                        finish_reason,
                                    )
                                    gw.record_external_call(
                                        task="assistant_reasoning",
                                        model=model,
                                        latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                                        error_kind=GatewayErrorKind.SERVER_ERROR,
                                    )
                                    yield ": keepalive\n\n"
                                    advance_to_next_model = True
                                    break

                                if finish_reason == "MAX_TOKENS":
                                    logger.warning(
                                        "Gemini stream (%s) hit MAX_TOKENS after %d visible chars",
                                        model,
                                        sent_display_len,
                                    )

                                succeeded = True
                                break
                        except hx.TimeoutException:
                            last_timed_out = True
                            last_error_kind = GatewayErrorKind.TIMEOUT
                            last_status_code = None
                            last_retry_after_sec = None
                            recorded_final_error = True
                            gw.record_external_call(
                                task="assistant_reasoning",
                                model=model,
                                latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                                error_kind=GatewayErrorKind.TIMEOUT,
                            )
                            if sent_display_len == 0 and idx + 1 < len(model_candidates):
                                logger.warning("Gemini stream (%s) timed out; retrying fallback model", model)
                                yield ": keepalive\n\n"
                                await asyncio.sleep(min(0.3 * (2 ** backoff_index), 1.2))
                                backoff_index += 1
                                advance_to_next_model = True
                                break
                            if sent_display_len == 0 and pass_idx + 1 < len(search_passes):
                                logger.warning("Gemini grounded stream (%s) timed out; falling back to ungrounded pass", model)
                                yield ": keepalive\n\n"
                                break
                            raise
                        except hx.HTTPError as http_exc:
                            logger.warning("Gemini stream (%s) transport error: %s", model, http_exc)
                            last_error_kind = GatewayErrorKind.CONNECTION_ERROR
                            last_status_code = None
                            last_retry_after_sec = None
                            last_timed_out = False
                            recorded_final_error = True
                            gw.record_external_call(
                                task="assistant_reasoning",
                                model=model,
                                latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                                error_kind=GatewayErrorKind.CONNECTION_ERROR,
                            )
                            if sent_display_len == 0 and idx + 1 < len(model_candidates):
                                yield ": keepalive\n\n"
                                await asyncio.sleep(min(0.3 * (2 ** backoff_index), 1.2))
                                backoff_index += 1
                                advance_to_next_model = True
                                break
                            if sent_display_len == 0 and pass_idx + 1 < len(search_passes):
                                logger.warning("Gemini grounded stream (%s) transport error; falling back to ungrounded pass", model)
                                yield ": keepalive\n\n"
                                break
                            yield _format_sse_event(
                                "response_error",
                                {
                                    "code": "STREAM_INTERRUPTED",
                                    "message": "The response was interrupted before finishing. Please try again.",
                                    "retryable": True,
                                },
                            )
                            return

                    if advance_to_next_model:
                        idx += 1
                        continue
                    break

                if pass_attempted_models and pass_quota_hits >= len(pass_attempted_models):
                    all_models_quota_exhausted = True
                if succeeded or sent_display_len > 0 or project_quota_blocked or all_models_quota_exhausted:
                    break

        if not succeeded:
            if not attempted_any_model and not project_quota_blocked:
                yield _format_sse_event(
                    "response_error",
                    {
                        "code": "MODEL_COOLDOWN",
                        "message": "Laterbox Assistant is temporarily busy cooling down. Please try again in a moment.",
                        "retryable": True,
                    },
                )
            elif last_timed_out:
                yield _format_sse_event(
                    "response_error",
                    {
                        "code": "TIMEOUT",
                        "message": "The assistant took too long to respond. Please try again.",
                        "retryable": True,
                    },
                )
            else:
                is_quota_exhausted = bool(
                    project_quota_blocked
                    or all_models_quota_exhausted
                    or last_error_kind == GatewayErrorKind.QUOTA_EXHAUSTED
                )
                err_kind = last_error_kind or (
                    GatewayErrorKind.RATE_LIMITED
                    if last_status_code == 429
                    else (GatewayErrorKind.AUTH_FAILED if last_status_code in (401, 403) else GatewayErrorKind.SERVER_ERROR)
                )
                if not project_quota_blocked and not recorded_final_error:
                    try:
                        gw.record_external_call(
                            task="assistant_reasoning",
                            model=active_model_used,
                            latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                            error_kind=err_kind,
                            retry_after_sec=last_retry_after_sec,
                        )
                    except TypeError:
                        gw.record_external_call(
                            task="assistant_reasoning",
                            model=active_model_used,
                            latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                            error_kind=err_kind,
                        )
                if is_quota_exhausted:
                    err_payload: Dict[str, Any] = {
                        "code": "QUOTA_EXHAUSTED",
                        "message": "Laterbox Assistant has reached its current usage quota. Please try again later.",
                        "retryable": False,
                    }
                    if last_retry_after_sec is not None and last_retry_after_sec > 0:
                        whole = int(last_retry_after_sec)
                        err_payload["retryAfterSeconds"] = max(1, whole + (1 if last_retry_after_sec > whole else 0))
                    yield _format_sse_event("response_error", err_payload)
                else:
                    code = "UPSTREAM_RATE_LIMIT" if last_status_code == 429 else "UPSTREAM_ERROR"
                    msg = (
                        "Laterbox Assistant is busy right now. Please try again in a moment."
                        if last_status_code == 429
                        else "Unable to reach the assistant right now. Please try again."
                    )
                    yield _format_sse_event(
                        "response_error",
                        {
                            "code": code,
                            "message": msg,
                            "retryable": (last_status_code or 500) in (429, 500, 502, 503, 504),
                        },
                    )
            return

        full_text = redact_sensitive_text("".join(accumulated_raw), api_key)
        raw_display_text, parsed_actions = extract_actions_and_display_text(full_text)
        display_text = sanitize_assistant_display_text(raw_display_text).strip()
        if is_casual_or_greeting_prompt(last_user_prompt):
            parsed_actions = []

        if not display_text and finish_reason == "SAFETY":
            gw.record_external_call(
                task="assistant_reasoning",
                model=active_model_used,
                latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                error_kind=GatewayErrorKind.SAFETY_BLOCKED,
            )
            yield _format_sse_event(
                "response_error",
                {
                    "code": "SAFETY_BLOCKED",
                    "message": "That request couldn't be answered safely. Try rephrasing your question.",
                    "retryable": False,
                },
            )
            return

        if not display_text and not parsed_actions:
            gw.record_external_call(
                task="assistant_reasoning",
                model=active_model_used,
                latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
                error_kind=GatewayErrorKind.SERVER_ERROR,
            )
            yield _format_sse_event(
                "response_error",
                {
                    "code": "EMPTY_RESPONSE",
                    "message": "I couldn't complete a reply for that request. Please try again.",
                    "retryable": True,
                },
            )
            return

        gw.record_external_call(
            task="assistant_reasoning",
            model=active_model_used,
            latency_ms=int((_time.monotonic() - attempt_started_at) * 1000),
            input_tokens=stream_usage_in,
            output_tokens=stream_usage_out,
            cached_tokens=stream_usage_cached,
        )

        granted_upper = [c.strip().upper() for c in request.grantedCategories]
        for action in parsed_actions:
            category, requires_approval = classify_action_approval(action, granted_upper)
            yield _format_sse_event(
                "action_proposed",
                {
                    "action": action,
                    "category": category,
                    "requiresApproval": requires_approval,
                },
            )
            if requires_approval:
                yield _format_sse_event(
                    "approval_required",
                    {"action": action, "category": category},
                )

        # Assemble provenance-verified Sources: only include catalog titles that were actually
        # referenced in the response or proposed actions, plus verified web grounding sources.
        display_lower = (display_text or "").lower()
        action_title_ids = {
            str(a.get("titleId") or "").strip()
            for a in parsed_actions
            if isinstance(a, dict) and a.get("titleId")
        }
        verified_sources: List[Dict[str, Any]] = []
        seen_source_keys: set[str] = set()
        for src in catalog_sources:
            tid = str(src.get("titleId") or "").strip()
            tname = str(src.get("title") or "").strip()
            if not tid or not tname:
                continue
            tname_lower = tname.lower()
            if len(tname_lower) <= 4:
                title_mentioned = bool(re.search(rf"\b{re.escape(tname_lower)}\b", display_lower))
            else:
                title_mentioned = tname_lower in display_lower
            if tid in action_title_ids or title_mentioned:
                skey = f"title:{src.get('providerId')}:{tid}"
                if skey not in seen_source_keys:
                    seen_source_keys.add(skey)
                    verified_sources.append(src)
        for web in grounding_sources[:5]:
            url = str(web.get("url") or "").strip()
            if not url:
                continue
            skey = f"link:{url}"
            if skey not in seen_source_keys:
                seen_source_keys.add(skey)
                verified_sources.append({
                    "kind": "link",
                    "title": str(web.get("title") or url).strip(),
                    "url": url,
                })

        yield _format_sse_event(
            "response_complete",
            {
                "fullText": full_text,
                "displayText": display_text,
                "actions": parsed_actions,
                "webGrounded": len(grounding_sources) > 0,
                "groundingSources": grounding_sources[:5],
                "sources": verified_sources[:8],
            },
        )
    except _get_httpx().TimeoutException:
        yield _format_sse_event(
            "response_error",
            {
                "code": "TIMEOUT",
                "message": "The assistant took too long to respond. Please try again.",
                "retryable": True,
            },
        )
    except Exception as exc:
        logger.exception("Unexpected error during AI chat stream: %s", exc)
        yield _format_sse_event(
            "response_error",
            {
                "code": "INTERNAL_ERROR",
                "message": "Something went wrong while generating a reply.",
                "retryable": True,
            },
        )


class SummarizeThreadRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    conversationId: str = Field(min_length=1, max_length=128)
    existingSummary: str = Field(default="", max_length=2000)
    messages: List[ChatTurnInput] = Field(min_length=1, max_length=40)


def _extractive_fallback_summary(existing_summary: str, messages: List[ChatTurnInput]) -> str:
    snippets: List[str] = []
    if existing_summary.strip():
        snippets.append(existing_summary.strip()[:500])
    for m in messages[-8:]:
        role_label = "User" if m.role == "user" else "Assistant"
        line = re.sub(r"\s+", " ", (m.text or "").strip())[:160]
        if line:
            snippets.append(f"{role_label}: {line}")
    return "\n".join(snippets)[:1200]


async def summarize_conversation(
    request: SummarizeThreadRequest,
    scope_key: str = "anonymous",
) -> Dict[str, Any]:
    """Compress older conversation turns into a concise rolling summary via ModelGateway with local fallback."""
    fallback = _extractive_fallback_summary(request.existingSummary, request.messages)
    try:
        from gateway import get_model_gateway

        gw = get_model_gateway()
        gw_policy = await asyncio.to_thread(gw.get_policy)
        if gw_policy.globalPaused:
            return {"summary": fallback, "source": "fallback"}

        transcript_lines = []
        if request.existingSummary.strip():
            transcript_lines.append(f"Previous summary:\n{request.existingSummary.strip()[:800]}")
        transcript_lines.append("New turns to merge:")
        for m in request.messages[-24:]:
            speaker = "User" if m.role == "user" else "Assistant"
            transcript_lines.append(f"{speaker}: {(m.text or '').strip()[:600]}")

        system_prompt = (
            "Compress the conversation history into a concise, factual rolling memory (max 180 words). "
            "Preserve key topics, user preferences, mentioned movie/TV titles, saved links, decisions, and open questions. "
            "Write plain text bullet points only. No preamble."
        )
        from gateway.models import GatewayRequestOptions, TaskPriority

        res = await gw.generate_structured(
            options=GatewayRequestOptions(
                task="routine_extraction",
                priority=TaskPriority.CATALOGUE_BACKGROUND,
                enforceWallClockDeadline=True,
            ),
            contents=[{"role": "user", "parts": [{"text": "\n".join(transcript_lines)}]}],
            system_instruction=system_prompt,
            temperature=0.2,
            max_output_tokens=260,
        )
        text = (res.text or "").strip() if hasattr(res, "text") else ""
        if text:
            return {"summary": text[:1400], "source": "gateway"}
    except Exception as exc:
        logger.debug("Rolling thread summary fell back locally: %s", exc)
    return {"summary": fallback, "source": "fallback"}
