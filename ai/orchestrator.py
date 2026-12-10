"""Backend AI chat orchestrator with SSE streaming, Gemini Google Search grounding, capability awareness, and action handshake."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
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
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_ACTIONS_BLOCK_RE = re.compile(r"\[ACTIONS\]\s*(\[[\s\S]*?\])\s*\[/ACTIONS\]", re.IGNORECASE)
_ACTIONS_OPEN_RE = re.compile(r"\[ACTIONS\]", re.IGNORECASE)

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
    "DELETE_CONVERSATION": "CONVERSATION_MANAGEMENT",
    "DELETE_DOWNLOAD": "LIBRARY_MANAGEMENT",
}

ALWAYS_AUTO_ALLOWED_CATEGORIES: set[str] = set()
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


_RECENT_ACTION_RESULTS: Dict[str, List[Dict[str, str]]] = {}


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


def record_action_result(report: ActionResultReport) -> Dict[str, Any]:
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
    bucket = _RECENT_ACTION_RESULTS.setdefault(report.conversationId, [])
    if action_id:
        bucket[:] = [item for item in bucket if item.get("actionId") != action_id]
    bucket.append(entry)
    if len(bucket) > 10:
        del bucket[:-10]
    if len(_RECENT_ACTION_RESULTS) > 200:
        oldest_key = next(iter(_RECENT_ACTION_RESULTS))
        if oldest_key != report.conversationId:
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

    for entry in _RECENT_ACTION_RESULTS.get(conversation_id, []):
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


def redact_sensitive_text(text: str, api_key: Optional[str] = None) -> str:
    if not text:
        return ""
    cleaned = text
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    cleaned = re.sub(r"AIza[0-9A-Za-z_-]{20,}", "[REDACTED_KEY]", cleaned)
    return cleaned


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
        parsed = json.loads(match.group(1))
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict) and isinstance(entry.get("type"), str):
                    action_type = entry.get("type", "").strip().upper()
                    if action_type not in ACTION_CATEGORY_MAP:
                        continue
                    normalized_entry = dict(entry)
                    normalized_entry["type"] = action_type
                    actions.append(normalized_entry)
                    if len(actions) >= 4:
                        break
    except Exception:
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


def _fetch_catalog_context_with_sources(
    last_user_prompt: str,
    *,
    runtime_snapshot: Optional[capability_manifest.RuntimeCapabilitySnapshot] = None,
    remote_config: Optional[config_models.ConfigPayload] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Safely inspect active catalog items matching a media/action prompt and return (context_block, structured_sources)."""
    features = dict(remote_config.features) if remote_config and remote_config.features else {}
    maint = remote_config.maintenance if remote_config else None
    online_maintenance = bool(maint and maint.enabled and maint.mode in ("partial", "full"))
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

    lower = (last_user_prompt or "").lower()
    triggers = (
        "movie", "series", "show", "watch", "recommend", "film", "stream",
        "catalog", "similar", "play", "download", "open", "episode", "season",
        "watchlist", "watching", "stopped", "stop", "resume", "continue",
        "latest", "cast", "about", "[attached titles]"
    )
    if not any(t in lower for t in triggers):
        return "", []

    # Strip structured footer lines and conversational wrappers when extracting search query
    query_source = lower.split("[attached titles]")[0].split("[referenced saved links]")[0]
    query_source = re.sub(r"\bseason\s+\d+\b", " ", query_source)
    query_source = re.sub(r"\bepisode\s+\d+\b", " ", query_source)
    query_source = re.sub(r"\bs\d+e\d+\b", " ", query_source)
    stop = {
        "movie", "movies", "series", "shows", "show", "watch", "watching",
        "recommend", "something", "about", "laterbox", "with", "like", "good",
        "best", "find", "play", "open", "download", "please", "want", "from",
        "this", "that", "watchlist", "episode", "episodes", "season", "seasons",
        "details", "should", "tell", "where", "did", "stop", "stopped", "resume",
        "continue", "latest", "newest", "last", "first", "can", "you", "for",
        "me", "my", "on", "in", "of", "to", "a", "an", "is", "are", "was", "were"
    }
    raw_tokens = [tok for tok in re.split(r"[^a-z0-9]+", query_source) if tok]
    filtered_tokens = [tok for tok in raw_tokens if tok not in stop and len(tok) >= 2]
    if not filtered_tokens:
        return "", []
    tokens = filtered_tokens[:5]
    query = " ".join(tokens)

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

    tasks = []
    if moviebox_on:
        tasks.append(("mb", _fetch_moviebox))
    if ia_on:
        tasks.append(("ia", _fetch_ia))

    if tasks:
        results_by_key: Dict[str, List[Dict[str, Any]]] = {}
        with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
            futs = {pool.submit(fn): key for key, fn in tasks}
            try:
                for fut in as_completed(futs, timeout=2.8):
                    key = futs[fut]
                    try:
                        _, res_sources = fut.result()
                        results_by_key[key] = res_sources
                    except Exception:
                        results_by_key[key] = []
            except Exception:
                pass
        mb_sources = results_by_key.get("mb", [])
        ia_sources = results_by_key.get("ia", [])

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

    header = f'Active MovieBox Catalogue Search Snapshot for "{query}"'
    if confidence_tag:
        header = f"{header} {confidence_tag}"
    lines = [f"{header} (use ONLY these exact providerId and titleId values for in-app actions):"]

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
) -> Dict[str, Any]:
    contents = [
        {"role": turn.role, "parts": [{"text": turn.text}]}
        for turn in request.messages[-16:]
    ]
    payload: Dict[str, Any] = {
        "system_instruction": {"parts": [{"text": system_instruction}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.65,
            "maxOutputTokens": 1280,
        },
    }
    use_search = request.enableWebSearch if include_web_search is None else include_web_search
    if use_search:
        payload["tools"] = [{"google_search": {}}]
    return payload


async def stream_chat_events(request: ChatStreamRequest) -> AsyncIterator[str]:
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
    )
    recent_action_context = get_recent_action_context(
        request.conversationId,
        client_receipts=request.recentActionResults,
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

    system_instruction = voice_policy.build_system_prompt(
        effective_capabilities_block=cap_eval["summaryBlock"],
        runtime_context_block=combined_runtime_context,
        action_spec_block=request.actionSpecBlock,
        external_search_enabled=request.enableWebSearch,
    )

    from gateway import GatewayErrorKind, get_model_gateway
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
    disabled_models = set(gw_policy.disabledModels or [])
    if route_cfg is not None:
        base_candidates = [route_cfg.primaryModel, *route_cfg.fallbackModels]
    else:
        base_candidates = get_gemini_chat_model_candidates()
    model_candidates = [m for m in base_candidates if m and m not in disabled_models and not gw._is_circuit_open(m)]
    if not model_candidates:
        model_candidates = [m for m in base_candidates if m and m not in disabled_models] or get_gemini_chat_model_candidates()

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

    use_web_search = bool(request.enableWebSearch)
    backoff_index = 0
    last_status_code: Optional[int] = None
    last_timed_out = False
    succeeded = False

    try:
        hx = _get_httpx()
        timeout = hx.Timeout(connect=15.0, read=45.0, write=15.0, pool=10.0)
        async with hx.AsyncClient(timeout=timeout) as client:
            idx = 0
            while idx < len(model_candidates):
                model = model_candidates[idx]
                active_model_used = model
                url = f"{GEMINI_API_BASE}/{model}:streamGenerateContent?alt=sse"
                payload = _build_gemini_payload(
                    request,
                    system_instruction,
                    include_web_search=use_web_search,
                )
                try:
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
                            logger.warning(
                                "Gemini stream (%s, web_search=%s) returned HTTP %s: %s",
                                model,
                                use_web_search,
                                resp.status_code,
                                err_clean,
                            )
                            last_status_code = resp.status_code
                            last_timed_out = False

                            if use_web_search and resp.status_code in (400, 403, 429):
                                use_web_search = False
                                continue

                            if idx + 1 < len(model_candidates) and resp.status_code in (
                                404,
                                429,
                                500,
                                502,
                                503,
                                504,
                            ):
                                if resp.status_code != 404:
                                    await asyncio.sleep(min(0.4 * (2 ** backoff_index), 1.6))
                                    backoff_index += 1
                                idx += 1
                                continue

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
                                if isinstance(p, dict) and p.get("text")
                            )
                            if delta_text:
                                accumulated_raw.append(delta_text)
                                # Scan only the small unsent tail (O(1) per token instead of O(N^2) full-string join + regex)
                                pending_tail = (pending_tail + delta_text) if "pending_tail" in locals() else delta_text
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
                                        sent_display_len += len(emit_part)
                                        new_chunk = redact_sensitive_text(emit_part, api_key)
                                        if new_chunk:
                                            yield _format_sse_event("text_delta", {"chunk": new_chunk})

                        succeeded = True
                        break
                except hx.TimeoutException:
                    last_timed_out = True
                    gw.record_external_call(
                        task="assistant_reasoning",
                        model=model,
                        latency_ms=int((_time.monotonic() - stream_started_at) * 1000),
                        error_kind=GatewayErrorKind.TIMEOUT,
                    )
                    if sent_display_len == 0 and idx + 1 < len(model_candidates):
                        logger.warning("Gemini stream (%s) timed out; retrying fallback model", model)
                        await asyncio.sleep(min(0.4 * (2 ** backoff_index), 1.6))
                        backoff_index += 1
                        idx += 1
                        continue
                    raise

        if not succeeded:
            if last_timed_out:
                yield _format_sse_event(
                    "response_error",
                    {
                        "code": "TIMEOUT",
                        "message": "The assistant took too long to respond. Please try again.",
                        "retryable": True,
                    },
                )
            else:
                err_kind = (
                    GatewayErrorKind.RATE_LIMITED
                    if last_status_code == 429
                    else (GatewayErrorKind.AUTH_FAILED if last_status_code in (401, 403) else GatewayErrorKind.SERVER_ERROR)
                )
                gw.record_external_call(
                    task="assistant_reasoning",
                    model=active_model_used,
                    latency_ms=int((_time.monotonic() - stream_started_at) * 1000),
                    error_kind=err_kind,
                )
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

        gw.record_external_call(
            task="assistant_reasoning",
            model=active_model_used,
            latency_ms=int((_time.monotonic() - stream_started_at) * 1000),
            input_tokens=stream_usage_in,
            output_tokens=stream_usage_out,
            cached_tokens=stream_usage_cached,
        )

        full_text = redact_sensitive_text("".join(accumulated_raw), api_key)
        display_text, parsed_actions = extract_actions_and_display_text(full_text)
        if is_casual_or_greeting_prompt(last_user_prompt):
            parsed_actions = []

        if not display_text and finish_reason == "SAFETY":
            yield _format_sse_event(
                "response_error",
                {
                    "code": "SAFETY_BLOCKED",
                    "message": "That request couldn't be answered safely. Try rephrasing your question.",
                    "retryable": False,
                },
            )
            return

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
            if tid in action_title_ids or tname.lower() in display_lower:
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
