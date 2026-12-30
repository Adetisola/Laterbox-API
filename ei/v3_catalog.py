"""Canonical unified catalog understanding & vector index for Laterbox EI 3.0."""

from __future__ import annotations

import hashlib
import logging
import math
import operator
import os
from datetime import datetime, timezone

from runtime_env import env_flag
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, TypeVar

from ei.v3_models import (
    CatalogRecordV3,
    ProviderPresenceV3,
    SeasonSummaryV3,
    UserUnderstandingProfileV3,
)
from ei.v3_regional import (
    extract_regional_and_track_metadata,
    recommendation_origin_bucket,
    recommendation_origin_preference,
)
from ei.v3_repository import CatalogIndexEntry, get_ei_v3_repository
from gateway import GatewayRequestOptions, get_model_gateway

logger = logging.getLogger("moviebox.ei.v3_catalog")

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_FRANCHISE_SUFFIX_RE = re.compile(
    r"(?:\s*[:\-–]\s*.+$|\s+(?:part|chapter|vol|volume|episode)\s+[ivxlcdm0-9]+$|\s+(?:ii|iii|iv|v|vi|vii|viii|\d+)$)",
    re.IGNORECASE,
)
_CAM_QUALITY_TITLE_RE = re.compile(
    r"(?:\[\s*(?:cam|hdcam|camrip|ts|hdts|telesync|telecine|tc|workprint)\s*\]"
    r"|\(\s*(?:cam|hdcam|camrip|ts|hdts|telesync|telecine|tc|workprint)\s*\)"
    r"|\b(?:hdcam|camrip|hdts|telesync|telecine|workprint)\b)",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
UNAVAILABLE_EMPTY_STREAM_RETRY_TTL_MS = 86_400_000  # 24h auto-retry for empty_streams / empty_probe
_RETRYABLE_EMPTY_FAILURE_CATEGORIES = frozenset({"empty_streams", "empty_probe", "no_streams"})


def is_cam_or_low_quality_title(title: str) -> bool:
    return bool(title and _CAM_QUALITY_TITLE_RE.search(title))


def is_unreleased_release_date(
    release_date: str = "",
    release_year: Optional[int] = None,
    *,
    today_iso: Optional[str] = None,
) -> bool:
    """Returns True when a title has a strictly future release date/year."""
    today = today_iso or datetime.now(timezone.utc).date().isoformat()
    clean_date = (release_date or "").strip()
    m = _ISO_DATE_RE.match(clean_date)
    if m:
        parsed_iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        return parsed_iso > today
    if release_year is not None:
        try:
            current_year = int(today[:4])
            if int(release_year) > current_year:
                return True
        except (TypeError, ValueError):
            pass
    return False


def is_provider_unavailable_retry_expired(
    *,
    stream_status: str,
    last_failure_category: str,
    stream_verified_at_ms: int,
    now_ms: Optional[int] = None,
) -> bool:
    """True when an empty-stream UNAVAILABLE entry has aged past the 24h recovery TTL."""
    if stream_status != "UNAVAILABLE":
        return False
    if (last_failure_category or "").strip().lower() not in _RETRYABLE_EMPTY_FAILURE_CATEGORIES:
        return False
    if stream_verified_at_ms <= 0:
        return False
    ref_now = now_ms if now_ms is not None else int(time.time() * 1000)
    return (ref_now - stream_verified_at_ms) >= UNAVAILABLE_EMPTY_STREAM_RETRY_TTL_MS

# Deterministic theme & narrative characteristic keyword extractors (work without Gemini)
_THEME_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Revenge", ("revenge", "vengeance", "retribution", "payback", "avenge")),
    ("Survival", ("survive", "survival", "stranded", "wilderness", "apocalypse", "outlast")),
    ("Heist", ("heist", "robbery", "vault", "caper", "con artist", "steal")),
    ("Conspiracy", ("conspiracy", "cover-up", "corruption", "espionage", "whistleblower", "syndicate")),
    ("Coming of Age", ("coming of age", "teenage", "high school", "growing up", "adolescence")),
    ("Found Family", ("found family", "unlikely bond", "outcasts", "misfits")),
    ("Psychological", ("psychological", "paranoia", "obsession", "amnesia", "delusion", "mind games")),
    ("Time & Alternate Reality", ("time travel", "time loop", "multiverse", "parallel universe", "timeline")),
    ("Cyberpunk & AI", ("artificial intelligence", "cyberpunk", "hacker", "android", "virtual reality", "robot")),
    ("Supernatural", ("ghost", "haunted", "demon", "curse", "supernatural", "occult", "witch")),
    ("Crime & Underworld", ("cartel", "mafia", "gangster", "detective", "serial killer", "forensic", "murder")),
    ("Space & Exploration", ("astronaut", "spacecraft", "galaxy", "alien", "interstellar", "colony", "orbit")),
    ("Historical & Period", ("kingdom", "empire", "dynasty", "medieval", "world war", "19th century")),
    ("Music & Performance", ("musician", "band", "concert", "singer", "orchestra", "dancer")),
)

_NARRATIVE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Slow Burn", ("slow burn", "slow-burn", "atmospheric", "methodical", "character study")),
    ("Fast Paced", ("relentless", "high-stakes", "race against time", "non-stop", "chase", "explosive")),
    ("Twist Driven", ("plot twist", "deception", "double cross", "mystery", "secret")),
    ("Anthology", ("anthology", "standalone episodes", "different stories")),
    ("Dark & Gritty", ("gritty", "bleak", "brutal", "noir", "dark comedy", "underbelly")),
    ("Heartwarming", ("heartwarming", "uplifting", "redemption", "feel-good", "inspiring")),
    ("Ensemble Cast", ("ensemble", "intertwined", "multiple perspectives")),
    ("Investigative", ("investigation", "uncover", "clues", "cold case", "journalist")),
)


def _norm_title(title: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() else " " for ch in (title or "")).split())


def _safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    try:
        text = str(val).strip()
        if not text:
            return None
        return int(float(text))
    except (ValueError, TypeError):
        return None


def catalog_rating_count(raw: Dict[str, Any]) -> Optional[int]:
    for key in ("imdbRatingCount", "imdb_rating_count", "rating_count", "ratingCount"):
        value = raw.get(key)
        if isinstance(value, bool):
            continue
        text = str(value or "").replace(",", "").strip()
        if text.isdecimal():
            try:
                return int(text)
            except ValueError:
                continue
        if value == 0:
            return 0
    return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError):
        return None


def _extract_year(raw_date: Any, explicit_year: Any = None) -> Optional[int]:
    yr = _safe_int(explicit_year)
    if yr is not None and 1880 <= yr <= 2100:
        return yr
    text = str(raw_date or "").strip()
    m = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", text)
    if m:
        parsed = int(m.group(1))
        if 1880 <= parsed <= 2100:
            return parsed
    return None


def _normalize_content_type(raw_fmt: Any, subject_type: Any = None) -> str:
    st = _safe_int(subject_type)
    if st == 2:
        return "series"
    if st == 1:
        return "movie"
    txt = str(raw_fmt or "").strip().lower()
    if txt in ("2", "tv", "tv_series", "tv-series", "series", "show", "drama", "anime_series"):
        return "series"
    return "movie"


def _derive_franchise_stem(title: str, explicit_franchise: str = "") -> str:
    if explicit_franchise.strip():
        return _norm_title(explicit_franchise)[:96]
    cleaned = (title or "").strip()
    if not cleaned:
        return ""
    stripped = _FRANCHISE_SUFFIX_RE.sub("", cleaned).strip()
    norm_full = _norm_title(cleaned)
    norm_stripped = _norm_title(stripped)
    if norm_stripped and norm_stripped != norm_full and len(norm_stripped) >= 3:
        return norm_stripped[:96]
    return ""


def _clean_str_list(raw: Any, *, max_items: int = 24, item_max_len: int = 96) -> List[str]:
    if raw is None:
        return []
    items: List[str] = []
    if isinstance(raw, str):
        parts = [p.strip() for p in re.split(r"[,|;/]", raw) if p.strip()]
    elif isinstance(raw, (list, tuple, set)):
        parts = []
        for entry in raw:
            if isinstance(entry, str):
                s = entry.strip()
                if s:
                    parts.append(s)
            elif isinstance(entry, dict):
                name = str(entry.get("name") or entry.get("title") or entry.get("label") or "").strip()
                if name:
                    parts.append(name)
    else:
        return []

    seen: Set[str] = set()
    for p in parts:
        clipped = p[:item_max_len].strip()
        if not clipped:
            continue
        low = clipped.lower()
        if low in seen:
            continue
        seen.add(low)
        items.append(clipped)
        if len(items) >= max_items:
            break
    return items


def _extract_image_url(val: Any) -> str:
    if isinstance(val, str):
        s = val.strip()
        return s[:500] if s.startswith(("http://", "https://", "/")) else ""
    if isinstance(val, dict):
        for k in ("url", "src", "image", "cover", "poster"):
            u = val.get(k)
            if isinstance(u, str) and u.strip():
                return u.strip()[:500]
    return ""


def _extract_staff_roles(raw: Dict[str, Any]) -> Tuple[List[str], List[str], List[str], List[str]]:
    cast: List[str] = []
    directors: List[str] = []
    creators: List[str] = []
    writers: List[str] = []

    cast.extend(_clean_str_list(raw.get("cast"), max_items=16))
    directors.extend(_clean_str_list(raw.get("directors") or raw.get("director"), max_items=8))
    creators.extend(_clean_str_list(raw.get("creators") or raw.get("creator"), max_items=8))
    writers.extend(_clean_str_list(raw.get("writers") or raw.get("writer"), max_items=8))

    for list_key in ("stars", "staffList", "staff", "credits", "crew"):
        entries = raw.get(list_key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if isinstance(entry, str):
                if entry.strip() and entry.strip() not in cast and len(cast) < 16:
                    cast.append(entry.strip()[:96])
                continue
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("staffName") or "").strip()[:96]
            if not name:
                continue
            role = str(
                entry.get("role")
                or entry.get("job")
                or entry.get("department")
                or entry.get("position")
                or entry.get("character")
                or ""
            ).lower()
            staff_type = _safe_int(entry.get("staffType"))
            if "director" in role or staff_type == 2:
                if name not in directors and len(directors) < 8:
                    directors.append(name)
            elif "creator" in role or "showrunner" in role:
                if name not in creators and len(creators) < 8:
                    creators.append(name)
            elif "writer" in role or "screenplay" in role or "script" in role:
                if name not in writers and len(writers) < 8:
                    writers.append(name)
            else:
                if name not in cast and len(cast) < 16:
                    cast.append(name)

    return cast[:16], directors[:8], creators[:8], writers[:8]


def _extract_seasons(raw: Dict[str, Any]) -> Tuple[List[SeasonSummaryV3], Optional[int]]:
    raw_seasons = raw.get("seasons") or raw.get("seasonList")
    if not isinstance(raw_seasons, list):
        res_block = raw.get("resource")
        if isinstance(res_block, dict) and isinstance(res_block.get("seasons"), list):
            raw_seasons = res_block.get("seasons")
    if not isinstance(raw_seasons, list) or not raw_seasons:
        ep_count = _safe_int(raw.get("episodeCount") or raw.get("episode_count"))
        return [], ep_count if (ep_count is not None and ep_count >= 0) else None

    out: List[SeasonSummaryV3] = []
    seen_se: Set[int] = set()
    total_eps = 0
    for s in raw_seasons:
        if not isinstance(s, dict):
            continue
        se_num = _safe_int(s.get("seasonNumber") or s.get("season") or s.get("se"))
        if se_num is None or se_num < 1 or se_num in seen_se:
            continue
        seen_se.add(se_num)
        raw_all_ep = s.get("allEpisodes") or s.get("all_ep") or s.get("allEp") or []
        all_eps: List[int] = []
        if isinstance(raw_all_ep, list):
            for ep in raw_all_ep:
                ep_i = _safe_int(ep)
                if ep_i is not None and ep_i > 0:
                    all_eps.append(ep_i)
        elif isinstance(raw_all_ep, str):
            for part in raw_all_ep.split(","):
                ep_i = _safe_int(part)
                if ep_i is not None and ep_i > 0:
                    all_eps.append(ep_i)
        ep_cnt = _safe_int(s.get("episodeCount") or s.get("episode_count") or s.get("maxEp"))
        if ep_cnt is None or ep_cnt <= 0:
            ep_cnt = len(all_eps)
        total_eps += max(0, ep_cnt)
        out.append(
            SeasonSummaryV3(
                seasonNumber=se_num,
                episodeCount=max(0, ep_cnt),
                allEpisodes=sorted(set(all_eps))[:2000],
            )
        )
    out.sort(key=lambda x: x.seasonNumber)
    explicit_total = _safe_int(raw.get("episodeCount") or raw.get("episode_count"))
    return out[:100], explicit_total if explicit_total is not None else (total_eps if out else None)


def _extract_deterministic_themes_and_narrative(
    *,
    title: str,
    synopsis: str,
    genres: Sequence[str],
    content_type: str,
) -> Tuple[List[str], List[str]]:
    text = f"{title} {synopsis} {' '.join(genres)}".lower()
    themes: List[str] = []
    narratives: List[str] = []
    for label, cues in _THEME_PATTERNS:
        if any(cue in text for cue in cues):
            themes.append(label)
    for label, cues in _NARRATIVE_PATTERNS:
        if any(cue in text for cue in cues):
            narratives.append(label)
    if content_type == "series" and "Serialized" not in narratives and "Anthology" not in narratives:
        narratives.append("Serialized")
    elif content_type == "movie" and "Feature Film" not in narratives:
        narratives.append("Feature Film")
    return themes[:12], narratives[:12]


def _compute_metadata_version(
    *,
    title: str,
    synopsis: str,
    genres: Sequence[str],
    themes: Sequence[str],
    narrative_characteristics: Sequence[str],
    keywords: Sequence[str],
    cast: Sequence[str],
    directors: Sequence[str],
    creators: Sequence[str],
    content_type: str,
    release_year: Optional[int],
    country: str,
    language: str,
    imdb_rating: Optional[float],
    episode_count: Optional[int],
    original_language_code: str = "",
    production_countries: Sequence[str] = (),
    cinema_industry_clusters: Sequence[str] = (),
    audio_languages: Sequence[str] = (),
    subtitle_languages: Sequence[str] = (),
) -> str:
    payload = "|".join(
        [
            title.strip().lower(),
            synopsis.strip()[:500].lower(),
            ",".join(sorted(g.lower() for g in genres)),
            ",".join(sorted(t.lower() for t in themes)),
            ",".join(sorted(n.lower() for n in narrative_characteristics)),
            ",".join(sorted(k.lower() for k in keywords)),
            ",".join(sorted(c.lower() for c in cast[:8])),
            ",".join(sorted(d.lower() for d in directors)),
            ",".join(sorted(cr.lower() for cr in creators)),
            content_type,
            str(release_year or ""),
            country.strip().lower(),
            language.strip().lower(),
            f"{imdb_rating:.1f}" if imdb_rating is not None else "",
            str(episode_count or ""),
            original_language_code.strip().lower(),
            ",".join(sorted(c.upper() for c in production_countries)),
            ",".join(sorted(i.upper() for i in cinema_industry_clusters)),
            ",".join(sorted(a.lower() for a in audio_languages)),
            ",".join(sorted(s.lower() for s in subtitle_languages)),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def compute_canonical_id(
    *,
    imdb_id: str = "",
    tmdb_id: str = "",
    title: str = "",
    content_type: str = "movie",
    release_year: Optional[int] = None,
    provider_id: str = "moviebox",
    provider_item_id: str = "",
) -> str:
    """Computes a stable, provider-independent canonical ID without unsafely colliding remakes."""
    clean_imdb = re.sub(r"[^a-z0-9]", "", (imdb_id or "").strip().lower())
    if clean_imdb:
        if clean_imdb.isdigit():
            clean_imdb = f"tt{clean_imdb}"
        return f"imdb:{clean_imdb}"[:160]

    clean_tmdb = re.sub(r"[^0-9]", "", (tmdb_id or "").strip())
    if clean_tmdb:
        return f"tmdb:{clean_tmdb}"[:160]

    norm_t = _norm_title(title)
    ctype = _normalize_content_type(content_type)
    if norm_t and release_year is not None and 1880 <= release_year <= 2100:
        return f"title:{ctype}:{norm_t[:100]}:{release_year}"[:160]

    clean_pid = (provider_id or "moviebox").strip().lower()
    clean_item = (provider_item_id or "").strip()
    if clean_item:
        return f"{clean_pid}:{clean_item}"[:160]
    return ""


def normalize_subject_to_catalog_record(
    raw: Dict[str, Any],
    *,
    popularity_hint: float = 0.0,
    provider_id: str = "moviebox",
    is_detail_payload: bool = False,
    default_country: Optional[str] = None,
) -> Optional[CatalogRecordV3]:
    """Normalizes MovieBox (upstream or projected) dict into a canonical CatalogRecordV3."""
    if not isinstance(raw, dict):
        return None
    if raw.get("error") or (raw.get("detail") and not raw.get("title") and not raw.get("name")):
        return None

    item_id = str(
        raw.get("providerItemId")
        or raw.get("subjectId")
        or raw.get("subject_id")
        or raw.get("titleId")
        or raw.get("id")
        or ""
    ).strip()
    title = str(raw.get("title") or raw.get("name") or raw.get("subjectName") or "").strip()
    if not item_id or not title:
        return None

    pid = str(raw.get("providerId") or provider_id or "moviebox").strip().lower()
    media_key = str(raw.get("mediaKey") or f"{pid}:{item_id}").strip()[:160]

    imdb_id = str(raw.get("imdbId") or raw.get("imdb_id") or "").strip()[:32]
    tmdb_id = str(raw.get("tmdbId") or raw.get("tmdb_id") or "").strip()[:32]
    release_date = str(raw.get("releaseDate") or raw.get("release_date") or "").strip()[:32]
    release_year = _extract_year(release_date, raw.get("releaseYear") or raw.get("year"))
    content_type = _normalize_content_type(
        raw.get("contentType") or raw.get("format") or raw.get("type"),
        raw.get("subjectType") if raw.get("subjectType") is not None else raw.get("subject_type"),
    )

    canonical_id = str(raw.get("canonicalId") or "").strip()
    if not canonical_id:
        canonical_id = compute_canonical_id(
            imdb_id=imdb_id,
            tmdb_id=tmdb_id,
            title=title,
            content_type=content_type,
            release_year=release_year,
            provider_id=pid,
            provider_item_id=item_id,
        )
    if not canonical_id:
        return None

    original_title = str(raw.get("originalTitle") or raw.get("original_title") or "").strip()[:240]
    alt_titles = _clean_str_list(
        raw.get("alternativeTitles") or raw.get("altTitles") or raw.get("aka"),
        max_items=16,
        item_max_len=160,
    )
    if original_title and original_title.lower() != title.lower() and original_title not in alt_titles:
        alt_titles.insert(0, original_title[:160])

    synopsis = str(
        raw.get("synopsis")
        or raw.get("description")
        or raw.get("plot")
        or raw.get("intro")
        or raw.get("summary")
        or ""
    ).strip()[:2000]
    genres = _clean_str_list(raw.get("genres") or raw.get("genre"), max_items=16, item_max_len=48)
    keywords = _clean_str_list(raw.get("keywords") or raw.get("tags"), max_items=24, item_max_len=48)

    cast, directors, creators, writers = _extract_staff_roles(raw)
    seasons, episode_count = _extract_seasons(raw)
    if content_type == "movie" and seasons:
        content_type = "series"

    det_themes, det_narr = _extract_deterministic_themes_and_narrative(
        title=title,
        synopsis=synopsis,
        genres=genres,
        content_type=content_type,
    )
    themes = _clean_str_list(raw.get("themes"), max_items=16, item_max_len=48) or det_themes
    narratives = (
        _clean_str_list(raw.get("narrativeCharacteristics"), max_items=16, item_max_len=48) or det_narr
    )

    detail_path = str(raw.get("detailPath") or raw.get("detail_path") or "").strip()[:256]
    dubs_clean: List[Dict[str, str]] = []
    if isinstance(raw.get("dubs"), list):
        for d in raw["dubs"][:16]:
            if not isinstance(d, dict):
                continue
            dsid = str(d.get("subject_id") or d.get("subjectId") or "").strip()
            if not dsid:
                continue
            dubs_clean.append(
                {
                    "subjectId": dsid[:64],
                    "lang": str(d.get("lang_name") or d.get("lanName") or d.get("language") or "")[:48],
                    "detailPath": str(d.get("detail_path") or d.get("detailPath") or "")[:200],
                }
            )

    raw_subs: List[str] = []
    subs_input = raw.get("subtitleLanguages") or raw.get("subtitles") or raw.get("captions")
    if isinstance(subs_input, list):
        for s_item in subs_input[:16]:
            if isinstance(s_item, str) and s_item.strip():
                raw_subs.append(s_item.strip())
            elif isinstance(s_item, dict):
                val = s_item.get("lanName") or s_item.get("lang_name") or s_item.get("language") or s_item.get("lan")
                if isinstance(val, str) and val.strip():
                    raw_subs.append(val.strip())
    elif isinstance(subs_input, str) and subs_input.strip():
        raw_subs.append(subs_input.strip())

    regional_meta = extract_regional_and_track_metadata(
        raw,
        content_type=content_type,
        title=title,
        synopsis=synopsis,
        genres=genres,
        keywords=keywords,
        dubs=dubs_clean,
        subtitles=raw_subs,
        default_country=default_country,
    )
    country = str(regional_meta.get("legacyCountry") or "")[:64]
    language = str(regional_meta.get("legacyLanguage") or "")[:48]
    orig_lang_code = str(regional_meta.get("originalLanguageCode") or "")
    orig_lang_name = str(regional_meta.get("originalLanguageName") or "")
    audio_languages = list(regional_meta.get("audioLanguages") or [])
    subtitle_languages = list(regional_meta.get("subtitleLanguages") or [])
    production_countries = list(regional_meta.get("productionCountries") or [])
    cinema_clusters = list(regional_meta.get("cinemaIndustryClusters") or [])
    regional_conf = float(regional_meta.get("regionalOriginConfidence") or 0.0)
    regional_sources = list(regional_meta.get("regionalOriginSources") or [])

    runtime_min = _safe_int(raw.get("runtimeMinutes") or raw.get("runtime_minutes"))
    if runtime_min is None:
        dur_sec = _safe_int(raw.get("duration") or raw.get("duration_sec"))
        if dur_sec is not None and dur_sec > 0:
            runtime_min = max(1, round(dur_sec / 60.0)) if dur_sec > 180 else dur_sec
    if runtime_min is not None and (runtime_min < 0 or runtime_min > 2000):
        runtime_min = None

    imdb_rating = _safe_float(
        raw.get("imdbRating")
        if raw.get("imdbRating") is not None
        else (
            raw.get("imdb_rating")
            if raw.get("imdb_rating") is not None
            else (raw.get("imdbRatingValue") if raw.get("imdbRatingValue") is not None else raw.get("rating"))
        )
    )
    if imdb_rating is not None and (imdb_rating < 0.0 or imdb_rating > 10.0):
        imdb_rating = None

    pop_raw = _safe_float(raw.get("popularityScore") or raw.get("popularity") or raw.get("heat") or raw.get("hotScore") or raw.get("score"))
    popularity = max(0.0, float(pop_raw if pop_raw is not None else popularity_hint))

    def _coerce_dim(value: Any) -> Optional[int]:
        if isinstance(value, bool):
            return None
        try:
            num = int(float(value))
            return num if num > 0 else None
        except (TypeError, ValueError):
            return None

    def _img_dims(payload: Any, explicit_w: Any = None, explicit_h: Any = None) -> tuple[Optional[int], Optional[int]]:
        ew, eh = _coerce_dim(explicit_w), _coerce_dim(explicit_h)
        if ew and eh:
            return ew, eh
        if isinstance(payload, list):
            for entry in payload:
                w, h = _img_dims(entry)
                if w and h:
                    return w, h
            return ew, eh
        if isinstance(payload, dict):
            w = _coerce_dim(payload.get("width") or payload.get("w"))
            h = _coerce_dim(payload.get("height") or payload.get("h"))
            if w and h:
                return w, h
        return ew, eh

    poster_url = (
        _extract_image_url(raw.get("posterUrl"))
        or _extract_image_url(raw.get("cover"))
        or _extract_image_url(raw.get("poster"))
    )
    backdrop_url = (
        _extract_image_url(raw.get("backdropUrl"))
        or _extract_image_url(raw.get("stills"))
        or _extract_image_url(raw.get("banner"))
    )
    pw, ph = _img_dims(
        raw.get("cover") or raw.get("poster") or raw.get("posterUrl"),
        raw.get("posterWidth"),
        raw.get("posterHeight"),
    )
    bw, bh = _img_dims(
        raw.get("stills") or raw.get("banner") or raw.get("backdropUrl"),
        raw.get("backdropWidth"),
        raw.get("backdropHeight"),
    )
    artwork_refs: Dict[str, str] = {}
    if poster_url:
        artwork_refs["poster"] = poster_url
    if backdrop_url:
        artwork_refs["backdrop"] = backdrop_url

    related_keys: List[str] = []
    for rk in _clean_str_list(raw.get("relatedKeys"), max_items=16, item_max_len=128):
        related_keys.append(rk if ":" in rk else f"{pid}:{rk}")
    if isinstance(raw.get("related"), list):
        for rel in raw["related"][:16]:
            if isinstance(rel, dict):
                rid = str(rel.get("subjectId") or rel.get("subject_id") or rel.get("id") or "").strip()
                if rid:
                    key = f"{pid}:{rid}"
                    if key not in related_keys:
                        related_keys.append(key)

    has_rich_detail = bool(synopsis) and (
        bool(cast or directors or creators or seasons) or (is_detail_payload and bool(genres or release_year))
    )
    if has_rich_detail or is_detail_payload and bool(synopsis or genres or seasons):
        hydration_status = "COMPLETE"
    elif synopsis or (genres and release_year is not None):
        hydration_status = "PARTIAL"
    else:
        hydration_status = "BASIC"

    conf = 0.35
    if synopsis:
        conf += 0.15
    if genres:
        conf += 0.10
    if release_year is not None:
        conf += 0.10
    if cast or directors or creators:
        conf += 0.10
    if imdb_id or tmdb_id or imdb_rating is not None:
        conf += 0.10
    if seasons or runtime_min is not None:
        conf += 0.05
    if hydration_status == "COMPLETE":
        conf += 0.05
    conf = round(min(1.0, conf), 3)

    meta_ver = _compute_metadata_version(
        title=title,
        synopsis=synopsis,
        genres=genres,
        themes=themes,
        narrative_characteristics=narratives,
        keywords=keywords,
        cast=cast,
        directors=directors,
        creators=creators,
        content_type=content_type,
        release_year=release_year,
        country=country,
        language=language,
        imdb_rating=imdb_rating,
        episode_count=episode_count,
        original_language_code=orig_lang_code,
        production_countries=production_countries,
        cinema_industry_clusters=cinema_clusters,
        audio_languages=audio_languages,
        subtitle_languages=subtitle_languages,
    )

    now_ms = int(time.time() * 1000)
    raw_has_res: Optional[bool] = None
    if "hasResource" in raw and raw.get("hasResource") is not None:
        raw_has_res = bool(raw.get("hasResource"))
    elif "has_resource" in raw and raw.get("has_resource") is not None:
        raw_has_res = bool(raw.get("has_resource"))

    init_stream_status = "UNAVAILABLE" if raw_has_res is False else "UNKNOWN"
    init_failure_cat = "no_resource" if raw_has_res is False else ""
    init_available = raw_has_res is not False

    presence = ProviderPresenceV3(
        providerId=pid,
        providerItemId=item_id,
        mediaKey=media_key,
        detailPath=detail_path,
        catalogAvailable=True,
        providerAvailable=True,
        streamStatus=init_stream_status,
        streamVerifiedAtMs=now_ms if raw_has_res is False else 0,
        lastFailureCategory=init_failure_cat,
        hasResourceFlag=raw_has_res,
        metadataVersion=meta_ver,
        lastVerifiedAtMs=now_ms,
        dubs=dubs_clean,
    )

    return CatalogRecordV3(
        canonicalId=canonical_id,
        mediaKey=media_key,
        imdbId=imdb_id,
        tmdbId=tmdb_id,
        providerId=pid,
        titleId=item_id,
        title=title[:240],
        normalizedTitle=_norm_title(title)[:240],
        originalTitle=original_title,
        alternativeTitles=alt_titles,
        synopsis=synopsis,
        genres=genres,
        themes=themes,
        narrativeCharacteristics=narratives,
        keywords=keywords,
        cast=cast,
        directors=directors,
        creators=creators,
        writers=writers,
        seasons=seasons,
        episodeCount=episode_count,
        releaseDate=release_date,
        releaseYear=release_year,
        country=country,
        language=language,
        originalLanguageCode=orig_lang_code,
        originalLanguageName=orig_lang_name,
        audioLanguages=audio_languages,
        subtitleLanguages=subtitle_languages,
        productionCountries=production_countries,
        cinemaIndustryClusters=cinema_clusters,
        regionalOriginConfidence=regional_conf,
        regionalOriginSources=regional_sources,
        runtimeMinutes=runtime_min,
        format=content_type,
        contentType=content_type,
        franchiseStem=_derive_franchise_stem(title, str(raw.get("franchise") or "")),
        relatedKeys=related_keys[:16],
        posterUrl=poster_url,
        backdropUrl=backdrop_url,
        posterWidth=pw,
        posterHeight=ph,
        backdropWidth=bw,
        backdropHeight=bh,
        artworkRefs=artwork_refs,
        imdbRating=imdb_rating,
        imdbRatingCount=catalog_rating_count(raw),
        popularityScore=popularity,
        providers={pid: presence},
        available=init_available,
        metadataConfidence=conf,
        metadataVersion=meta_ver,
        hydrationStatus=hydration_status,  # type: ignore[arg-type]
        hydratedAtMs=now_ms if is_detail_payload or hydration_status == "COMPLETE" else 0,
        lastIndexedAtMs=now_ms,
        updatedAtMs=now_ms,
    )


def extract_catalog_records_from_payload(
    payload: Any,
    *,
    provider_id: str = "moviebox",
    default_country: Optional[str] = None,
) -> List[CatalogRecordV3]:
    """Recursively extracts normalized canonical records from MovieBox home/filter/search/detail payloads."""
    if not isinstance(payload, (dict, list)):
        return []
    if isinstance(payload, dict) and payload.get("error"):
        return []

    by_media_key: Dict[str, CatalogRecordV3] = {}
    hyd_rank = {"BASIC": 0, "PARTIAL": 1, "COMPLETE": 2}

    def _absorb(rec: Optional[CatalogRecordV3]) -> None:
        if rec is None:
            return
        prev = by_media_key.get(rec.mediaKey)
        if prev is None or hyd_rank.get(rec.hydrationStatus, 0) >= hyd_rank.get(prev.hydrationStatus, 0):
            by_media_key[rec.mediaKey] = rec

    def _visit(node: Any, rank_hint: float = 0.0, is_root: bool = False) -> None:
        if isinstance(node, list):
            total = len(node)
            for i, entry in enumerate(node):
                score = float(max(1, total - i)) if rank_hint <= 0 else rank_hint
                _visit(entry, score, is_root=False)
            return
        if not isinstance(node, dict):
            return

        has_identity = any(
            node.get(k) is not None for k in ("subjectId", "subject_id", "titleId", "id", "providerItemId")
        )
        has_title = bool(node.get("title") or node.get("name") or node.get("subjectName"))
        if has_identity and has_title:
            is_detail = is_root and (
                "stars" in node
                or "staffList" in node
                or "seasons" in node
                or "related" in node
                or bool(node.get("description") or node.get("synopsis"))
            )
            _absorb(
                normalize_subject_to_catalog_record(
                    node,
                    popularity_hint=rank_hint,
                    provider_id=provider_id,
                    is_detail_payload=is_detail,
                    default_country=default_country,
                )
            )

        for child_key in (
            "subject",
            "items",
            "subjectList",
            "subjects",
            "operatingList",
            "banners",
            "sections",
            "results",
            "data",
            "recommendList",
            "related",
            "customData",
        ):
            child = node.get(child_key)
            if child is not None:
                _visit(child, rank_hint, is_root=False)

    _visit(payload, 0.0, is_root=True)
    return list(by_media_key.values())


_PASSIVE_INDEX_LOCK = threading.Lock()
_PASSIVE_INDEX_COOLDOWN: Dict[str, float] = {}
_PASSIVE_INDEX_COOLDOWN_SEC = max(10.0, float(os.environ.get("LATERBOX_EI_V3_INDEX_COOLDOWN_SEC", "900.0") or 900.0))
_PASSIVE_INDEX_MAX_ENTRIES = 512
_passive_index_skipped_count = 0


def reset_passive_index_cooldown_for_testing() -> None:
    global _passive_index_skipped_count
    with _PASSIVE_INDEX_LOCK:
        _PASSIVE_INDEX_COOLDOWN.clear()
        _passive_index_skipped_count = 0


def get_passive_index_stats() -> Dict[str, Any]:
    with _PASSIVE_INDEX_LOCK:
        return {
            "cooldownSec": _PASSIVE_INDEX_COOLDOWN_SEC,
            "trackedSignatures": len(_PASSIVE_INDEX_COOLDOWN),
            "skippedCount": _passive_index_skipped_count,
        }


def index_upstream_payload_safely(payload: Any, *, provider_id: str = "moviebox") -> int:
    """Non-blocking background helper hooked into /home, /movies, /tv-series, /search, /detail."""
    global _passive_index_skipped_count
    # Hard-disable override wins; otherwise indexing is strictly opt-in everywhere so
    # production CPU never depends on an unverified platform env var. The check runs
    # before any payload traversal/hashing.
    if env_flag("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX"):
        return 0
    if not env_flag("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX"):
        return 0
    try:
        records = extract_catalog_records_from_payload(payload, provider_id=provider_id)
        if not records:
            return 0
        sig_parts = sorted(
            f"{r.mediaKey}|{r.title}|{r.imdbId or ''}|{r.tmdbId or ''}|{r.imdbRatingCount}"
            for r in records
        )
        sig = hashlib.sha256(f"{provider_id}:" .encode("utf-8") + "\n".join(sig_parts).encode("utf-8")).hexdigest()[:24]
        now = time.monotonic()
        with _PASSIVE_INDEX_LOCK:
            exp = _PASSIVE_INDEX_COOLDOWN.get(sig, 0.0)
            if now < exp:
                _passive_index_skipped_count += 1
                return 0
            if len(_PASSIVE_INDEX_COOLDOWN) >= _PASSIVE_INDEX_MAX_ENTRIES:
                oldest = min(_PASSIVE_INDEX_COOLDOWN, key=lambda k: _PASSIVE_INDEX_COOLDOWN[k])
                _PASSIVE_INDEX_COOLDOWN.pop(oldest, None)
            _PASSIVE_INDEX_COOLDOWN[sig] = now + _PASSIVE_INDEX_COOLDOWN_SEC
        return get_ei_v3_repository().upsert_catalog_records(records)
    except Exception as exc:
        logger.debug("Catalog passive index skipped: %s", type(exc).__name__)
        return 0


def build_catalog_embedding_text(record: CatalogRecordV3) -> str:
    parts = [record.title]
    if record.originalTitle and record.originalTitle.lower() != record.title.lower():
        parts.append(f"Original title: {record.originalTitle}")
    parts.append(f"Type: {record.contentType}")
    if record.releaseYear:
        parts.append(f"Year: {record.releaseYear}")
    if record.genres:
        parts.append(f"Genres: {', '.join(record.genres)}")
    if record.themes:
        parts.append(f"Themes: {', '.join(record.themes)}")
    if record.narrativeCharacteristics:
        parts.append(f"Tone/Narrative: {', '.join(record.narrativeCharacteristics)}")
    if record.keywords:
        parts.append(f"Keywords: {', '.join(record.keywords)}")
    if record.directors or record.creators:
        parts.append(f"Creators/Directors: {', '.join([*record.directors, *record.creators][:6])}")
    if record.cast:
        parts.append(f"Cast: {', '.join(record.cast[:6])}")
    if record.originalLanguageName or record.originalLanguageCode:
        parts.append(
            f"Original language: {record.originalLanguageName or record.originalLanguageCode}"
        )
    elif record.language:
        parts.append(f"Language: {record.language}")
    if record.productionCountries:
        parts.append(f"Production countries: {', '.join(record.productionCountries)}")
    elif record.country:
        parts.append(f"Country: {record.country}")
    if record.cinemaIndustryClusters:
        parts.append(f"Cinema industries: {', '.join(record.cinemaIndustryClusters)}")
    if record.audioLanguages:
        parts.append(f"Audio tracks: {', '.join(record.audioLanguages[:8])}")
    if record.synopsis:
        parts.append(f"Synopsis: {record.synopsis[:600]}")
    return "\n".join(parts)


async def backfill_catalog_embeddings(
    *,
    max_items: int = 8,
    include_outdated: bool = True,
) -> int:
    """Generates or incrementally refreshes 256-dim embeddings only when missing or metadata/model changed."""
    if max_items <= 0:
        return 0

    gateway = get_model_gateway()
    policy = gateway.get_policy()
    if not policy.catalogIndexingEnabled:
        return 0
    adapter = gateway._adapters.get("google_gemini")
    if adapter is None or not adapter.is_configured():
        return 0

    route = policy.taskRoutes.get("semantic_embedding")
    target_model = route.primaryModel if route else "gemini-embedding-001"
    target_dims = policy.embeddingDimensionality

    repo = get_ei_v3_repository()
    all_records = repo.list_all_catalog_records(include_unavailable=False)

    candidates: List[CatalogRecordV3] = []
    for rec in all_records:
        missing = rec.embedding256 is None or len(rec.embedding256) != target_dims
        stale_version = (
            include_outdated
            and bool(rec.metadataVersion)
            and (
                rec.embeddingSourceMetadataVersion != rec.metadataVersion
                or (bool(target_model) and bool(rec.embeddingModel) and rec.embeddingModel != target_model)
            )
        )
        if missing or stale_version:
            candidates.append(rec)

    if not candidates:
        return 0

    # Prioritize missing embeddings, then rich hydrated & popular records
    candidates.sort(
        key=lambda r: (
            1 if r.embedding256 is None else 0,
            1 if r.hydrationStatus == "COMPLETE" else 0,
            r.popularityScore,
            r.imdbRating or 0.0,
        ),
        reverse=True,
    )
    pending = candidates[:max_items]

    updated: List[CatalogRecordV3] = []
    now_ms = int(time.time() * 1000)
    for rec in pending:
        try:
            text = build_catalog_embedding_text(rec)
            gw_res = await gateway.embed_text(
                text=text,
                options=GatewayRequestOptions(
                    task="semantic_embedding",
                    cacheKey=f"emb:{rec.canonicalId}:{rec.metadataVersion or 'v1'}",
                    cacheTtlSec=3600,
                ),
                output_dimensionality=target_dims,
            )
            vec = list(gw_res.embeddingValues or [])
            if len(vec) == target_dims and any(abs(v) > 1e-9 for v in vec):
                copy = rec.model_copy(deep=True)
                copy.embedding256 = vec
                copy.embeddingModel = gw_res.model or target_model
                copy.embeddingDimensionality = target_dims
                copy.embeddingSourceMetadataVersion = rec.metadataVersion
                copy.embeddingGeneratedAtMs = now_ms
                updated.append(copy)
        except Exception as exc:
            # Preserve existing valid embedding on failure
            logger.debug("Catalog embedding skipped for %s: %s", rec.canonicalId, type(exc).__name__)
            continue

    if updated:
        repo.upsert_catalog_records(updated)
    return len(updated)


def _unit_vector(vec: Optional[Sequence[float]]) -> Optional[Tuple[float, ...]]:
    if not vec:
        return None
    norm_sq = sum(map(operator.mul, vec, vec))
    if norm_sq <= 0.0:
        return None
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(v * inv_norm for v in vec)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    na = sum(map(operator.mul, a, a))
    nb = sum(map(operator.mul, b, b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    dot = sum(map(operator.mul, a, b))
    return max(0.0, min(1.0, dot / math.sqrt(na * nb)))


def is_record_eligible_for_recommendation(
    rec: CatalogRecordV3,
    *,
    allow_unknown_stream_status: bool = True,
    exclude_unreleased: bool = True,
    exclude_cam: bool = False,
    now_ms: Optional[int] = None,
) -> Tuple[bool, int]:
    """Validates provider-aware playability & release hygiene. Returns (eligible, priority_tier)."""
    if exclude_unreleased and is_unreleased_release_date(rec.releaseDate, rec.releaseYear):
        return False, 0
    if exclude_cam and is_cam_or_low_quality_title(rec.title):
        return False, 0
    if not rec.providers:
        if not rec.available:
            return False, 0
        return (True, 1) if allow_unknown_stream_status else (False, 0)

    has_playable = False
    has_unknown = False
    ref_now = now_ms if now_ms is not None else int(time.time() * 1000)
    for p in rec.providers.values():
        if not (p.catalogAvailable and p.providerAvailable):
            continue
        if p.hasResourceFlag is False:
            continue
        if p.streamStatus == "PLAYABLE":
            has_playable = True
        elif p.streamStatus == "UNKNOWN":
            has_unknown = True
        elif p.streamStatus == "UNAVAILABLE" and is_provider_unavailable_retry_expired(
            stream_status=p.streamStatus,
            last_failure_category=p.lastFailureCategory,
            stream_verified_at_ms=p.streamVerifiedAtMs,
            now_ms=ref_now,
        ):
            has_unknown = True

    if has_playable:
        return True, 2
    if has_unknown and allow_unknown_stream_status:
        return True, 1
    return False, 0


TOP_RATED_MIN_VOTES = 100
TOP_RATED_PRIOR_WEIGHT = 1_000
_RatedRecord = TypeVar("_RatedRecord", CatalogRecordV3, CatalogIndexEntry)
_EDITION_SUFFIX = re.compile(
    r"\s*[\[(](?:[a-z]+\s+)?(?:dub(?:bed)?|subbed|extended(?: cut)?|director.?s cut)[\])]\s*$",
    re.IGNORECASE,
)


def rank_top_rated(records: Iterable[_RatedRecord]) -> List[_RatedRecord]:
    """Bayesian scores over released, playable or unverified titles with credible vote totals."""
    today_iso = datetime.now(timezone.utc).date().isoformat()
    eligible = []
    for rec in records:
        if (
            not rec.available
            or not rec.imdbRating
            or not (0 < rec.imdbRating <= 10)
            or (rec.imdbRatingCount or 0) < TOP_RATED_MIN_VOTES
            or is_unreleased_release_date(rec.releaseDate, rec.releaseYear, today_iso=today_iso)
            or is_cam_or_low_quality_title(rec.title)
        ):
            continue
        if isinstance(rec, CatalogIndexEntry):
            playable = rec.hasPlayable or rec.hasUnknown
        else:
            playable = not rec.providers or any(
                p.catalogAvailable and p.providerAvailable and p.hasResourceFlag is not False
                and p.streamStatus in ("PLAYABLE", "UNKNOWN")
                for p in rec.providers.values()
            )
        if playable:
            eligible.append(rec)
    if not eligible:
        return []

    # Use one vote sample per title/edition in the catalogue prior.
    seen_ids: Set[str] = set()
    seen_titles: Set[Tuple[str, str, Optional[int]]] = set()
    unique = []
    for rec in sorted(eligible, key=lambda r: (r.imdbRatingCount, r.popularityScore, r.mediaKey), reverse=True):
        title_key = (_norm_title(_EDITION_SUFFIX.sub("", rec.title)), (rec.contentType or rec.format).lower(), rec.releaseYear)
        canonical_key = rec.canonicalId or rec.mediaKey
        if canonical_key in seen_ids or title_key in seen_titles:
            continue
        seen_ids.add(canonical_key)
        seen_titles.add(title_key)
        unique.append(rec)

    total_votes = sum(rec.imdbRatingCount for rec in unique)
    catalogue_mean = sum(rec.imdbRating * rec.imdbRatingCount for rec in unique) / total_votes
    return sorted(
        unique,
        key=lambda rec: (
            (rec.imdbRatingCount * rec.imdbRating + TOP_RATED_PRIOR_WEIGHT * catalogue_mean)
            / (rec.imdbRatingCount + TOP_RATED_PRIOR_WEIGHT),
            rec.popularityScore,
            rec.imdbRatingCount,
            rec.mediaKey,
        ),
        reverse=True,
    )


_TOP_RATED_PROVIDER_POOLS: Dict[int, Tuple[float, Tuple[CatalogRecordV3, ...]]] = {}
_TOP_RATED_PROVIDER_LOCK = threading.Lock()
_TOP_RATED_PROVIDER_TTL_SEC = 600.0


def cache_top_rated_records(channel_id: int, records: Sequence[CatalogRecordV3]) -> None:
    if records:
        with _TOP_RATED_PROVIDER_LOCK:
            _TOP_RATED_PROVIDER_POOLS[channel_id] = (
                time.monotonic() + _TOP_RATED_PROVIDER_TTL_SEC, tuple(records)
            )


def _record_identity_keys(rec: CatalogRecordV3) -> Set[str]:
    keys: Set[str] = set()
    if rec.canonicalId:
        keys.add(rec.canonicalId)
    if rec.mediaKey:
        keys.add(rec.mediaKey)
    if rec.providerId and rec.titleId:
        keys.add(f"{rec.providerId}:{rec.titleId}")
    for pkey, pval in (rec.providers or {}).items():
        if pkey and ":" in pkey:
            keys.add(pkey)
        if pval.mediaKey:
            keys.add(pval.mediaKey)
        if pval.providerId and pval.providerItemId:
            keys.add(f"{pval.providerId}:{pval.providerItemId}")
    return keys


def _is_record_playable_for_top_rated(rec: CatalogRecordV3) -> bool:
    if not rec.available:
        return False
    if not rec.providers:
        return True
    return any(
        p.catalogAvailable and p.providerAvailable and p.hasResourceFlag is not False
        and p.streamStatus in ("PLAYABLE", "UNKNOWN")
        for p in rec.providers.values()
    )


def get_top_rated_catalog_records(
    repo: Any, fallback_records: Optional[Sequence[CatalogRecordV3]], excluded_keys: Set[str], *, limit: int = 64
) -> List[CatalogRecordV3]:
    entries = repo.get_catalog_scoring_index(include_unavailable=True) if hasattr(repo, "get_catalog_scoring_index") else None
    blocked_keys: Set[str] = set()
    if entries:
        blocked_cids: List[str] = []
        for entry in entries:
            if not entry.available or not (entry.hasPlayable or entry.hasUnknown):
                blocked_keys.update(
                    k for k in (entry.canonicalId, entry.mediaKey, *entry.providerMediaKeys) if k
                )
                if entry.canonicalId:
                    blocked_cids.append(entry.canonicalId)
        if blocked_cids:
            blocked_recs = repo.get_catalog_records_by_ids(blocked_cids)
            for brec in blocked_recs.values():
                blocked_keys.update(_record_identity_keys(brec))
        ranked = rank_top_rated(
            entry for entry in entries
            if entry.canonicalId not in excluded_keys and entry.mediaKey not in excluded_keys
            and not excluded_keys.intersection(entry.providerMediaKeys)
        )[:limit]
        found = repo.get_catalog_records_by_ids([entry.canonicalId for entry in ranked])
        indexed = [found[entry.canonicalId] for entry in ranked if entry.canonicalId in found]
    else:
        pool_all: List[CatalogRecordV3] = []
        if hasattr(repo, "get_catalog_serving_pool"):
            try:
                pool_all = list(repo.get_catalog_serving_pool(include_unavailable=True) or ())
            except TypeError:
                pool_all = list(repo.get_catalog_serving_pool() or ())
        indexed = list(fallback_records if fallback_records is not None else pool_all)
        for record in (*indexed, *pool_all):
            if not _is_record_playable_for_top_rated(record):
                blocked_keys.update(_record_identity_keys(record))

    now = time.monotonic()
    with _TOP_RATED_PROVIDER_LOCK:
        observed = [
            record for expires_at, records in _TOP_RATED_PROVIDER_POOLS.values() if now < expires_at
            for record in records
        ]
    rejected = excluded_keys | blocked_keys
    return rank_top_rated(
        record for record in (*indexed, *observed)
        if _is_record_playable_for_top_rated(record)
        and not rejected.intersection(_record_identity_keys(record))
    )[:limit]


def _tokenize_profile_keywords(
    profile: Optional[UserUnderstandingProfileV3],
    recent_searches: Sequence[str],
) -> Dict[str, float]:
    weights: Dict[str, float] = {}

    def _add(text: str, w: float) -> None:
        for tok in _TOKEN_RE.findall(text.lower()):
            weights[tok] = max(weights.get(tok, 0.0), w)

    if profile is not None:
        for k, v in profile.longTermInterests.items():
            _add(k, float(v))
        for k, v in profile.recentInterests.items():
            _add(k, float(v) * 1.15)
        for k, v in profile.explicitPreferences.items():
            _add(k, float(v) * 1.25)
        for k, v in profile.inferredPreferences.items():
            _add(k, float(v))
        for k, v in profile.storytellingStyles.items():
            _add(k, float(v) * 1.05)
        for k, v in profile.moodPreferences.items():
            _add(k, float(v))
        for k, v in profile.creatorAffinities.items():
            _add(k, float(v) * 1.2)
        for k, v in profile.franchiseAffinities.items():
            _add(k, float(v) * 1.2)
        for k, entry in profile.originalLanguagePreferences.items():
            _add(k, float(entry.weight) * 0.65)
        for k, entry in profile.productionCountryPreferences.items():
            _add(k, float(entry.weight) * 0.5)
        for q in profile.sessionIntent.recentQueries:
            _add(q, 1.35)
    for q in recent_searches:
        _add(q, 1.35)
    return weights


async def retrieve_candidates_for_user(
    profile: Optional[UserUnderstandingProfileV3],
    *,
    records: Optional[Sequence[CatalogRecordV3]] = None,
    excluded_keys: Optional[Iterable[str]] = None,
    completed_keys: Optional[Iterable[str]] = None,
    watchlist_keys: Optional[Iterable[str]] = None,
    active_series_keys: Optional[Iterable[str]] = None,
    recent_exposed_keys: Optional[Iterable[str]] = None,
    query_hints: Sequence[str] = (),
    recent_searches: Sequence[str] = (),
    query_embedding: Optional[Sequence[float]] = None,
    limit: int = 40,
    use_semantic_embeddings: bool = True,
    allow_unknown_stream_status: Optional[bool] = None,
    format_filter: Optional[str] = None,
    exclude_cam: bool = False,
) -> Tuple[List[CatalogRecordV3], bool]:
    """Retrieves diverse, availability-verified canonical catalog candidates for cloud composition.

    When backed by local SQLite (or warm in-memory shards) and `records` is not explicitly supplied,
    scores the entire catalog via the lightweight `CatalogIndexEntry` scoring index and hydrates full
    `CatalogRecordV3` objects only for the winning finalists. Falls back to the 1-read Firestore
    `serving_pool` doc when running on cold remote Firestore.
    """
    from ei.v3_repository import CatalogIndexEntry

    repo = get_ei_v3_repository()
    index_entries: Optional[List[CatalogIndexEntry]] = None
    source_records: Optional[List[CatalogRecordV3]] = None
    records_by_cid: Dict[str, CatalogRecordV3] = {}
    if records is not None:
        source_records = list(records)
        if not source_records:
            return [], False
        index_entries = [CatalogIndexEntry.from_record(r) for r in source_records]
        records_by_cid = {(r.canonicalId or r.mediaKey): r for r in source_records}
    else:
        if hasattr(repo, "get_catalog_scoring_index"):
            index_entries = repo.get_catalog_scoring_index(include_unavailable=False)
        if index_entries is None:
            source_records = repo.get_catalog_serving_pool(include_unavailable=False)
            if not source_records:
                return [], False
            index_entries = [CatalogIndexEntry.from_record(r) for r in source_records]
            records_by_cid = {(r.canonicalId or r.mediaKey): r for r in source_records}
        elif not index_entries:
            return [], False

    gateway = get_model_gateway()
    policy = gateway.get_policy()
    if allow_unknown_stream_status is None:
        allow_unknown = policy.allowUnknownStreamStatusInRecommendations
    else:
        allow_unknown = allow_unknown_stream_status

    excl: Set[str] = {k.strip() for k in (excluded_keys or ()) if k and k.strip()}
    excl.update(k.strip() for k in (completed_keys or ()) if k and k.strip())
    exposed_set: Set[str] = {k.strip() for k in (recent_exposed_keys or ()) if k and k.strip()}
    if exposed_set and hasattr(repo, "resolve_canonical_ids_cached"):
        exposed_set.update(repo.resolve_canonical_ids_cached(exposed_set))
    else:
        for ek in list(exposed_set):
            resolved_ek = repo.resolve_canonical_id(ek)
            if resolved_ek:
                exposed_set.add(resolved_ek)

    merged_searches = list(dict.fromkeys([*query_hints, *recent_searches]))
    pos_weights = _tokenize_profile_keywords(profile, merged_searches)

    # Derive gentle soft taste cues from Watchlist & active multi-episode series (without dominating explicit profile)
    soft_seed_keys: List[str] = []
    for raw_sk in (*(active_series_keys or ()), *(watchlist_keys or ())):
        ck = (raw_sk or "").strip()
        if ck and ck not in excl and ck not in soft_seed_keys:
            soft_seed_keys.append(ck)
            if len(soft_seed_keys) >= 12:
                break
    soft_lang_boosts: Dict[str, float] = {}
    soft_cluster_boosts: Dict[str, float] = {}
    if soft_seed_keys and index_entries:
        seed_set = set(soft_seed_keys)
        if hasattr(repo, "resolve_canonical_ids_cached"):
            seed_set.update(repo.resolve_canonical_ids_cached(seed_set))
        else:
            for sk in list(seed_set):
                rcid = repo.resolve_canonical_id(sk)
                if rcid:
                    seed_set.add(rcid)
        active_set = {k.strip() for k in (active_series_keys or ()) if k and k.strip()}
        for e in index_entries:
            if (
                e.canonicalId in seed_set
                or e.mediaKey in seed_set
                or (e.providerMediaKeys and any(pmk in seed_set for pmk in e.providerMediaKeys))
            ):
                is_active_seed = (
                    e.canonicalId in active_set
                    or e.mediaKey in active_set
                    or (e.providerMediaKeys and any(pmk in active_set for pmk in e.providerMediaKeys))
                )
                seed_w = 0.55 if is_active_seed else 0.30
                for g in e.genres[:3]:
                    for tok in _TOKEN_RE.findall(g.lower()):
                        pos_weights[tok] = max(pos_weights.get(tok, 0.0), seed_w)
                for th in e.themes[:3]:
                    for tok in _TOKEN_RE.findall(th.lower()):
                        pos_weights[tok] = max(pos_weights.get(tok, 0.0), seed_w * 0.9)
                if e.originalLanguageCode and e.originalLanguageCode != "unknown":
                    soft_lang_boosts[e.originalLanguageCode] = min(
                        1.0, soft_lang_boosts.get(e.originalLanguageCode, 0.0) + (0.40 if is_active_seed else 0.22)
                    )
                for cl in e.cinemaIndustryClusters[:2]:
                    soft_cluster_boosts[cl] = min(
                        1.0, soft_cluster_boosts.get(cl, 0.0) + (0.45 if is_active_seed else 0.25)
                    )
    neg_tokens: Dict[str, float] = {}
    neg_title_penalties: Dict[str, float] = {}
    if profile is not None:
        for k, v in profile.negativePreferences.items():
            clean_k = k.strip()
            if clean_k.startswith("title:"):
                target_id = clean_k.removeprefix("title:").strip()
                if target_id:
                    neg_title_penalties[target_id] = max(neg_title_penalties.get(target_id, 0.0), float(v))
                    if float(v) >= 1.2:
                        excl.add(target_id)
                continue
            for tok in _TOKEN_RE.findall(clean_k.lower()):
                neg_tokens[tok] = max(neg_tokens.get(tok, 0.0), float(v))

    if excl and hasattr(repo, "resolve_canonical_ids_cached"):
        excl.update(repo.resolve_canonical_ids_cached(excl))
    else:
        for k in list(excl):
            resolved = repo.resolve_canonical_id(k)
            if resolved:
                excl.add(resolved)

    q_vec: Optional[List[float]] = list(query_embedding) if query_embedding else None
    used_embeddings = bool(q_vec)
    has_catalog_embeddings = any(e.embedding256 is not None for e in index_entries)
    if (
        q_vec is None
        and use_semantic_embeddings
        and policy.semanticRetrievalEnabled
        and has_catalog_embeddings
    ):
        is_gemini_ready = False
        try:
            adapter = gateway._adapters.get("google_gemini")
            is_gemini_ready = adapter is not None and adapter.is_configured()
        except Exception:
            is_gemini_ready = False
        if is_gemini_ready:
            q_parts: List[str] = []
            if profile is not None:
                if profile.summaryNarrative:
                    q_parts.append(profile.summaryNarrative[:300])
                top_interests = sorted(
                    {**profile.longTermInterests, **profile.recentInterests}.items(),
                    key=lambda kv: -kv[1],
                )[:12]
                if top_interests:
                    q_parts.append("Interests: " + ", ".join(k for k, _ in top_interests))
                if profile.originalLanguagePreferences:
                    top_langs = sorted(
                        profile.originalLanguagePreferences.items(),
                        key=lambda kv: -kv[1].weight,
                    )[:4]
                    q_parts.append(
                        "Preferred original languages: "
                        + ", ".join(code for code, e in top_langs if e.weight > 0.2)
                    )
                if profile.cinemaIndustryPreferences:
                    top_inds = sorted(
                        profile.cinemaIndustryPreferences.items(),
                        key=lambda kv: -kv[1].weight,
                    )[:4]
                    q_parts.append(
                        "Preferred cinema industries: "
                        + ", ".join(code for code, e in top_inds if e.weight > 0.2)
                    )
                if profile.sessionIntent.intentLabel:
                    q_parts.append(f"Session intent: {profile.sessionIntent.intentLabel}")
            if merged_searches:
                q_parts.append("Recent searches: " + ", ".join(merged_searches[:6]))
            q_text = "\n".join(p for p in q_parts if p and not p.endswith(": ")).strip()
            if q_text:
                try:
                    sig = hashlib.sha256(q_text.encode("utf-8")).hexdigest()[:12]
                    gw_res = await gateway.embed_text(
                        text=q_text,
                        options=GatewayRequestOptions(
                            task="semantic_embedding",
                            cacheKey=f"qemb:{sig}",
                            cacheTtlSec=900,
                        ),
                        output_dimensionality=policy.embeddingDimensionality,
                    )
                    if gw_res.embeddingValues:
                        q_vec = list(gw_res.embeddingValues)
                        used_embeddings = True
                except Exception as exc:
                    logger.debug("Query semantic embedding fallback to lexical: %s", type(exc).__name__)

    has_regional_signals = bool(
        profile is not None
        and (
            any(e.weight > 0.1 for e in profile.originalLanguagePreferences.values())
            or any(e.weight > 0.1 for e in profile.productionCountryPreferences.values())
            or any(e.weight > 0.1 for e in profile.cinemaIndustryPreferences.values())
        )
    )
    is_personalized = bool(
        any(v > 0.1 for v in pos_weights.values())
        or has_regional_signals
        or bool(q_vec)
        or bool(merged_searches)
    )

    today_iso = datetime.now(timezone.utc).date().isoformat()
    now_ms = int(time.time() * 1000)
    q_unit = _unit_vector(q_vec)
    q_unit_len = len(q_unit) if q_unit is not None else 0

    scored: List[Tuple[float, float, CatalogIndexEntry]] = []
    for rec in index_entries:
        if rec.canonicalId in excl or rec.mediaKey in excl:
            continue
        if rec.providerMediaKeys and any(pmk in excl for pmk in rec.providerMediaKeys):
            continue
        if format_filter and rec.contentType != format_filter:
            continue

        eligible, avail_tier = rec.is_eligible(
            allow_unknown_stream_status=allow_unknown,
            exclude_unreleased=True,
            exclude_cam=exclude_cam,
            now_ms=now_ms,
            today_iso=today_iso,
        )
        if not eligible:
            continue

        rec_tokens = rec.searchTokens
        lexical_score = sum(pos_weights[t] for t in rec_tokens if t in pos_weights) if pos_weights else 0.0
        negative_penalty = sum(neg_tokens[t] for t in rec_tokens if t in neg_tokens) if neg_tokens else 0.0
        if rec.canonicalId in neg_title_penalties:
            negative_penalty += neg_title_penalties[rec.canonicalId]
        elif rec.mediaKey in neg_title_penalties:
            negative_penalty += neg_title_penalties[rec.mediaKey]

        regional_bonus = 0.0
        if profile is not None:
            if rec.originalLanguageCode:
                orig_entry = profile.originalLanguagePreferences.get(rec.originalLanguageCode)
                if orig_entry and orig_entry.weight > 0:
                    regional_bonus += min(3.2, orig_entry.weight * max(0.45, orig_entry.confidence) * 0.9)
                elif orig_entry and orig_entry.weight < 0:
                    negative_penalty += abs(orig_entry.weight) * 0.35
            # Co-production metadata can list several correlated countries and industries.
            # Use the strongest evidence on each dimension so richer metadata doesn't inflate affinity.
            country_affinity = max(
                (entry.weight for pc in rec.productionCountries
                 if (entry := profile.productionCountryPreferences.get(pc)) is not None),
                default=0.0,
            )
            industry_affinity = max(
                (entry.weight for cl in rec.cinemaIndustryClusters
                 if (entry := profile.cinemaIndustryPreferences.get(cl)) is not None),
                default=0.0,
            )
            regional_bonus += min(1.8, max(0.0, country_affinity) * 0.4)
            regional_bonus += min(2.4, max(0.0, industry_affinity) * 0.65)
            # Subtle tiebreaker only for audio track preference (never alters originalLanguage dominance)
            if rec.audioLanguages and profile.audioTrackPreferences:
                for al in rec.audioLanguages:
                    if al in profile.audioTrackPreferences:
                        regional_bonus += min(0.35, profile.audioTrackPreferences[al] * 0.1)
                        break

        if soft_lang_boosts and rec.originalLanguageCode in soft_lang_boosts:
            regional_bonus += soft_lang_boosts[rec.originalLanguageCode] * 0.65
        if soft_cluster_boosts:
            regional_bonus += max(
                (soft_cluster_boosts.get(cl, 0.0) for cl in rec.cinemaIndustryClusters), default=0.0,
            ) * 0.55

        rec_unit = rec.embeddingUnit
        if q_unit is not None and rec_unit is not None and len(rec_unit) == q_unit_len:
            semantic_sim = max(0.0, min(1.0, sum(map(operator.mul, q_unit, rec_unit))))
        else:
            semantic_sim = 0.0
        raw_pop = min(1.0, math.log1p(max(0.0, rec.popularityScore)) / 5.0)
        pop_norm = min(0.40, raw_pop * 0.40) if is_personalized else min(0.75, raw_pop * 0.75)
        rating_norm = ((rec.imdbRating or 6.0) / 10.0) * 0.45
        avail_bonus = 0.25 if avail_tier == 2 else 0.0
        hyd_bonus = 0.25 if rec.hydrationStatus == "COMPLETE" else (0.1 if rec.hydrationStatus == "PARTIAL" else 0.0)
        cam_penalty = 1.85 if rec.isCam else 0.0
        exposure_penalty = (
            0.55
            if (
                exposed_set
                and (
                    rec.canonicalId in exposed_set
                    or rec.mediaKey in exposed_set
                    or (rec.providerMediaKeys and any(pmk in exposed_set for pmk in rec.providerMediaKeys))
                )
            )
            else 0.0
        )

        personal_relevance = (
            lexical_score * 1.65
            + regional_bonus * 1.50
            + semantic_sim * 3.0
            - negative_penalty * 2.0
            - cam_penalty
            - exposure_penalty
        )
        total = (
            personal_relevance
            + pop_norm
            + rating_norm
            + avail_bonus
            + hyd_bonus
            + rec.metadataConfidence * 0.3
        )
        scored.append((total, personal_relevance, rec))

    if is_personalized:
        scored.sort(
            key=lambda triple: (
                triple[0],
                triple[1],
                triple[2].imdbRating or 0.0,
                triple[2].popularityScore,
            ),
            reverse=True,
        )
    else:
        scored.sort(
            key=lambda triple: (
                triple[0],
                triple[2].popularityScore,
                triple[2].imdbRating or 0.0,
            ),
            reverse=True,
        )

    def _version_key(rec: CatalogIndexEntry) -> Tuple[str, str, str]:
        nt = rec.normalizedTitle or _norm_title(rec.title)
        return (nt, rec.contentType or rec.format or "movie", str(rec.releaseYear or ""))

    distinct_genres = {r.primaryGenre for _, _, r in scored if r.primaryGenre}
    genre_cap = max(2, int(limit * 0.35)) if len(distinct_genres) > 1 else limit
    mixed_countries = len({r.primaryCountry for _, _, r in scored if r.primaryCountry not in {"", "UNKNOWN", "ZZ"}}) > 1
    origin_by_key = {
        rec.canonicalId: recommendation_origin_bucket(rec.originalLanguageCode, rec.productionCountries, rec.cinemaIndustryClusters)
        for _, _, rec in scored
    }
    mixed_origins = len(set(origin_by_key.values()) - {""}) > 1
    origin_cap = max(2, limit // 2)
    prefers_origin = recommendation_origin_preference(profile, merged_searches)

    selected_entries: List[CatalogIndexEntry] = []
    seen_versions: Set[Tuple[str, str, str]] = set()
    franchise_counts: Dict[str, int] = {}
    genre_counts: Dict[str, int] = {}
    country_counts: Dict[str, int] = {}
    origin_counts: Dict[str, int] = {}
    deferred: List[CatalogIndexEntry] = []

    for _, _, rec in scored:
        vkey = _version_key(rec)
        if vkey[0] and vkey in seen_versions:
            continue
        fstem = rec.franchiseStem.strip().lower()
        pg = rec.primaryGenre
        pc = rec.primaryCountry
        origin = origin_by_key[rec.canonicalId]
        capped = False
        if fstem and franchise_counts.get(fstem, 0) >= 2:
            capped = True
        elif pg and genre_counts.get(pg, 0) >= genre_cap:
            capped = True
        elif (
            (mixed_countries and pc and country_counts.get(pc, 0) >= origin_cap)
            or (mixed_origins and origin and origin_counts.get(origin, 0) >= origin_cap)
        ) and not prefers_origin(rec.originalLanguageCode, rec.productionCountries, rec.cinemaIndustryClusters):
            capped = True
        if capped:
            deferred.append(rec)
            continue
        if vkey[0]:
            seen_versions.add(vkey)
        if fstem:
            franchise_counts[fstem] = franchise_counts.get(fstem, 0) + 1
        if pg:
            genre_counts[pg] = genre_counts.get(pg, 0) + 1
        if pc:
            country_counts[pc] = country_counts.get(pc, 0) + 1
        if origin:
            origin_counts[origin] = origin_counts.get(origin, 0) + 1
        selected_entries.append(rec)
        if len(selected_entries) >= limit:
            break

    if len(selected_entries) < limit and deferred:
        for rec in deferred:
            vkey = _version_key(rec)
            if vkey[0] and vkey in seen_versions:
                continue
            if vkey[0]:
                seen_versions.add(vkey)
            selected_entries.append(rec)
            if len(selected_entries) >= limit:
                break

    if not selected_entries:
        return [], used_embeddings

    # Broaden the portion of the shortlist that a rail will consume first.
    if mixed_origins and len(selected_entries) > 4:
        prefix_size = min(12, len(selected_entries))
        prefix_origin_cap = max(2, prefix_size // 3)
        prefix: List[CatalogIndexEntry] = []
        remainder: List[CatalogIndexEntry] = []
        prefix_origins: Dict[str, int] = {}
        for rec in selected_entries:
            origin = origin_by_key[rec.canonicalId]
            if len(prefix) >= prefix_size or (
                origin
                and prefix_origins.get(origin, 0) >= prefix_origin_cap
                and not prefers_origin(rec.originalLanguageCode, rec.productionCountries, rec.cinemaIndustryClusters)
            ):
                remainder.append(rec)
                continue
            prefix.append(rec)
            if origin:
                prefix_origins[origin] = prefix_origins.get(origin, 0) + 1
        selected_entries = prefix + remainder

    if records_by_cid:
        hydrated = [records_by_cid[e.canonicalId] for e in selected_entries if e.canonicalId in records_by_cid]
        return hydrated, used_embeddings

    wanted_ids = [e.canonicalId for e in selected_entries]
    hydrated_map = repo.get_catalog_records_by_ids(wanted_ids)
    hydrated_ordered: List[CatalogRecordV3] = []
    for cid in wanted_ids:
        rec_obj = hydrated_map.get(cid)
        if rec_obj is not None:
            hydrated_ordered.append(rec_obj)
    return hydrated_ordered, used_embeddings


def retrieve_similar_candidates_for_anchor(
    anchor: CatalogRecordV3,
    *,
    profile: Optional[UserUnderstandingProfileV3] = None,
    excluded_keys: Optional[Iterable[str]] = None,
    completed_keys: Optional[Iterable[str]] = None,
    limit: int = 16,
    allow_unknown_stream_status: Optional[bool] = None,
    exclude_cam: bool = False,
) -> List[CatalogRecordV3]:
    """Dedicated per-anchor retrieval against the full lightweight scoring index for
    'Because You Enjoyed <Anchor>' rails, ensuring tight thematic/regional/genre matches."""
    from ei.v3_repository import CatalogIndexEntry

    repo = get_ei_v3_repository()
    policy = get_model_gateway().get_policy()
    allow_unknown = (
        policy.allowUnknownStreamStatusInRecommendations
        if allow_unknown_stream_status is None
        else allow_unknown_stream_status
    )

    records_by_cid: Dict[str, CatalogRecordV3] = {}
    index_entries = (
        repo.get_catalog_scoring_index(include_unavailable=False)
        if hasattr(repo, "get_catalog_scoring_index")
        else None
    )
    if index_entries is None:
        pool = repo.get_catalog_serving_pool(include_unavailable=False)
        if not pool:
            return []
        index_entries = [CatalogIndexEntry.from_record(r) for r in pool]
        records_by_cid = {(r.canonicalId or r.mediaKey): r for r in pool}
    elif not index_entries:
        return []

    excl: Set[str] = {k.strip() for k in (excluded_keys or ()) if k and k.strip()}
    excl.update(k.strip() for k in (completed_keys or ()) if k and k.strip())
    if anchor.canonicalId:
        excl.add(anchor.canonicalId)
    if anchor.mediaKey:
        excl.add(anchor.mediaKey)
    for pval in anchor.providers.values():
        if pval.mediaKey:
            excl.add(pval.mediaKey)

    anchor_genres = {g.strip().lower() for g in anchor.genres if g and g.strip()}
    anchor_themes = {t.strip().lower() for t in anchor.themes if t and t.strip()}
    anchor_clusters = {c.strip().upper() for c in anchor.cinemaIndustryClusters if c and c.strip()}
    anchor_countries = {c.strip().upper() for c in anchor.productionCountries if c and c.strip()}
    anchor_lang = (anchor.originalLanguageCode or "").strip().lower()
    anchor_fstem = (anchor.franchiseStem or "").strip().lower()
    anchor_title_norm = anchor.normalizedTitle or _norm_title(anchor.title)
    anchor_fmt = (anchor.contentType or anchor.format or "movie").strip().lower()

    anchor_tokens: Set[str] = set()
    for field_text in (
        " ".join(anchor.genres),
        " ".join(anchor.themes),
        " ".join(anchor.narrativeCharacteristics),
        " ".join(anchor.keywords),
        " ".join(anchor.directors),
        " ".join(anchor.creators),
        " ".join(anchor.cast[:6]),
        anchor.franchiseStem,
    ):
        if field_text:
            anchor_tokens.update(_TOKEN_RE.findall(field_text.lower()))

    neg_tokens: Dict[str, float] = {}
    if profile is not None:
        for k, v in profile.negativePreferences.items():
            ck = k.strip()
            if ck.startswith("title:"):
                if float(v) >= 0.8:
                    excl.add(ck.removeprefix("title:").strip())
                continue
            for tok in _TOKEN_RE.findall(ck.lower()):
                neg_tokens[tok] = max(neg_tokens.get(tok, 0.0), float(v))

    today_iso = datetime.now(timezone.utc).date().isoformat()
    now_ms = int(time.time() * 1000)
    anchor_unit = _unit_vector(anchor.embedding256)
    anchor_unit_len = len(anchor_unit) if anchor_unit is not None else 0
    scored: List[Tuple[float, CatalogIndexEntry]] = []
    for rec in index_entries:
        if rec.canonicalId in excl or rec.mediaKey in excl:
            continue
        if rec.providerMediaKeys and any(pmk in excl for pmk in rec.providerMediaKeys):
            continue
        rec_norm = rec.normalizedTitle or _norm_title(rec.title)
        if anchor_title_norm and rec_norm == anchor_title_norm:
            continue
        eligible, avail_tier = rec.is_eligible(
            allow_unknown_stream_status=allow_unknown,
            exclude_unreleased=True,
            exclude_cam=exclude_cam,
            now_ms=now_ms,
            today_iso=today_iso,
        )
        if not eligible:
            continue

        sim = 0.0
        genre_overlap = len(anchor_genres & rec.genresLower)
        theme_overlap = len(anchor_themes & rec.themesLower)
        if genre_overlap:
            sim += min(4.0, genre_overlap * 1.6)
        if theme_overlap:
            sim += min(3.0, theme_overlap * 1.4)
        if anchor_lang and rec.originalLanguageCode == anchor_lang:
            sim += 2.2
        cluster_overlap = len(anchor_clusters & rec.clustersSet)
        if cluster_overlap:
            sim += min(2.4, cluster_overlap * 1.5)
        country_overlap = len(anchor_countries & rec.countriesSet)
        if country_overlap:
            sim += min(1.4, country_overlap * 0.9)
        if anchor_fstem and rec.franchiseStem.strip().lower() == anchor_fstem:
            sim += 2.5
        if anchor_tokens:
            tok_overlap = len(anchor_tokens & rec.searchTokens)
            if tok_overlap:
                sim += min(3.5, tok_overlap * 0.45)
        rec_unit = rec.embeddingUnit
        if anchor_unit is not None and rec_unit is not None and len(rec_unit) == anchor_unit_len:
            sim += max(0.0, min(1.0, sum(map(operator.mul, anchor_unit, rec_unit)))) * 4.0
        if rec.contentType == anchor_fmt:
            sim += 0.4

        if neg_tokens:
            neg_pen = sum(neg_tokens[t] for t in rec.searchTokens if t in neg_tokens)
            sim -= neg_pen * 1.8

        if sim < 1.5:
            continue

        rating_bonus = ((rec.imdbRating or 6.0) / 10.0) * 0.5
        pop_bonus = min(0.35, math.log1p(max(0.0, rec.popularityScore)) / 10.0)
        avail_bonus = 0.25 if avail_tier == 2 else 0.0
        cam_penalty = 1.85 if rec.isCam else 0.0
        scored.append((sim + rating_bonus + pop_bonus + avail_bonus - cam_penalty, rec))

    if not scored:
        return []

    scored.sort(key=lambda pair: (pair[0], pair[1].imdbRating or 0.0, pair[1].popularityScore), reverse=True)
    selected: List[CatalogIndexEntry] = []
    seen_titles: Set[str] = set()
    for _, rec in scored:
        nt = rec.normalizedTitle or _norm_title(rec.title)
        if nt and nt in seen_titles:
            continue
        if nt:
            seen_titles.add(nt)
        selected.append(rec)
        if len(selected) >= limit:
            break

    if records_by_cid:
        return [records_by_cid[e.canonicalId] for e in selected if e.canonicalId in records_by_cid]
    wanted_ids = [e.canonicalId for e in selected]
    hydrated_map = repo.get_catalog_records_by_ids(wanted_ids)
    return [hydrated_map[cid] for cid in wanted_ids if cid in hydrated_map]


def retrieve_exploration_candidates_for_user(
    profile: Optional[UserUnderstandingProfileV3],
    *,
    excluded_keys: Optional[Iterable[str]] = None,
    already_used_keys: Optional[Iterable[str]] = None,
    recent_exposed_keys: Optional[Iterable[str]] = None,
    limit: int = 24,
    allow_unknown_stream_status: Optional[bool] = None,
) -> List[CatalogRecordV3]:
    """Full-catalog exploration retrieval for 'Discover Something New'.

    Bypasses the legacy 180-doc serving_pool on local SQLite, avoids [CAM] and unreleased
    titles, penalizes recently exposed items, and selects high-quality adjacent discoveries
    with strong genre/country diversity.
    """
    from ei.v3_repository import CatalogIndexEntry

    repo = get_ei_v3_repository()
    index_entries: Optional[List[CatalogIndexEntry]] = None
    records_by_cid: Dict[str, CatalogRecordV3] = {}
    if hasattr(repo, "get_catalog_scoring_index"):
        index_entries = repo.get_catalog_scoring_index(include_unavailable=False)
    if index_entries is None:
        pool = repo.get_catalog_serving_pool(include_unavailable=False)
        if not pool:
            return []
        index_entries = [CatalogIndexEntry.from_record(r) for r in pool]
        records_by_cid = {(r.canonicalId or r.mediaKey): r for r in pool}
    elif not index_entries:
        return []

    policy = get_model_gateway().get_policy()
    allow_unknown = (
        policy.allowUnknownStreamStatusInRecommendations
        if allow_unknown_stream_status is None
        else allow_unknown_stream_status
    )

    excl: Set[str] = {k.strip() for k in (excluded_keys or ()) if k and k.strip()}
    excl.update(k.strip() for k in (already_used_keys or ()) if k and k.strip())
    if excl and hasattr(repo, "resolve_canonical_ids_cached"):
        excl.update(repo.resolve_canonical_ids_cached(excl))
    else:
        for k in list(excl):
            rcid = repo.resolve_canonical_id(k)
            if rcid:
                excl.add(rcid)

    exposed: Set[str] = {k.strip() for k in (recent_exposed_keys or ()) if k and k.strip()}
    if exposed and hasattr(repo, "resolve_canonical_ids_cached"):
        exposed.update(repo.resolve_canonical_ids_cached(exposed))
    else:
        for k in list(exposed):
            rcid = repo.resolve_canonical_id(k)
            if rcid:
                exposed.add(rcid)

    neg_tokens: Dict[str, float] = {}
    top_genres: Set[str] = set()
    preferred_langs: Set[str] = set()
    preferred_clusters: Set[str] = set()
    if profile is not None:
        for k, v in (profile.negativePreferences or {}).items():
            ck = k.strip()
            if ck.startswith("title:"):
                if float(v) >= 0.8:
                    excl.add(ck.removeprefix("title:").strip())
                continue
            for tok in _TOKEN_RE.findall(ck.lower()):
                neg_tokens[tok] = max(neg_tokens.get(tok, 0.0), float(v))
        for k, v in sorted((profile.longTermInterests or {}).items(), key=lambda kv: -kv[1])[:3]:
            if v > 0.35:
                top_genres.add(k.strip().lower())
        for code, entry in (profile.originalLanguagePreferences or {}).items():
            if entry.weight > 0.25:
                preferred_langs.add(code.strip().lower())
        for cl, entry in (profile.cinemaIndustryPreferences or {}).items():
            if entry.weight > 0.25:
                preferred_clusters.add(cl.strip().upper())

    today_iso = datetime.now(timezone.utc).date().isoformat()
    now_ms = int(time.time() * 1000)
    scored: List[Tuple[float, CatalogIndexEntry]] = []
    for rec in index_entries:
        if rec.canonicalId in excl or rec.mediaKey in excl:
            continue
        if rec.providerMediaKeys and any(pmk in excl for pmk in rec.providerMediaKeys):
            continue
        eligible, avail_tier = rec.is_eligible(
            allow_unknown_stream_status=allow_unknown,
            exclude_unreleased=True,
            exclude_cam=True,
            now_ms=now_ms,
            today_iso=today_iso,
        )
        if not eligible:
            continue

        neg_pen = sum(neg_tokens[t] for t in rec.searchTokens if t in neg_tokens) if neg_tokens else 0.0
        if neg_pen >= 1.2:
            continue

        rating = float(rec.imdbRating or 6.4)
        quality_score = (rating / 10.0) * 2.2
        # Reward well-regarded hidden/mid-popularity gems rather than only top-10 blockbusters
        pop_log = math.log1p(max(0.0, rec.popularityScore))
        pop_sweet_spot = 0.55 if 1.0 <= pop_log <= 5.5 else 0.25
        avail_bonus = 0.45 if avail_tier == 2 else 0.0
        hyd_bonus = 0.35 if rec.hydrationStatus == "COMPLETE" else (0.12 if rec.hydrationStatus == "PARTIAL" else 0.0)

        # Adjacent exploration: reward fresh primary genre OR familiar-language new genre
        novelty_bonus = 0.0
        if top_genres and rec.primaryGenre and rec.primaryGenre not in top_genres:
            novelty_bonus += 0.55
        if preferred_langs and rec.originalLanguageCode in preferred_langs:
            novelty_bonus += 0.35
        elif preferred_clusters and any(cl in preferred_clusters for cl in rec.cinemaIndustryClusters):
            novelty_bonus += 0.30

        exp_pen = (
            0.70
            if (
                exposed
                and (
                    rec.canonicalId in exposed
                    or rec.mediaKey in exposed
                    or (rec.providerMediaKeys and any(pmk in exposed for pmk in rec.providerMediaKeys))
                )
            )
            else 0.0
        )

        total = quality_score + pop_sweet_spot + avail_bonus + hyd_bonus + novelty_bonus - neg_pen * 1.6 - exp_pen
        scored.append((total, rec))

    if not scored:
        return []

    scored.sort(key=lambda pair: (pair[0], pair[1].imdbRating or 0.0, pair[1].popularityScore), reverse=True)
    selected: List[CatalogIndexEntry] = []
    seen_titles: Set[str] = set()
    genre_counts: Dict[str, int] = {}
    country_counts: Dict[str, int] = {}
    max_per_genre = max(2, int(limit * 0.25))
    max_per_country = max(3, int(limit * 0.35))

    for _, rec in scored:
        if len(selected) >= limit:
            break
        nt = rec.normalizedTitle or _norm_title(rec.title)
        if nt and nt in seen_titles:
            continue
        if rec.primaryGenre and genre_counts.get(rec.primaryGenre, 0) >= max_per_genre:
            continue
        if rec.primaryCountry and country_counts.get(rec.primaryCountry, 0) >= max_per_country:
            continue
        if nt:
            seen_titles.add(nt)
        if rec.primaryGenre:
            genre_counts[rec.primaryGenre] = genre_counts.get(rec.primaryGenre, 0) + 1
        if rec.primaryCountry:
            country_counts[rec.primaryCountry] = country_counts.get(rec.primaryCountry, 0) + 1
        selected.append(rec)

    if len(selected) < limit:
        selected_ids = {e.canonicalId for e in selected}
        for _, rec in scored:
            if len(selected) >= limit:
                break
            if rec.canonicalId in selected_ids:
                continue
            nt = rec.normalizedTitle or _norm_title(rec.title)
            if nt and nt in seen_titles:
                continue
            if nt:
                seen_titles.add(nt)
            selected_ids.add(rec.canonicalId)
            selected.append(rec)

    if records_by_cid:
        return [records_by_cid[e.canonicalId] for e in selected if e.canonicalId in records_by_cid]
    wanted_ids = [e.canonicalId for e in selected]
    hydrated_map = repo.get_catalog_records_by_ids(wanted_ids)
    return [hydrated_map[cid] for cid in wanted_ids if cid in hydrated_map]
