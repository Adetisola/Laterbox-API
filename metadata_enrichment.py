"""
Server-side episode artwork & metadata enrichment for Laterbox-MovieBox-API.

Resolution priority (strictly keyed by IMDb ID + season + episode number; never
ambiguous title-only matching):
1. Existing upstream MovieBox artwork if supplied by caller.
2. TMDB (`/find/{imdb_id}` -> `/tv/{id}/season/{season}`) when `TMDB_API_KEY` is set.
3. TVMaze (`/lookup/shows?imdb={imdb_id}` -> `/shows/{id}/episodes`) keyless fallback.
"""

from __future__ import annotations

import html
import os
import re
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

_IMDB_RE = re.compile(r"^tt\d{5,12}$", re.IGNORECASE)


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
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

_TMDB_API_BASE = "https://api.themoviedb.org/3"
_TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
_TVMAZE_API_BASE = "https://api.tvmaze.com"

_CACHE_HIT_TTL_SEC = 6 * 3600
_CACHE_MISS_TTL_SEC = 15 * 60
_MAX_CACHE_ENTRIES = 4096

_cache_lock = threading.Lock()
_episode_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}
_imdb_lookup_cache: Dict[str, tuple[float, Dict[str, Optional[int]]]] = {}
_movie_runtime_cache: Dict[str, tuple[float, Dict[str, Optional[int]]]] = {}
_in_flight_runtime_events: Dict[str, threading.Event] = {}


def normalize_imdb_id(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if _IMDB_RE.match(cleaned):
        return cleaned
    return None


_PAREN_SUFFIX_RE = re.compile(
    r"\s*\(\s*(?:seasons?\s+\d+(?:\s*[-–]\s*\d+)?|s\d{1,2}(?:\s*[-–]\s*s?\d{1,2})?|\d{4})\s*\)\s*$",
    re.IGNORECASE,
)
_SEASON_SUFFIX_RE = re.compile(
    r"\s*(?:[-:|]\s*)?(?:\bseasons?\s+\d+(?:\s*[-–]\s*\d+)?|\bs\d{1,2}\s*[-–]\s*s?\d{1,2}|\bs\d{1,2})\s*$",
    re.IGNORECASE,
)


def _strip_title_suffixes(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    while cleaned:
        updated = _PAREN_SUFFIX_RE.sub("", cleaned).strip()
        updated = _SEASON_SUFFIX_RE.sub("", updated).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned or raw.strip()


def _normalize_match_title(raw: Optional[str]) -> str:
    if not raw or not isinstance(raw, str):
        return ""
    stripped = _strip_title_suffixes(raw)
    decomposed = unicodedata.normalize("NFKD", stripped)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM_RE.sub(" ", ascii_only.lower()).strip()


def _extract_year(raw_date: Optional[str]) -> Optional[int]:
    if not raw_date or not isinstance(raw_date, str):
        return None
    clean = raw_date.strip()
    if len(clean) >= 4 and clean[:4].isdigit():
        year = int(clean[:4])
        if 1888 <= year <= 2100:
            return year
    return None


def _strip_html(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    text = html.unescape(_HTML_TAG_RE.sub(" ", raw))
    collapsed = " ".join(text.split())
    collapsed = re.sub(r"\s+([.,!?;:])", r"\1", collapsed)
    return collapsed or None


def clear_caches() -> None:
    with _cache_lock:
        _episode_cache.clear()
        _imdb_lookup_cache.clear()
        _movie_runtime_cache.clear()
        _in_flight_runtime_events.clear()
        _origin_cache.clear()
        _imdb_title_resolve_cache.clear()
        _person_metadata_cache.clear()


def _cache_get(cache: Dict[str, tuple[float, Any]], key: str) -> Optional[Any]:
    now = time.time()
    with _cache_lock:
        entry = cache.get(key)
        if not entry:
            return None
        expires_at, payload = entry
        if expires_at <= now:
            cache.pop(key, None)
            return None
        return payload


def _cache_set(cache: Dict[str, tuple[float, Any]], key: str, payload: Any, ttl_sec: int) -> None:
    now = time.time()
    with _cache_lock:
        if len(cache) >= _MAX_CACHE_ENTRIES:
            oldest_key = min(cache.items(), key=lambda item: item[1][0])[0]
            cache.pop(oldest_key, None)
        cache[key] = (now + ttl_sec, payload)


def _tmdb_request_args(api_key: str) -> tuple[Dict[str, str], Dict[str, str]]:
    clean = api_key.strip()
    if clean.count(".") >= 2 and len(clean) > 40:
        return {"Authorization": f"Bearer {clean}", "Accept": "application/json"}, {}
    return {"Accept": "application/json"}, {"api_key": clean}


def _fetch_tmdb_season_episodes(
    client: httpx.Client,
    imdb_id: str,
    season: int,
    tmdb_key: str,
) -> Dict[int, Dict[str, Any]]:
    id_cache_key = f"tmdb_id:{imdb_id}"
    cached_ids = _cache_get(_imdb_lookup_cache, id_cache_key)
    tmdb_id: Optional[int] = cached_ids.get("tmdb_id") if isinstance(cached_ids, dict) else None

    headers, base_params = _tmdb_request_args(tmdb_key)
    if tmdb_id is None and cached_ids is None:
        find_params = {**base_params, "external_source": "imdb_id"}
        resp = client.get(f"{_TMDB_API_BASE}/find/{imdb_id}", headers=headers, params=find_params)
        if resp.status_code == 200:
            data = resp.json() if resp.content else {}
            tv_results = data.get("tv_results") or []
            if tv_results and isinstance(tv_results[0], dict):
                raw_id = tv_results[0].get("id")
                if isinstance(raw_id, int) and raw_id > 0:
                    tmdb_id = raw_id
        _cache_set(
            _imdb_lookup_cache,
            id_cache_key,
            {"tmdb_id": tmdb_id},
            _CACHE_HIT_TTL_SEC if tmdb_id else _CACHE_MISS_TTL_SEC,
        )

    if not tmdb_id:
        return {}

    season_resp = client.get(
        f"{_TMDB_API_BASE}/tv/{tmdb_id}/season/{season}",
        headers=headers,
        params=base_params,
    )
    if season_resp.status_code != 200:
        return {}

    season_data = season_resp.json() if season_resp.content else {}
    episodes_raw = season_data.get("episodes") or []
    by_ep: Dict[int, Dict[str, Any]] = {}
    for ep in episodes_raw:
        if not isinstance(ep, dict):
            continue
        ep_num = ep.get("episode_number")
        if not isinstance(ep_num, int) or ep_num <= 0:
            continue
        still_path = ep.get("still_path")
        still_url = (
            f"{_TMDB_IMAGE_BASE}{still_path}"
            if isinstance(still_path, str) and still_path.startswith("/")
            else None
        )
        runtime = ep.get("runtime")
        runtime_min = int(runtime) if isinstance(runtime, (int, float)) and runtime > 0 else None
        air_date = ep.get("air_date")
        clean_air = air_date.strip() if isinstance(air_date, str) and air_date.strip() else None
        overview = ep.get("overview")
        clean_overview = overview.strip() if isinstance(overview, str) and overview.strip() else None
        name = ep.get("name")
        clean_name = name.strip() if isinstance(name, str) and name.strip() else None
        by_ep[ep_num] = {
            "season": season,
            "episode": ep_num,
            "title": clean_name,
            "overview": clean_overview,
            "runtime_minutes": runtime_min,
            "air_date": clean_air,
            "still_url": still_url,
            "source": "tmdb",
        }
    return by_ep


def _fetch_tvmaze_season_episodes(
    client: httpx.Client,
    imdb_id: str,
    season: int,
) -> Dict[int, Dict[str, Any]]:
    id_cache_key = f"tvmaze_id:{imdb_id}"
    cached_ids = _cache_get(_imdb_lookup_cache, id_cache_key)
    show_id: Optional[int] = cached_ids.get("tvmaze_id") if isinstance(cached_ids, dict) else None

    if show_id is None and cached_ids is None:
        resp = client.get(f"{_TVMAZE_API_BASE}/lookup/shows", params={"imdb": imdb_id})
        if resp.status_code == 200:
            data = resp.json() if resp.content else {}
            raw_id = data.get("id") if isinstance(data, dict) else None
            if isinstance(raw_id, int) and raw_id > 0:
                show_id = raw_id
        _cache_set(
            _imdb_lookup_cache,
            id_cache_key,
            {"tvmaze_id": show_id},
            _CACHE_HIT_TTL_SEC if show_id else _CACHE_MISS_TTL_SEC,
        )

    if not show_id:
        return {}

    eps_resp = client.get(f"{_TVMAZE_API_BASE}/shows/{show_id}/episodes")
    if eps_resp.status_code != 200:
        return {}

    episodes_raw = eps_resp.json() if eps_resp.content else []
    if not isinstance(episodes_raw, list):
        return {}

    by_ep: Dict[int, Dict[str, Any]] = {}
    for ep in episodes_raw:
        if not isinstance(ep, dict):
            continue
        if ep.get("season") != season:
            continue
        ep_num = ep.get("number")
        if not isinstance(ep_num, int) or ep_num <= 0:
            continue
        img = ep.get("image") if isinstance(ep.get("image"), dict) else {}
        still_url = img.get("medium") or img.get("original")
        if not isinstance(still_url, str) or not still_url.startswith("http"):
            still_url = None
        runtime = ep.get("runtime")
        runtime_min = int(runtime) if isinstance(runtime, (int, float)) and runtime > 0 else None
        airdate = ep.get("airdate")
        clean_air = airdate.strip() if isinstance(airdate, str) and airdate.strip() else None
        name = ep.get("name")
        clean_name = name.strip() if isinstance(name, str) and name.strip() else None
        by_ep[ep_num] = {
            "season": season,
            "episode": ep_num,
            "title": clean_name,
            "overview": _strip_html(ep.get("summary")),
            "runtime_minutes": runtime_min,
            "air_date": clean_air,
            "still_url": still_url,
            "source": "tvmaze",
        }
    return by_ep


def resolve_season_episode_metadata(
    subject_id: str,
    season: int,
    imdb_id: Optional[str] = None,
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
    include_stills_fallback: bool = True,
) -> Dict[str, Any]:
    """
    Returns enriched episode metadata + still URLs for `(imdb_id, season)`.
    Results are cached server-side to avoid unnecessary external calls.
    """
    norm_imdb = normalize_imdb_id(imdb_id)
    if not norm_imdb:
        return {
            "subject_id": str(subject_id),
            "season": season,
            "imdb_id": None,
            "source": None,
            "episodes": [],
        }

    cache_key = f"ep_meta:{norm_imdb}:{season}"
    cached = _cache_get(_episode_cache, cache_key)
    if cached is not None:
        return {
            **cached,
            "subject_id": str(subject_id),
        }

    tmdb_key = (os.getenv("TMDB_API_KEY") or "").strip()
    merged: Dict[int, Dict[str, Any]] = {}
    primary_source: Optional[str] = None

    def _run_season_fetch(client: httpx.Client) -> None:
        nonlocal primary_source
        if tmdb_key:
            try:
                tmdb_eps = _fetch_tmdb_season_episodes(client, norm_imdb, season, tmdb_key)
                if tmdb_eps:
                    merged.update(tmdb_eps)
                    primary_source = "tmdb"
            except Exception:
                pass

        # Fallback or fill gaps from TVMaze when TMDB is unavailable or lacks episode stills
        needs_tvmaze = (not merged) or (include_stills_fallback and any(not ep.get("still_url") for ep in merged.values()))
        if needs_tvmaze:
            try:
                tvmaze_eps = _fetch_tvmaze_season_episodes(client, norm_imdb, season)
                if tvmaze_eps:
                    if not merged:
                        merged.update(tvmaze_eps)
                        primary_source = "tvmaze"
                    else:
                        for ep_num, fallback_ep in tvmaze_eps.items():
                            existing = merged.get(ep_num)
                            if existing is None:
                                merged[ep_num] = fallback_ep
                            else:
                                if not existing.get("still_url") and fallback_ep.get("still_url"):
                                    existing["still_url"] = fallback_ep["still_url"]
                                if not existing.get("overview") and fallback_ep.get("overview"):
                                    existing["overview"] = fallback_ep["overview"]
                                if not existing.get("runtime_minutes") and fallback_ep.get("runtime_minutes"):
                                    existing["runtime_minutes"] = fallback_ep["runtime_minutes"]
                                if not existing.get("air_date") and fallback_ep.get("air_date"):
                                    existing["air_date"] = fallback_ep["air_date"]
            except Exception:
                pass

    if http_client_factory is not None:
        with http_client_factory() as client:
            _run_season_fetch(client)
    else:
        _run_season_fetch(_get_shared_enrichment_client())

    ordered = [merged[ep] for ep in sorted(merged.keys())]
    payload = {
        "subject_id": str(subject_id),
        "season": season,
        "imdb_id": norm_imdb,
        "source": primary_source,
        "episodes": ordered,
    }
    ttl = _CACHE_HIT_TTL_SEC if ordered else _CACHE_MISS_TTL_SEC
    _cache_set(_episode_cache, cache_key, payload, ttl)
    return payload


def _validate_runtime_minutes(raw_runtime: Any) -> Optional[int]:
    if isinstance(raw_runtime, bool):
        return None
    if isinstance(raw_runtime, (int, float)):
        val = int(raw_runtime)
        if 1 <= val <= 600:
            return val
    return None


def _lookup_tmdb_movie_runtime(
    client: httpx.Client,
    *,
    tmdb_key: str,
    imdb_id: Optional[str],
    tmdb_id: Optional[int],
    title: Optional[str],
    release_year: Optional[int],
) -> Optional[int]:
    headers, base_params = _tmdb_request_args(tmdb_key)
    resolved_tmdb_id: Optional[int] = tmdb_id if isinstance(tmdb_id, int) and tmdb_id > 0 else None

    if resolved_tmdb_id is None and imdb_id:
        id_cache_key = f"tmdb_movie_id:{imdb_id}"
        cached = _cache_get(_imdb_lookup_cache, id_cache_key)
        if isinstance(cached, dict):
            raw_cached = cached.get("tmdb_id")
            resolved_tmdb_id = raw_cached if isinstance(raw_cached, int) and raw_cached > 0 else None
        else:
            find_params = {**base_params, "external_source": "imdb_id"}
            resp = client.get(f"{_TMDB_API_BASE}/find/{imdb_id}", headers=headers, params=find_params)
            if resp.status_code == 200:
                data = resp.json() if resp.content else {}
                movie_results = data.get("movie_results") or []
                if movie_results and isinstance(movie_results[0], dict):
                    raw_id = movie_results[0].get("id")
                    if isinstance(raw_id, int) and raw_id > 0:
                        resolved_tmdb_id = raw_id
            _cache_set(
                _imdb_lookup_cache,
                id_cache_key,
                {"tmdb_id": resolved_tmdb_id},
                _CACHE_HIT_TTL_SEC if resolved_tmdb_id else _CACHE_MISS_TTL_SEC,
            )

    if resolved_tmdb_id is None and not imdb_id:
        norm_title = _normalize_match_title(title)
        if not norm_title or release_year is None or not (1888 <= release_year <= 2100):
            return None
        search_params = {
            **base_params,
            "query": title.strip(),
            "year": str(release_year),
            "include_adult": "false",
        }
        search_resp = client.get(f"{_TMDB_API_BASE}/search/movie", headers=headers, params=search_params)
        if search_resp.status_code != 200:
            return None
        search_data = search_resp.json() if search_resp.content else {}
        results = search_data.get("results") or []
        exact_candidate_ids: List[int] = []
        for entry in results:
            if not isinstance(entry, dict):
                continue
            cand_id = entry.get("id")
            if not isinstance(cand_id, int) or cand_id <= 0:
                continue
            cand_year = _extract_year(entry.get("release_date"))
            if cand_year != release_year:
                continue
            t1 = _normalize_match_title(entry.get("title"))
            t2 = _normalize_match_title(entry.get("original_title"))
            if norm_title in (t1, t2):
                exact_candidate_ids.append(cand_id)
        # Reject ambiguous multi-match candidates to avoid fabricating/mixing runtimes.
        unique_candidates = list(dict.fromkeys(exact_candidate_ids))
        if len(unique_candidates) != 1:
            return None
        resolved_tmdb_id = unique_candidates[0]

    if resolved_tmdb_id is None:
        return None

    detail_resp = client.get(
        f"{_TMDB_API_BASE}/movie/{resolved_tmdb_id}",
        headers=headers,
        params=base_params,
    )
    if detail_resp.status_code != 200:
        return None
    detail_data = detail_resp.json() if detail_resp.content else {}
    return _validate_runtime_minutes(detail_data.get("runtime"))


_shared_enrichment_client: Optional[Any] = None
_shared_enrichment_client_lock = threading.Lock()


def _get_shared_enrichment_client():
    global _shared_enrichment_client
    client = _shared_enrichment_client
    if client is not None and not getattr(client, "is_closed", False):
        return client
    with _shared_enrichment_client_lock:
        client = _shared_enrichment_client
        if client is not None and not getattr(client, "is_closed", False):
            return client
        httpx_mod = _get_httpx()
        client = httpx_mod.Client(
            timeout=5.0,
            follow_redirects=True,
            limits=httpx_mod.Limits(max_connections=16, max_keepalive_connections=8),
        )
        _shared_enrichment_client = client
        return client


def _movie_runtime_cache_key(
    *,
    title: Optional[str] = None,
    release_year: Optional[int] = None,
    imdb_id: Optional[str] = None,
    tmdb_id: Optional[int] = None,
    kind: str = "movie",
) -> Optional[str]:
    clean_kind = (kind or "movie").strip().lower()
    if clean_kind not in ("movie", "film", "movies"):
        return None

    norm_imdb = normalize_imdb_id(imdb_id)
    valid_tmdb = tmdb_id if isinstance(tmdb_id, int) and tmdb_id > 0 else None
    norm_title = _normalize_match_title(title)
    valid_year = release_year if isinstance(release_year, int) and 1888 <= release_year <= 2100 else None

    if norm_imdb:
        return f"movie_rt:imdb:{norm_imdb}"
    if valid_tmdb:
        return f"movie_rt:tmdb:{valid_tmdb}"
    if norm_title and valid_year is not None:
        return f"movie_rt:ty:{norm_title}:{valid_year}"
    return None


def get_cached_movie_runtime_minutes(
    *,
    title: Optional[str] = None,
    release_year: Optional[int] = None,
    imdb_id: Optional[str] = None,
    tmdb_id: Optional[int] = None,
    kind: str = "movie",
) -> Tuple[bool, Optional[int]]:
    """
    Fast lock-only synchronous lookup into `_movie_runtime_cache` (~0.01ms, zero network calls).
    Returns `(True, runtime_minutes_or_None)` on a fresh cache entry, or `(False, None)` on miss.
    """
    cache_key = _movie_runtime_cache_key(
        title=title,
        release_year=release_year,
        imdb_id=imdb_id,
        tmdb_id=tmdb_id,
        kind=kind,
    )
    if not cache_key:
        return False, None
    cached = _cache_get(_movie_runtime_cache, cache_key)
    if isinstance(cached, dict):
        return True, cached.get("runtime_minutes")
    return False, None


def resolve_movie_runtime_minutes(
    *,
    subject_id: str,
    title: Optional[str] = None,
    release_year: Optional[int] = None,
    imdb_id: Optional[str] = None,
    tmdb_id: Optional[int] = None,
    kind: str = "movie",
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> Optional[int]:
    """
    Strictly resolves verified movie runtime in minutes via TMDB using:
    1. IMDb ID or TMDB ID when available.
    2. Unambiguous exact normalized title + exact release year match.
    Never invents approximations and never applies to TV series or short dramas.
    """
    cache_key = _movie_runtime_cache_key(
        title=title,
        release_year=release_year,
        imdb_id=imdb_id,
        tmdb_id=tmdb_id,
        kind=kind,
    )
    if not cache_key:
        return None

    norm_imdb = normalize_imdb_id(imdb_id)
    valid_tmdb = tmdb_id if isinstance(tmdb_id, int) and tmdb_id > 0 else None
    valid_year = release_year if isinstance(release_year, int) and 1888 <= release_year <= 2100 else None

    cached = _cache_get(_movie_runtime_cache, cache_key)
    if isinstance(cached, dict):
        return cached.get("runtime_minutes")

    tmdb_key = (os.getenv("TMDB_API_KEY") or "").strip()
    if not tmdb_key:
        return None

    # Deduplicate concurrent lookups for the same cache key.
    is_owner = False
    with _cache_lock:
        existing_event = _in_flight_runtime_events.get(cache_key)
        if existing_event is None:
            existing_event = threading.Event()
            _in_flight_runtime_events[cache_key] = existing_event
            is_owner = True

    if not is_owner:
        existing_event.wait(timeout=6.0)
        after = _cache_get(_movie_runtime_cache, cache_key)
        return after.get("runtime_minutes") if isinstance(after, dict) else None

    runtime_minutes: Optional[int] = None
    try:
        if http_client_factory is not None:
            with http_client_factory() as client:
                runtime_minutes = _lookup_tmdb_movie_runtime(
                    client,
                    tmdb_key=tmdb_key,
                    imdb_id=norm_imdb,
                    tmdb_id=valid_tmdb,
                    title=title,
                    release_year=valid_year,
                )
        else:
            client = _get_shared_enrichment_client()
            runtime_minutes = _lookup_tmdb_movie_runtime(
                client,
                tmdb_key=tmdb_key,
                imdb_id=norm_imdb,
                tmdb_id=valid_tmdb,
                title=title,
                release_year=valid_year,
            )
    except Exception:
        runtime_minutes = None
    finally:
        ttl = _CACHE_HIT_TTL_SEC if runtime_minutes is not None else _CACHE_MISS_TTL_SEC
        _cache_set(_movie_runtime_cache, cache_key, {"runtime_minutes": runtime_minutes}, ttl)
        with _cache_lock:
            ev = _in_flight_runtime_events.pop(cache_key, None)
            if ev is not None:
                ev.set()

    return runtime_minutes


_DEFAULT_RESOLVE_MOVIE_RUNTIME_MINUTES = resolve_movie_runtime_minutes


def resolve_movie_runtimes_batch(
    items: List[Dict[str, Any]],
    *,
    max_items: int = 20,
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> Dict[str, Optional[int]]:
    """Bounded, deduplicated batch runtime lookup for movies lacking upstream duration."""
    deduped: List[Dict[str, Any]] = []
    seen_sids: set[str] = set()
    for raw in items:
        if not isinstance(raw, dict):
            continue
        sid = str(raw.get("subject_id") or "").strip()
        if not sid or sid in seen_sids:
            continue
        seen_sids.add(sid)
        deduped.append(raw)
        if len(deduped) >= max_items:
            break

    if not deduped:
        return {}

    def _resolve_one(entry: Dict[str, Any]) -> tuple[str, Optional[int]]:
        sid = str(entry["subject_id"]).strip()
        rt = resolve_movie_runtime_minutes(
            subject_id=sid,
            title=entry.get("title"),
            release_year=entry.get("release_year"),
            imdb_id=entry.get("imdb_id"),
            tmdb_id=entry.get("tmdb_id"),
            kind=str(entry.get("kind") or "movie"),
            http_client_factory=http_client_factory,
        )
        return sid, rt

    results: Dict[str, Optional[int]] = {}
    max_workers = min(4, len(deduped))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for sid, rt in pool.map(_resolve_one, deduped):
            results[sid] = rt
    return results


_origin_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}


def resolve_tmdb_origin_metadata(
    *,
    title: Optional[str] = None,
    release_year: Optional[int] = None,
    imdb_id: Optional[str] = None,
    tmdb_id: Optional[int] = None,
    kind: str = "movie",
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> Dict[str, Any]:
    """Best-effort optional TMDB origin metadata (original_language, production_countries, tmdb_id, imdb_id)
    for offline/background EI 3.0 catalog hydration. Never runs when TMDB_API_KEY is missing."""
    tmdb_key = (os.getenv("TMDB_API_KEY") or "").strip()
    if not tmdb_key:
        return {}
    norm_imdb = (imdb_id or "").strip() or None
    media_kind = "tv" if str(kind or "").strip().lower() in ("series", "tv", "tv_series", "show") else "movie"
    norm_title = _normalize_match_title(title) if title else ""
    valid_year = release_year if isinstance(release_year, int) and 1880 <= release_year <= 2100 else None
    valid_tmdb = tmdb_id if isinstance(tmdb_id, int) and tmdb_id > 0 else None

    if not norm_imdb and not valid_tmdb and not norm_title:
        return {}

    cache_key = f"origin:{media_kind}:{norm_imdb or ''}:{valid_tmdb or ''}:{norm_title}:{valid_year or ''}"
    cached = _cache_get(_origin_cache, cache_key)
    if isinstance(cached, dict):
        return cached

    out: Dict[str, Any] = {}
    try:
        headers, base_params = _tmdb_request_args(tmdb_key)

        def _fetch_origin(client: httpx.Client) -> None:
            nonlocal out
            resolved_id = valid_tmdb
            if not resolved_id and norm_imdb:
                r = client.get(f"{_TMDB_API_BASE}/find/{norm_imdb}", headers=headers, params={**base_params, "external_source": "imdb_id"})
                if r.status_code == 200 and r.content:
                    data = r.json()
                    bucket = data.get("tv_results" if media_kind == "tv" else "movie_results") or []
                    if bucket and isinstance(bucket[0], dict) and isinstance(bucket[0].get("id"), int):
                        resolved_id = bucket[0]["id"]
            if not resolved_id and norm_title:
                search_params = {**base_params, "query": title.strip()}
                if valid_year:
                    search_params["first_air_date_year" if media_kind == "tv" else "primary_release_year"] = valid_year
                r = client.get(f"{_TMDB_API_BASE}/search/{media_kind}", headers=headers, params=search_params)
                if r.status_code == 200 and r.content:
                    results = r.json().get("results") or []
                    for cand in results[:5]:
                        if not isinstance(cand, dict):
                            continue
                        cand_title = _normalize_match_title(cand.get("name") if media_kind == "tv" else cand.get("title"))
                        if cand_title == norm_title and isinstance(cand.get("id"), int):
                            resolved_id = cand["id"]
                            break
            if resolved_id:
                d_resp = client.get(
                    f"{_TMDB_API_BASE}/{media_kind}/{resolved_id}",
                    headers=headers,
                    params={**base_params, "append_to_response": "external_ids"},
                )
                if d_resp.status_code == 200 and d_resp.content:
                    d = d_resp.json()
                    orig_lang = str(d.get("original_language") or "").strip().lower()
                    prod_countries = [
                        str(c.get("iso_3166_1") or c.get("name") or "").strip().upper()
                        for c in (d.get("production_countries") or [])
                        if isinstance(c, dict) and (c.get("iso_3166_1") or c.get("name"))
                    ]
                    if not prod_countries:
                        prod_countries = [str(c).strip().upper() for c in (d.get("origin_country") or []) if str(c).strip()]
                    ext_ids = d.get("external_ids") if isinstance(d.get("external_ids"), dict) else {}
                    ext_imdb = str(d.get("imdb_id") or ext_ids.get("imdb_id") or norm_imdb or "").strip()
                    out = {
                        "original_language": orig_lang,
                        "production_countries": list(dict.fromkeys(prod_countries)),
                        "tmdb_id": str(resolved_id),
                        "imdb_id": ext_imdb,
                        "original_title": str(d.get("original_name") or d.get("original_title") or "").strip(),
                    }

        if http_client_factory is not None:
            with http_client_factory() as client:
                _fetch_origin(client)
        else:
            _fetch_origin(_get_shared_enrichment_client())
    except Exception:
        out = {}

    _cache_set(_origin_cache, cache_key, out, _CACHE_HIT_TTL_SEC if out else _CACHE_MISS_TTL_SEC)
    return out


_imdb_title_resolve_cache: Dict[str, tuple[float, Optional[str]]] = {}


def resolve_imdb_id_for_title(
    *,
    subject_id: str,
    title: Optional[str],
    release_year: Optional[int] = None,
    media_type: str = "tv",
    imdb_id: Optional[str] = None,
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> Optional[str]:
    """
    Resolve a verified IMDb ID (`tt...`) when upstream MovieBox details omit `imdbId`.
    Uses (1) supplied imdb_id, (2) EI 3.0 catalog record, (3) TMDB exact-title/year search,
    and (4) keyless TVMaze exact-title lookup for TV shows.
    """
    existing = normalize_imdb_id(imdb_id)
    if existing:
        return existing

    clean_sid = str(subject_id or "").strip()
    sid_cache_key = f"imdb_sid:{clean_sid}" if clean_sid else ""
    if sid_cache_key:
        cached_sid = _cache_get(_imdb_title_resolve_cache, sid_cache_key)
        if cached_sid is not None:
            return cached_sid or None

    if clean_sid:
        try:
            from ei.v3_repository import get_ei_v3_repository
            rec = get_ei_v3_repository().resolve_catalog_record(f"moviebox:{clean_sid}")
            if rec and rec.imdbId:
                cat_imdb = normalize_imdb_id(rec.imdbId)
                if cat_imdb:
                    _cache_set(_imdb_title_resolve_cache, sid_cache_key, cat_imdb, _CACHE_HIT_TTL_SEC)
                    return cat_imdb
        except Exception:
            pass

    search_title = _strip_title_suffixes(title) or str(title or "").strip()
    norm_title = _normalize_match_title(search_title)
    if not norm_title:
        return None

    mtype = "tv" if str(media_type or "").strip().lower() in ("tv", "series", "tv_series", "show") else "movie"
    valid_year = release_year if isinstance(release_year, int) and 1888 <= release_year <= 2100 else None
    cache_key = f"imdb_title:{mtype}:{norm_title}:{valid_year or ''}"
    cached = _cache_get(_imdb_title_resolve_cache, cache_key)
    if cached is not None:
        return cached or None

    resolved_imdb: Optional[str] = None
    try:
        origin = resolve_tmdb_origin_metadata(
            title=search_title,
            release_year=valid_year,
            kind="series" if mtype == "tv" else "movie",
            http_client_factory=http_client_factory,
        )
        resolved_imdb = normalize_imdb_id(origin.get("imdb_id")) if isinstance(origin, dict) else None
    except Exception:
        resolved_imdb = None

    if not resolved_imdb and mtype == "tv":
        try:
            def _fetch_tvmaze_imdb(client: httpx.Client):
                return client.get(
                    f"{_TVMAZE_API_BASE}/singlesearch/shows",
                    params={"q": search_title},
                )

            if http_client_factory is not None:
                with http_client_factory() as client:
                    resp = _fetch_tvmaze_imdb(client)
            else:
                resp = _fetch_tvmaze_imdb(_get_shared_enrichment_client())
            if resp.status_code == 200 and resp.content:
                    data = resp.json()
                    if isinstance(data, dict):
                        cand_title = _normalize_match_title(data.get("name"))
                        cand_year = _extract_year(data.get("premiered"))
                        title_ok = cand_title == norm_title
                        year_ok = valid_year is None or cand_year is None or abs(cand_year - valid_year) <= 2
                        ext = data.get("externals") if isinstance(data.get("externals"), dict) else {}
                        if title_ok and year_ok:
                            resolved_imdb = normalize_imdb_id(ext.get("imdb"))
        except Exception:
            resolved_imdb = None

    ttl = _CACHE_HIT_TTL_SEC if resolved_imdb else _CACHE_MISS_TTL_SEC
    _cache_set(_imdb_title_resolve_cache, cache_key, resolved_imdb or "", ttl)
    if sid_cache_key:
        _cache_set(_imdb_title_resolve_cache, sid_cache_key, resolved_imdb or "", ttl)
    return resolved_imdb


_person_metadata_cache: Dict[str, tuple[float, Any]] = {}
_WIKIPEDIA_SUMMARY_BASE = "https://en.wikipedia.org/api/rest_v1/page/summary"
_WIKIDATA_ITEMS_BASE = "https://www.wikidata.org/w/rest.php/wikibase/v1/entities/items"
_WIKIMEDIA_HEADERS = {"User-Agent": "LaterboxAPI/1.0 (https://laterbox.xyz)", "Accept": "application/json"}
_WIKIPEDIA_DATED_CREDIT_RE = re.compile(r"<i>([^<>]+)</i>(?:</span>)*\s*\(((?:18|19|20)\d{2})\)")
_SCREEN_OCCUPATION_RE = re.compile(r"\b(?:act(?:or|ress)|director|producer|screenwriter|filmmaker)\b", re.I)
_WIKIDATA_ID_RE = re.compile(r"Q[1-9]\d{0,14}")


def _person_credit_match_key(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", str(value or "")).casefold()
    return "".join(char for char in normalized if char.isalnum())


def _person_credit_type(value: Any) -> str:
    value = str(value or "").strip().lower()
    if value in ("movie", "film", "1"):
        return "movie"
    if value in ("series", "tv", "tv_series", "show", "2"):
        return "tv"
    return ""


def _dated_person_credits(titles: List[Dict[str, Any]]) -> set[Tuple[str, int, str]]:
    return {
        (title, year, _person_credit_type(credit.get("type")))
        for credit in titles
        if (year := _extract_year(str(credit.get("year") or ""))) is not None
        for field in ("title", "original_title")
        if (title := _person_credit_match_key(_strip_title_suffixes(credit.get(field))))
    }


def resolve_tmdb_person_metadata(name: str, titles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Resolve a person only when name and a dated catalogue credit agree."""
    api_key = (os.getenv("TMDB_API_KEY") or "").strip()
    normalized_name = _person_credit_match_key(name)
    if not api_key or not normalized_name:
        return {}

    credits = _dated_person_credits(titles)
    if not credits:
        return {}

    def matches_credit(credit: Dict[str, Any]) -> bool:
        media_type = _person_credit_type(credit.get("media_type"))
        if not media_type:
            return False
        title = _person_credit_match_key(_strip_title_suffixes(credit.get("title") or credit.get("name")))
        year = _extract_year(credit.get("release_date") or credit.get("first_air_date"))
        return bool(title and year and ((title, year, media_type) in credits or (title, year, "") in credits))

    cache_key = repr(("tmdb", normalized_name, sorted(credits)))
    cached = _cache_get(_person_metadata_cache, cache_key)
    if cached is not None:
        return cached

    result: Dict[str, Any] = {}
    client = _get_shared_enrichment_client()
    headers, params = _tmdb_request_args(api_key)
    try:
        search = client.get(
            f"{_TMDB_API_BASE}/search/person",
            headers=headers,
            params={**params, "query": name.strip(), "include_adult": "false"},
        )
        search.raise_for_status()
        namesakes = {
            candidate["id"]: candidate
            for candidate in search.json().get("results") or []
            if isinstance(candidate.get("id"), int) and _person_credit_match_key(candidate.get("name")) == normalized_name
        }
        if len(namesakes) > 5:
            return {}
        matched = []
        for person_id, candidate in namesakes.items():
            if any(matches_credit(credit) for credit in candidate.get("known_for") or []):
                matched.append(person_id)
            else:
                combined = client.get(
                    f"{_TMDB_API_BASE}/person/{person_id}/combined_credits", headers=headers, params=params,
                )
                combined.raise_for_status()
                filmography = combined.json()
                if any(matches_credit(credit) for role in ("cast", "crew") for credit in filmography.get(role) or []):
                    matched.append(person_id)
        if len(matched) == 1 and isinstance(matched[0], int):
            response = client.get(f"{_TMDB_API_BASE}/person/{matched[0]}", headers=headers, params=params)
            response.raise_for_status()
            person = response.json()
            height = person.get("height_cm") or person.get("height")
            try:
                height_cm = int(str(height).lower().removesuffix("cm").strip())
            except ValueError:
                height_cm = 0
            result = {
                "biography": str(person.get("biography") or "").strip()[:6000] or None,
                "birthday": person.get("birthday"),
                "deathday": person.get("deathday"),
                "place_of_birth": person.get("place_of_birth"),
                "height_cm": height_cm if 50 <= height_cm <= 260 else None,
                "source": "TMDB",
            }
    except Exception:
        return {}
    _cache_set(_person_metadata_cache, cache_key, result, _CACHE_HIT_TTL_SEC if result else _CACHE_MISS_TTL_SEC)
    return result


def _wikimedia_json(client: Any, url: str) -> Any:
    response = client.get(url, headers=_WIKIMEDIA_HEADERS, timeout=3.0)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    return response.json()


def _wikidata_claim(claims: Dict[str, Any], property_id: str) -> Any:
    for rank in ("preferred", "normal"):
        values = [
            claim["value"]["content"] for claim in claims.get(property_id, [])
            if claim.get("rank") == rank and claim.get("value", {}).get("type") == "value"
        ]
        if values:
            return values[0] if all(value == values[0] for value in values) else None
    return None


def _wikidata_date(claim: Any) -> Optional[str]:
    if not isinstance(claim, dict) or claim.get("precision") != 11:
        return None
    match = re.fullmatch(r"\+(\d{4}-\d{2}-\d{2})T00:00:00Z", claim.get("time") or "")
    return match[1] if match else None


def _tvmaze_confirms_person(
    client: Any, name: str, birthday: Optional[str], credits: set[Tuple[str, int, str]],
) -> bool:
    tv_credits = {(title, year) for title, year, kind in credits if kind == "tv"}
    if not birthday or not tv_credits:
        return False
    response = client.get(f"{_TVMAZE_API_BASE}/search/people", params={"q": name}, timeout=3.0)
    response.raise_for_status()
    people = [
        person for entry in response.json()
        if (person := entry.get("person")) and isinstance(person.get("id"), int)
        and _person_credit_match_key(person.get("name")) == _person_credit_match_key(name)
    ]
    if not 0 < len(people) <= 5:
        return False

    matched = []
    for person in people:
        response = client.get(
            f"{_TVMAZE_API_BASE}/people/{person['id']}/castcredits", params={"embed": "show"}, timeout=3.0,
        )
        response.raise_for_status()
        shows = [entry.get("_embedded", {}).get("show") or {} for entry in response.json()]
        if any(
            (_person_credit_match_key(show.get("name")), _extract_year(show.get("premiered"))) in tv_credits
            for show in shows
        ):
            matched.append(person)
    return len(matched) == 1 and matched[0].get("birthday") == birthday


def _wikimedia_person_metadata(name: str, credits: set[Tuple[str, int, str]]) -> Dict[str, Any]:
    client = _get_shared_enrichment_client()
    article = quote("_".join(name.split()), safe="")
    summary = _wikimedia_json(client, f"{_WIKIPEDIA_SUMMARY_BASE}/{article}")
    if not isinstance(summary, dict) or summary.get("type") != "standard":
        return {}
    if _person_credit_match_key(summary.get("title")) != _person_credit_match_key(name):
        return {}
    biography = str(summary.get("extract") or "").strip()
    if not biography or not _SCREEN_OCCUPATION_RE.search(summary.get("description") or ""):
        return {}

    # Two distinct dated works in the article lead can establish a film actor's identity.
    # For television, a unique cast-credit match with the same full birth date also works.
    article_credits = {
        (_person_credit_match_key(html.unescape(title)), int(year))
        for title, year in _WIKIPEDIA_DATED_CREDIT_RE.findall(summary.get("extract_html") or "")
    }
    verified = len({title for title, year, _ in credits if (title, year) in article_credits}) >= 2
    item_id = summary.get("wikibase_item") or ""
    item_url = f"{_WIKIDATA_ITEMS_BASE}/{item_id}" if _WIKIDATA_ID_RE.fullmatch(item_id) else None
    http_error = _get_httpx().HTTPError
    claims = {}
    if item_url:
        try:
            claims = _wikimedia_json(client, f"{item_url}/statements") or {}
        except (http_error, ValueError):
            pass
    birthday = _wikidata_date(_wikidata_claim(claims, "P569"))
    if not verified and not _tvmaze_confirms_person(client, name, birthday, credits):
        return {}

    place_of_birth = None
    birth_place_id = _wikidata_claim(claims, "P19")
    if isinstance(birth_place_id, str) and _WIKIDATA_ID_RE.fullmatch(birth_place_id):
        try:
            label = _wikimedia_json(client, f"{_WIKIDATA_ITEMS_BASE}/{birth_place_id}/labels/en")
            if isinstance(label, str):
                place_of_birth = label
        except (http_error, ValueError):
            pass

    height_cm = None
    height = _wikidata_claim(claims, "P2048")
    if isinstance(height, dict):
        unit = str(height.get("unit") or "").rsplit("/", 1)[-1]
        multiplier = {"Q11573": 100, "Q174728": 1}.get(unit)
        if multiplier is not None:
            try:
                value = float(height.get("amount")) * multiplier
                if 50 <= value <= 260:
                    height_cm = round(value)
            except (TypeError, ValueError):
                pass

    deathday = _wikidata_date(_wikidata_claim(claims, "P570"))
    return {
        "biography": biography[:6000],
        "birthday": birthday,
        "deathday": deathday,
        "place_of_birth": place_of_birth,
        "height_cm": height_cm,
        "source": "Wikipedia and Wikidata" if any((birthday, deathday, place_of_birth, height_cm)) else "Wikipedia",
        "source_url": f"https://en.wikipedia.org/wiki/{article}",
        "biography_license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    }


def resolve_person_metadata(
    name: str, titles: List[Dict[str, Any]], *, tmdb_title_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Use a verified TMDB profile or a credit-verified Wikimedia biography."""
    normalized_name = _person_credit_match_key(name)
    credits = _dated_person_credits(titles)
    if not normalized_name:
        return {}

    tmdb_titles = titles if credits or not tmdb_title_hint else [tmdb_title_hint]
    tmdb = resolve_tmdb_person_metadata(name, tmdb_titles)
    if tmdb.get("biography") or not credits:
        return tmdb

    cache_key = repr(("wikimedia", normalized_name, sorted(credits)))
    cached = _cache_get(_person_metadata_cache, cache_key)
    if cached is None:
        try:
            cached = _wikimedia_person_metadata(name, credits)
        except (_get_httpx().HTTPError, AttributeError, KeyError, TypeError, ValueError):
            return tmdb
        _cache_set(_person_metadata_cache, cache_key, cached, _CACHE_HIT_TTL_SEC if cached else _CACHE_MISS_TTL_SEC)
    return cached or tmdb
