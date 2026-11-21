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
from typing import Any, Callable, Dict, Optional

import httpx

_IMDB_RE = re.compile(r"^tt\d{5,12}$", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_TMDB_API_BASE = "https://api.themoviedb.org/3"
_TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
_TVMAZE_API_BASE = "https://api.tvmaze.com"

_CACHE_HIT_TTL_SEC = 6 * 3600
_CACHE_MISS_TTL_SEC = 15 * 60
_MAX_CACHE_ENTRIES = 512

_cache_lock = threading.Lock()
_episode_cache: Dict[str, tuple[float, Dict[str, Any]]] = {}
_imdb_lookup_cache: Dict[str, tuple[float, Dict[str, Optional[int]]]] = {}


def normalize_imdb_id(raw: Optional[str]) -> Optional[str]:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().lower()
    if _IMDB_RE.match(cleaned):
        return cleaned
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

    def _default_client() -> httpx.Client:
        return httpx.Client(timeout=8.0, follow_redirects=True)

    factory = http_client_factory or _default_client
    with factory() as client:
        if tmdb_key:
            try:
                tmdb_eps = _fetch_tmdb_season_episodes(client, norm_imdb, season, tmdb_key)
                if tmdb_eps:
                    merged.update(tmdb_eps)
                    primary_source = "tmdb"
            except Exception:
                pass

        # Fallback or fill gaps from TVMaze when TMDB is unavailable or lacks episode stills
        needs_tvmaze = not merged or any(not ep.get("still_url") for ep in merged.values())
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
