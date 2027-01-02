"""Unified Catalog Ingestion, Selective Detail Hydration, Async Gemini Enrichment & Stream Availability Service."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import logging
import math
import os
import random
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

import metadata_enrichment
from ei import v3_catalog, v3_regional
from ei.v3_models import (
    AdminCatalogSyncRequestV3,
    AdminCatalogSyncResponseV3,
    CatalogRecordV3,
    CatalogSyncCursorV3,
)
from ei.v3_repository import get_ei_v3_repository
from gateway import GatewayError, GatewayErrorKind, GatewayRequestOptions, TaskPriority, get_model_gateway
from runtime_env import is_serverless_runtime

logger = logging.getLogger("moviebox.ei.v3_ingestion")


class _CatalogEnrichmentOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    themes: List[str] = Field(default_factory=list, max_length=10)
    narrativeCharacteristics: List[str] = Field(default_factory=list, max_length=10)
    keywords: List[str] = Field(default_factory=list, max_length=14)
    franchiseStem: str = Field(default="", max_length=96)
    briefSummary: str = Field(default="", max_length=600)
    originalLanguage: str = Field(default="", max_length=48)
    productionCountries: List[str] = Field(default_factory=list, max_length=6)
    cinemaIndustryClusters: List[str] = Field(default_factory=list, max_length=4)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _coerce_enrichment_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        for lf, lim in (
            ("themes", 10),
            ("narrativeCharacteristics", 10),
            ("keywords", 14),
            ("productionCountries", 6),
            ("cinemaIndustryClusters", 4),
        ):
            raw_list = out.get(lf)
            if isinstance(raw_list, list):
                out[lf] = [str(x).strip() for x in raw_list if x is not None and str(x).strip()][:lim]
        for sf, lim in (("franchiseStem", 96), ("briefSummary", 600), ("originalLanguage", 48)):
            if out.get(sf) is None:
                out[sf] = ""
            else:
                out[sf] = str(out[sf]).strip()[:lim]
        try:
            conf = float(out.get("confidence", 0.75))
            out["confidence"] = max(0.0, min(1.0, conf)) if math.isfinite(conf) else 0.75
        except (TypeError, ValueError):
            out["confidence"] = 0.75
        return out


CATALOG_SWEEP_SLICES: Tuple[Dict[str, Any], ...] = (
    {"label": "home", "channelId": 0, "sort": "ForYou", "genre": None, "country": None, "maxPages": 1},
    # Core broad discovery across movies & series
    {"label": "movies_popular", "channelId": 1, "sort": "ForYou", "genre": None, "country": None, "maxPages": 25},
    {"label": "movies_top_rated", "channelId": 1, "sort": "Rating", "genre": None, "country": None, "maxPages": 20},
    {"label": "movies_newest", "channelId": 1, "sort": "Latest", "genre": None, "country": None, "maxPages": 15},
    {"label": "series_popular", "channelId": 2, "sort": "ForYou", "genre": None, "country": None, "maxPages": 25},
    {"label": "series_top_rated", "channelId": 2, "sort": "Rating", "genre": None, "country": None, "maxPages": 20},
    {"label": "series_newest", "channelId": 2, "sort": "Latest", "genre": None, "country": None, "maxPages": 15},
    # Genre breadth across movies & series
    {"label": "movies_action", "channelId": 1, "sort": "ForYou", "genre": "Action", "country": None, "maxPages": 8},
    {"label": "movies_thriller", "channelId": 1, "sort": "ForYou", "genre": "Thriller", "country": None, "maxPages": 8},
    {"label": "movies_scifi", "channelId": 1, "sort": "ForYou", "genre": "Sci-Fi", "country": None, "maxPages": 8},
    {"label": "movies_drama", "channelId": 1, "sort": "ForYou", "genre": "Drama", "country": None, "maxPages": 8},
    {"label": "movies_comedy", "channelId": 1, "sort": "ForYou", "genre": "Comedy", "country": None, "maxPages": 8},
    {"label": "movies_horror", "channelId": 1, "sort": "ForYou", "genre": "Horror", "country": None, "maxPages": 6},
    {"label": "movies_romance", "channelId": 1, "sort": "ForYou", "genre": "Romance", "country": None, "maxPages": 6},
    {"label": "movies_animation", "channelId": 1, "sort": "ForYou", "genre": "Animation", "country": None, "maxPages": 8},
    {"label": "movies_crime", "channelId": 1, "sort": "ForYou", "genre": "Crime", "country": None, "maxPages": 6},
    {"label": "movies_fantasy", "channelId": 1, "sort": "ForYou", "genre": "Fantasy", "country": None, "maxPages": 6},
    {"label": "movies_documentary", "channelId": 1, "sort": "ForYou", "genre": "Documentary", "country": None, "maxPages": 4},
    {"label": "series_drama", "channelId": 2, "sort": "ForYou", "genre": "Drama", "country": None, "maxPages": 8},
    {"label": "series_crime", "channelId": 2, "sort": "ForYou", "genre": "Crime", "country": None, "maxPages": 8},
    {"label": "series_comedy", "channelId": 2, "sort": "ForYou", "genre": "Comedy", "country": None, "maxPages": 8},
    {"label": "series_scifi", "channelId": 2, "sort": "ForYou", "genre": "Sci-Fi", "country": None, "maxPages": 6},
    {"label": "series_animation", "channelId": 2, "sort": "ForYou", "genre": "Animation", "country": None, "maxPages": 8},
    {"label": "series_romance", "channelId": 2, "sort": "ForYou", "genre": "Romance", "country": None, "maxPages": 6},
    {"label": "series_mystery", "channelId": 2, "sort": "ForYou", "genre": "Mystery", "country": None, "maxPages": 6},
    # Regional / language slices (sort="ForYou" avoids MovieBox's empty country+Hottest quirk)
    {"label": "series_south_korea", "channelId": 2, "sort": "ForYou", "genre": None, "country": "South Korea", "maxPages": 10},
    {"label": "movies_south_korea", "channelId": 1, "sort": "ForYou", "genre": None, "country": "South Korea", "maxPages": 8},
    {"label": "series_japan", "channelId": 2, "sort": "ForYou", "genre": None, "country": "Japan", "maxPages": 10},
    {"label": "movies_japan", "channelId": 1, "sort": "ForYou", "genre": None, "country": "Japan", "maxPages": 8},
    {"label": "movies_nigeria", "channelId": 1, "sort": "ForYou", "genre": None, "country": "Nigeria", "maxPages": 10},
    {"label": "series_nigeria", "channelId": 2, "sort": "ForYou", "genre": None, "country": "Nigeria", "maxPages": 6},
    {"label": "movies_india", "channelId": 1, "sort": "ForYou", "genre": None, "country": "India", "maxPages": 10},
    {"label": "series_india", "channelId": 2, "sort": "ForYou", "genre": None, "country": "India", "maxPages": 6},
    {"label": "series_china", "channelId": 2, "sort": "ForYou", "genre": None, "country": "China", "maxPages": 8},
    {"label": "movies_china", "channelId": 1, "sort": "ForYou", "genre": None, "country": "China", "maxPages": 6},
    {"label": "series_thailand", "channelId": 2, "sort": "ForYou", "genre": None, "country": "Thailand", "maxPages": 6},
    {"label": "movies_thailand", "channelId": 1, "sort": "ForYou", "genre": None, "country": "Thailand", "maxPages": 5},
    {"label": "movies_uk", "channelId": 1, "sort": "ForYou", "genre": None, "country": "United Kingdom", "maxPages": 6},
    {"label": "series_uk", "channelId": 2, "sort": "ForYou", "genre": None, "country": "United Kingdom", "maxPages": 6},
    {"label": "movies_spain", "channelId": 1, "sort": "ForYou", "genre": None, "country": "Spain", "maxPages": 5},
    {"label": "series_spain", "channelId": 2, "sort": "ForYou", "genre": None, "country": "Spain", "maxPages": 5},
    {"label": "movies_france", "channelId": 1, "sort": "ForYou", "genre": None, "country": "France", "maxPages": 5},
    {"label": "series_turkey", "channelId": 2, "sort": "ForYou", "genre": None, "country": "Turkey", "maxPages": 6},
    {"label": "movies_philippines", "channelId": 1, "sort": "ForYou", "genre": None, "country": "Philippines", "maxPages": 5},
)


class _ProviderCircuitState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.consecutive_failures: int = 0
        self.cooldown_until_mono: float = 0.0
        self.last_request_mono: float = 0.0
        self.rate_limited_count: int = 0
        self.server_error_count: int = 0

    def reset(self) -> None:
        with self._lock:
            self.consecutive_failures = 0
            self.cooldown_until_mono = 0.0
            self.last_request_mono = 0.0
            self.rate_limited_count = 0
            self.server_error_count = 0

    def is_circuit_open(self) -> bool:
        with self._lock:
            return time.monotonic() < self.cooldown_until_mono

    def cooldown_remaining_sec(self) -> float:
        with self._lock:
            return max(0.0, self.cooldown_until_mono - time.monotonic())

    def record_success(self) -> None:
        with self._lock:
            self.consecutive_failures = 0

    def record_failure(self, *, status_code: Optional[int], retry_after_sec: Optional[float] = None, max_failures: int = 4) -> None:
        with self._lock:
            self.consecutive_failures += 1
            if status_code == 429:
                self.rate_limited_count += 1
            elif status_code is not None and status_code >= 500:
                self.server_error_count += 1
            if retry_after_sec and retry_after_sec > 0:
                self.cooldown_until_mono = max(self.cooldown_until_mono, time.monotonic() + min(120.0, retry_after_sec))
            elif self.consecutive_failures >= max_failures:
                backoff = min(90.0, 5.0 * (2 ** min(4, self.consecutive_failures - max_failures)))
                self.cooldown_until_mono = max(
                    self.cooldown_until_mono,
                    time.monotonic() + backoff + random.uniform(0.2, 1.2),
                )

    async def pace_async(self, min_interval_sec: float = 0.15) -> None:
        if min_interval_sec <= 0:
            return
        delay = 0.0
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_request_mono
            if elapsed < min_interval_sec:
                delay = (min_interval_sec - elapsed) + random.uniform(0.0, 0.05)
                self.last_request_mono = now + delay
            else:
                self.last_request_mono = now
        if delay > 0:
            await asyncio.sleep(min(delay, 2.0))


_circuit_lock = threading.Lock()
_circuit_by_provider: Dict[str, _ProviderCircuitState] = {}
_inflight_stream_checks: Set[str] = set()
_inflight_stream_lock = threading.Lock()


def get_provider_circuit(provider_id: str = "moviebox") -> _ProviderCircuitState:
    with _circuit_lock:
        key = provider_id.strip().lower() or "moviebox"
        st = _circuit_by_provider.get(key)
        if st is None:
            st = _ProviderCircuitState()
            _circuit_by_provider[key] = st
        return st


def reset_ingestion_state_for_testing() -> None:
    with _circuit_lock:
        _circuit_by_provider.clear()
    with _inflight_stream_lock:
        _inflight_stream_checks.clear()


def _classify_exception(exc: Exception) -> Tuple[Optional[int], bool, str, Optional[float]]:
    """Returns (status_code, is_transient, category, retry_after_sec)."""
    if isinstance(exc, HTTPException):
        code = int(exc.status_code)
        ra_raw = None
        err_headers = getattr(exc, "headers", None)
        if isinstance(err_headers, dict):
            ra_raw = err_headers.get("Retry-After")
        ra_val: Optional[float] = None
        if ra_raw:
            try:
                ra_val = float(ra_raw)
            except ValueError:
                ra_val = None
        detail_low = str(exc.detail or "").lower()
        if code == 429:
            return code, True, "rate_limited", ra_val or 15.0
        if code in (404, 410):
            return code, False, "not_found", None
        if code in (401, 403, 451) or "region blocked" in detail_low:
            return code, True, "auth_or_region", None
        if code >= 500:
            return code, True, f"upstream_{code}", ra_val
        return code, True, f"http_{code}", None
    return None, True, type(exc).__name__[:48], None


_STREAM_OUTCOME_LOCK = threading.Lock()
_STREAM_OUTCOME_COOLDOWN: Dict[Tuple[str, str, Optional[bool], bool], float] = {}
_STREAM_OUTCOME_COOLDOWN_SEC = max(10.0, float(os.environ.get("LATERBOX_EI_V3_STREAM_OUTCOME_COOLDOWN_SEC", "600.0") or 600.0))
_STREAM_OUTCOME_MAX_ENTRIES = 1024
_stream_outcome_skipped_count = 0


def reset_stream_outcome_cooldown_for_testing() -> None:
    global _stream_outcome_skipped_count
    with _STREAM_OUTCOME_LOCK:
        _STREAM_OUTCOME_COOLDOWN.clear()
        _stream_outcome_skipped_count = 0


def get_stream_outcome_stats() -> Dict[str, Any]:
    with _STREAM_OUTCOME_LOCK:
        return {
            "cooldownSec": _STREAM_OUTCOME_COOLDOWN_SEC,
            "trackedKeys": len(_STREAM_OUTCOME_COOLDOWN),
            "skippedCount": _stream_outcome_skipped_count,
        }


def is_passive_stream_observation_enabled() -> bool:
    """Disable passive stream-outcome background observation on serverless by default.

    On cold serverless isolates, resolving a provider item triggers loading all 8 catalog
    shard manifests (multiple Firestore reads + Pydantic validations) after the response.
    Opt in explicitly via LATERBOX_ENABLE_PASSIVE_STREAM_OBSERVATION=1 if desired.
    """
    raw = os.environ.get("LATERBOX_ENABLE_PASSIVE_STREAM_OBSERVATION", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    from runtime_env import is_serverless_runtime

    return not is_serverless_runtime()


def observe_stream_outcome_safely(
    subject_id: str,
    *,
    playable: Optional[bool],
    failure_category: str = "",
    transient: bool = False,
    fallback_dub_subject_id: Optional[str] = None,
    provider_id: str = "moviebox",
) -> None:
    """Non-blocking background helper hooked into /api/stream/{subject_id}."""
    global _stream_outcome_skipped_count
    if not is_passive_stream_observation_enabled():
        with _STREAM_OUTCOME_LOCK:
            _stream_outcome_skipped_count += 1
        return
    try:
        key = (provider_id, subject_id, playable, transient)
        now = time.monotonic()
        with _STREAM_OUTCOME_LOCK:
            exp = _STREAM_OUTCOME_COOLDOWN.get(key, 0.0)
            if now < exp:
                _stream_outcome_skipped_count += 1
                return
            if len(_STREAM_OUTCOME_COOLDOWN) >= _STREAM_OUTCOME_MAX_ENTRIES:
                oldest = min(_STREAM_OUTCOME_COOLDOWN, key=lambda k: _STREAM_OUTCOME_COOLDOWN[k])
                _STREAM_OUTCOME_COOLDOWN.pop(oldest, None)
            _STREAM_OUTCOME_COOLDOWN[key] = now + _STREAM_OUTCOME_COOLDOWN_SEC
        repo = get_ei_v3_repository()
        repo.record_provider_stream_outcome(
            provider_id,
            subject_id,
            playable=playable,
            failure_category=failure_category,
            transient=transient,
        )
        if playable is True and fallback_dub_subject_id and fallback_dub_subject_id != subject_id:
            repo.record_provider_stream_outcome(
                provider_id,
                fallback_dub_subject_id,
                playable=True,
                failure_category="",
                transient=False,
            )
    except Exception as exc:
        logger.debug("Stream outcome observation skipped: %s", type(exc).__name__)


async def _default_fetch_home() -> Any:
    import api

    return await asyncio.to_thread(api._get_home_payload_cached)


async def _default_fetch_filter(
    channel_id: int,
    page: int,
    per_page: int,
    sort: str,
    genre: Optional[str],
    country: Optional[str] = None,
) -> Any:
    import api

    return await asyncio.to_thread(
        api._fetch_filter_catalogue,
        channel_id=channel_id,
        page=page,
        per_page=per_page,
        sort=sort,
        genre=genre,
        country=country,
    )


async def _default_fetch_detail(subject_id: str) -> Any:
    import api

    return await asyncio.to_thread(api._get_engine().get_details, subject_id)


async def _default_check_stream(
    subject_id: str,
    *,
    season: int = 0,
    episode: int = 0,
    detail_path: Optional[str] = None,
) -> Dict[str, Any]:
    import api

    return await asyncio.to_thread(
        api._get_engine().resolve_streams_with_dub_fallback,
        subject_id,
        season=season,
        episode=episode,
        detail_path=detail_path,
    )


async def spot_verify_catalog_streams(
    candidates: Sequence[CatalogRecordV3],
    *,
    max_checks: int = 3,
    provider_id: str = "moviebox",
    stream_checker: Optional[Callable[..., Any]] = None,
) -> Dict[str, int]:
    """Bounded, lock-deduplicated stream verification for top UNKNOWN/expired candidates."""
    stats = {"checked": 0, "playable": 0, "unavailable": 0, "transientErrors": 0}
    if max_checks <= 0 or not candidates:
        return stats

    policy = get_model_gateway().get_policy()
    if not policy.streamVerificationEnabled:
        return stats

    circuit = get_provider_circuit(provider_id)
    if circuit.is_circuit_open():
        return stats

    if stream_checker is None and os.environ.get("PYTEST_CURRENT_TEST"):
        import api

        eng = api._get_engine()
        res_fn = getattr(eng, "resolve_streams_with_dub_fallback", None)
        http_fn = getattr(eng, "_http_get", None)
        if (
            getattr(res_fn, "__func__", None) is api.MovieBoxEngine.resolve_streams_with_dub_fallback
            and getattr(http_fn, "__func__", None) is api.MovieBoxEngine._http_get
        ):
            return stats

    repo = get_ei_v3_repository()
    checker = stream_checker or _default_check_stream
    now_ms = int(time.time() * 1000)
    ttl_ms = int(max(60, policy.streamVerificationTtlSec) * 1000)

    to_check: List[Tuple[CatalogRecordV3, str, Optional[str]]] = []
    for rec in candidates:
        pres = rec.providers.get(provider_id)
        if pres is None or not (pres.catalogAvailable and pres.providerAvailable):
            continue
        is_fresh = pres.streamVerifiedAtMs > 0 and (now_ms - pres.streamVerifiedAtMs) < ttl_ms
        if is_fresh and pres.streamStatus != "UNKNOWN":
            continue
        to_check.append((rec, pres.providerItemId, pres.detailPath or None))
        if len(to_check) >= max_checks:
            break

    for rec, item_id, detail_path in to_check:
        if circuit.is_circuit_open():
            break
        inflight_key = f"{provider_id}:{item_id}"
        with _inflight_stream_lock:
            if inflight_key in _inflight_stream_checks:
                continue
            _inflight_stream_checks.add(inflight_key)

        try:
            await circuit.pace_async(0.12)
            se = 1 if rec.contentType == "series" else 0
            ep = 1 if se == 1 else 0
            res = await checker(item_id, season=se, episode=ep, detail_path=detail_path)
            streams = res.get("streams") if isinstance(res, dict) else []
            stats["checked"] += 1
            if isinstance(streams, list) and len(streams) > 0:
                circuit.record_success()
                repo.record_provider_stream_outcome(provider_id, item_id, playable=True)
                stats["playable"] += 1
            else:
                # Confirmed empty -> immediate UNAVAILABLE; clean empty probe -> counts toward 2-failure threshold (24h TTL)
                confirmed_unavail = bool(isinstance(res, dict) and res.get("confirmed_unavailable", False))
                updated_rec = repo.record_provider_stream_outcome(
                    provider_id,
                    item_id,
                    playable=False,
                    failure_category="no_streams" if confirmed_unavail else "empty_probe",
                    transient=False,
                )
                updated_pres = updated_rec.providers.get(provider_id) if updated_rec is not None else None
                if confirmed_unavail or (updated_pres is not None and updated_pres.streamStatus == "UNAVAILABLE"):
                    stats["unavailable"] += 1
        except Exception as exc:
            code, transient, category, ra = _classify_exception(exc)
            circuit.record_failure(status_code=code, retry_after_sec=ra)
            stats["checked"] += 1
            if transient:
                stats["transientErrors"] += 1
            else:
                stats["unavailable"] += 1
            repo.record_provider_stream_outcome(
                provider_id,
                item_id,
                playable=False if not transient else None,
                failure_category=category,
                transient=transient,
            )
        finally:
            with _inflight_stream_lock:
                _inflight_stream_checks.discard(inflight_key)

    return stats


def _extract_grounding_sources(raw_payload: Optional[Dict[str, Any]], model_name: str) -> List[str]:
    sources: List[str] = [f"gemini:{model_name}"] if model_name else []
    if not isinstance(raw_payload, dict):
        return sources
    cands = raw_payload.get("candidates")
    if not isinstance(cands, list) or not cands or not isinstance(cands[0], dict):
        return sources
    meta = cands[0].get("groundingMetadata")
    if not isinstance(meta, dict):
        return sources
    chunks = meta.get("groundingChunks")
    if not isinstance(chunks, list):
        return sources
    for ch in chunks[:6]:
        if isinstance(ch, dict):
            web = ch.get("web")
            if isinstance(web, dict) and web.get("uri"):
                sources.append(str(web["uri"])[:200])
    return list(dict.fromkeys(sources))[:12]


async def enrich_catalog_records_selective(
    *,
    max_items: int = 4,
    deadline_mono: Optional[float] = None,
) -> Dict[str, int]:
    """Selectively enriches high-value/incomplete catalog titles using Gemini Flash Lite."""
    stats = {"enriched": 0, "failed": 0}
    if max_items <= 0:
        return stats

    gateway = get_model_gateway()
    policy = gateway.get_policy()
    adapter = gateway._adapters.get("google_gemini")
    if not policy.geminiCatalogEnrichmentEnabled or adapter is None or not adapter.is_configured():
        return stats

    repo = get_ei_v3_repository()
    all_recs = repo.list_all_catalog_records(include_unavailable=False)
    now_ms = int(time.time() * 1000)
    min_pop = float(getattr(policy, "catalogEnrichmentMinPopularity", 0.0) or 0.0)
    refresh_ms = max(3600_000, int(getattr(policy, "catalogEnrichmentRefreshSec", 604800) or 604800) * 1000)

    def _is_eligible(r: CatalogRecordV3) -> bool:
        if r.enrichmentStatus == "FAILED" and r.enrichmentAttempts >= 3:
            return False
        if r.enrichmentStatus == "COMPLETED":
            return r.enrichedAtMs > 0 and (now_ms - r.enrichedAtMs) >= refresh_ms
        if min_pop > 0 and (r.popularityScore > 0.0 or r.imdbRating is not None):
            score_proxy = max(r.popularityScore, r.imdbRating or 0.0)
            if score_proxy < min_pop and r.hydrationStatus != "COMPLETE":
                return False
        return True

    candidates = [r for r in all_recs if _is_eligible(r)]
    if not candidates:
        return stats

    # Prioritize records with synopsis/details or high popularity and missing/pending enrichment
    candidates.sort(
        key=lambda r: (
            1 if r.hydrationStatus == "COMPLETE" else 0,
            1 if not r.themes else 0,
            1 if not r.originalLanguageCode else 0,
            r.popularityScore,
            r.imdbRating or 0.0,
        ),
        reverse=True,
    )
    selected = candidates[:max_items]
    updated_batch: List[CatalogRecordV3] = []
    use_grounding = bool(policy.catalogWebSearchGroundingEnabled)

    for rec in selected:
        if deadline_mono is not None and time.monotonic() > deadline_mono - 2.0:
            break
        prompt = (
            "Enrich this catalog item with structured thematic, narrative, tone, franchise, and verified regional origin metadata "
            "(originalLanguage, productionCountries as ISO-3166-1 alpha-2 codes, cinemaIndustryClusters such as K_DRAMA, NOLLYWOOD, "
            "BOLLYWOOD, HOLLYWOOD, ANIME, KOREAN_CINEMA, JAPANESE_CINEMA, TURKISH_DRAMA, EUROPEAN_CINEMA) "
            "using the provided metadata fields only (plus grounding only if enabled). "
            "Never treat dubbed audio tracks as original production language and do NOT invent unverified country/language guesses or stream links.\n"
            f"Title: {rec.title}\n"
            f"OriginalTitle: {rec.originalTitle or rec.title}\n"
            f"Type: {rec.contentType} | Year: {rec.releaseYear or 'unknown'} | "
            f"ExistingOrigin: {rec.originalLanguageCode or rec.language or 'unknown'} / {', '.join(rec.productionCountries) or rec.country or 'unknown'}\n"
            f"Genres: {', '.join(rec.genres) or 'none'}\n"
            f"Cast/Creators: {', '.join([*rec.directors, *rec.creators, *rec.cast][:6]) or 'unknown'}\n"
            f"Synopsis: {rec.synopsis[:600] or 'unavailable'}\n"
        )
        try:
            gw_res = await gateway.generate_structured(
                options=GatewayRequestOptions(
                    task="catalogue_enrichment",
                    priority=TaskPriority.CATALOGUE_BACKGROUND,
                    cacheKey=f"cat_enrich:{rec.canonicalId}:{rec.metadataVersion or '1'}",
                    cacheTtlSec=3600,
                    useGoogleSearchGrounding=use_grounding,
                ),
                contents=[{"role": "user", "parts": [{"text": prompt}]}],
                system_instruction=(
                    "You are a concise structured film and TV metadata analyst. Return valid JSON with keys: "
                    "themes (list of strings), narrativeCharacteristics (list of strings), keywords (list of strings), "
                    "franchiseStem (string), briefSummary (string), originalLanguage (string), "
                    "productionCountries (list of ISO-3166-1 alpha-2 codes), cinemaIndustryClusters (list of strings), "
                    "confidence (number 0..1)."
                ),
                response_schema_model=_CatalogEnrichmentOutput,
                temperature=0.15,
                max_output_tokens=480,
            )
            if not isinstance(gw_res.parsedJson, dict):
                continue
            parsed = _CatalogEnrichmentOutput.model_validate(gw_res.parsedJson)
            copy = rec.model_copy(deep=True)
            if parsed.themes:
                copy.themes = list(dict.fromkeys([*copy.themes, *[t.strip() for t in parsed.themes if t.strip()]]))[:16]
            if parsed.narrativeCharacteristics:
                copy.narrativeCharacteristics = list(
                    dict.fromkeys(
                        [*copy.narrativeCharacteristics, *[n.strip() for n in parsed.narrativeCharacteristics if n.strip()]]
                    )
                )[:16]
            if parsed.keywords:
                copy.keywords = list(
                    dict.fromkeys([*copy.keywords, *[k.strip() for k in parsed.keywords if k.strip()]])
                )[:24]
            if parsed.franchiseStem.strip() and not copy.franchiseStem:
                copy.franchiseStem = parsed.franchiseStem.strip().lower()[:96]
            if not copy.synopsis and parsed.briefSummary.strip():
                copy.synopsis = parsed.briefSummary.strip()[:600]

            if parsed.originalLanguage.strip() and not copy.originalLanguageCode:
                ol_code, ol_name = v3_regional.normalize_language_value(parsed.originalLanguage)
                if ol_code:
                    copy.originalLanguageCode = ol_code
                    copy.originalLanguageName = ol_name or copy.originalLanguageName
                    if not copy.language:
                        copy.language = ol_name or ol_code
                    if "gemini_enrichment" not in copy.regionalOriginSources:
                        copy.regionalOriginSources = [*copy.regionalOriginSources, "gemini_enrichment"][:8]
                    copy.regionalOriginConfidence = max(copy.regionalOriginConfidence, min(0.8, float(parsed.confidence)))

            if parsed.productionCountries and not copy.productionCountries:
                norm_countries = v3_regional.normalize_countries(parsed.productionCountries)
                if norm_countries:
                    copy.productionCountries = norm_countries
                    if not copy.country:
                        copy.country = ", ".join(norm_countries)[:64]

            if parsed.cinemaIndustryClusters or (copy.originalLanguageCode or copy.productionCountries):
                clusters, cl_conf, cl_sources = v3_regional.classify_cinema_industries(
                    original_language_code=copy.originalLanguageCode,
                    production_countries=copy.productionCountries,
                    content_type=copy.contentType,
                    genres=copy.genres,
                    keywords=copy.keywords,
                    title=copy.title,
                    synopsis=copy.synopsis,
                )
                for raw_cl in parsed.cinemaIndustryClusters:
                    clean_cl = raw_cl.strip().upper().replace("-", "_").replace(" ", "_")
                    if clean_cl and clean_cl not in clusters and clean_cl in v3_regional.ALL_CINEMA_INDUSTRY_CLUSTERS:
                        clusters.append(clean_cl)
                if clusters:
                    copy.cinemaIndustryClusters = clusters[:6]
                copy.regionalOriginConfidence = round(max(copy.regionalOriginConfidence, cl_conf), 3)
                for s in cl_sources:
                    if s not in copy.regionalOriginSources:
                        copy.regionalOriginSources = [*copy.regionalOriginSources, s][:8]

            copy.metadataConfidence = max(copy.metadataConfidence, float(parsed.confidence))
            copy.enrichmentStatus = "COMPLETED"
            copy.enrichmentAttempts += 1
            copy.enrichedAtMs = int(time.time() * 1000)
            copy.enrichmentModel = gw_res.model
            copy.enrichmentError = ""
            copy.enrichmentSources = _extract_grounding_sources(gw_res.rawPayload, gw_res.model)
            # Recompute metadataVersion so embeddings refresh incrementally
            copy.metadataVersion = v3_catalog._compute_metadata_version(
                title=copy.title,
                synopsis=copy.synopsis,
                genres=copy.genres,
                themes=copy.themes,
                narrative_characteristics=copy.narrativeCharacteristics,
                keywords=copy.keywords,
                cast=copy.cast,
                directors=copy.directors,
                creators=copy.creators,
                content_type=copy.contentType,
                release_year=copy.releaseYear,
                country=copy.country,
                language=copy.language,
                imdb_rating=copy.imdbRating,
                episode_count=copy.episodeCount,
                original_language_code=copy.originalLanguageCode,
                production_countries=copy.productionCountries,
                cinema_industry_clusters=copy.cinemaIndustryClusters,
                audio_languages=copy.audioLanguages,
                subtitle_languages=copy.subtitleLanguages,
            )
            updated_batch.append(copy)
            stats["enriched"] += 1
        except GatewayError as gw_exc:
            if gw_exc.kind in (
                GatewayErrorKind.RATE_LIMITED,
                GatewayErrorKind.QUOTA_EXHAUSTED,
                GatewayErrorKind.BUDGET_EXCEEDED,
                GatewayErrorKind.PAUSED,
                GatewayErrorKind.CIRCUIT_OPEN,
                GatewayErrorKind.SERVER_ERROR,
                GatewayErrorKind.TIMEOUT,
                GatewayErrorKind.NETWORK_ERROR,
            ):
                break
            copy = rec.model_copy(deep=True)
            copy.enrichmentStatus = "FAILED"
            copy.enrichmentAttempts += 1
            copy.enrichmentError = f"GatewayError:{gw_exc.kind.value}"[:120]
            updated_batch.append(copy)
            stats["failed"] += 1
        except Exception as exc:
            copy = rec.model_copy(deep=True)
            copy.enrichmentStatus = "FAILED"
            copy.enrichmentAttempts += 1
            copy.enrichmentError = type(exc).__name__[:120]
            updated_batch.append(copy)
            stats["failed"] += 1

    if updated_batch:
        repo.upsert_catalog_records(updated_batch)
    return stats


def backfill_deterministic_regional_metadata(*, max_records: int = 5000) -> int:
    """Zero-API-call deterministic backfill upgrading existing catalog records missing
    originalLanguageCode, normalized ISO country codes, or cinemaIndustryClusters."""
    repo = get_ei_v3_repository()
    all_records = repo.list_all_catalog_records(include_unavailable=True)
    if not all_records:
        return 0

    changed: List[CatalogRecordV3] = []
    for rec in all_records:
        needs_lang = not (rec.originalLanguageCode or "").strip()
        needs_cluster = not rec.cinemaIndustryClusters
        needs_iso_country = any(len(c.strip()) > 2 for c in (rec.productionCountries or ()))
        if not (needs_lang or needs_cluster or needs_iso_country):
            continue

        raw_stub: Dict[str, Any] = {
            "productionCountries": list(rec.productionCountries) if rec.productionCountries else None,
            "country": rec.country,
            "originalLanguageCode": rec.originalLanguageCode or None,
            "originalLanguage": rec.originalLanguageName or None,
            "language": rec.language or None,
            "originalTitle": rec.originalTitle or None,
            "audioLanguages": list(rec.audioLanguages),
            "subtitleLanguages": list(rec.subtitleLanguages),
        }
        reg = v3_regional.extract_regional_and_track_metadata(
            raw_stub,
            content_type=rec.contentType or rec.format or "movie",
            title=rec.title,
            synopsis=rec.synopsis,
            genres=list(rec.genres),
            keywords=list(rec.keywords),
        )
        new_lang = reg["originalLanguageCode"] or rec.originalLanguageCode
        new_lang_name = reg["originalLanguageName"] or rec.originalLanguageName
        new_countries = reg["productionCountries"] or list(rec.productionCountries)
        new_clusters = reg["cinemaIndustryClusters"] or list(rec.cinemaIndustryClusters)
        if (
            new_lang == rec.originalLanguageCode
            and new_countries == list(rec.productionCountries)
            and new_clusters == list(rec.cinemaIndustryClusters)
        ):
            continue

        updated = rec.model_copy(deep=True)
        updated.originalLanguageCode = new_lang
        updated.originalLanguageName = new_lang_name
        updated.language = reg["legacyLanguage"] or updated.language
        updated.productionCountries = new_countries
        if reg["legacyCountry"]:
            updated.country = reg["legacyCountry"]
        updated.cinemaIndustryClusters = new_clusters
        updated.regionalOriginConfidence = max(updated.regionalOriginConfidence, reg["regionalOriginConfidence"])
        updated.regionalOriginSources = list(
            dict.fromkeys([*updated.regionalOriginSources, *reg["regionalOriginSources"]])
        )[:8]
        updated.metadataVersion = v3_catalog._compute_metadata_version(
            title=updated.title,
            synopsis=updated.synopsis,
            genres=updated.genres,
            themes=updated.themes,
            narrative_characteristics=updated.narrativeCharacteristics,
            keywords=updated.keywords,
            cast=updated.cast,
            directors=updated.directors,
            creators=updated.creators,
            content_type=updated.contentType or updated.format or "movie",
            release_year=updated.releaseYear,
            country=updated.country,
            language=updated.language,
            imdb_rating=updated.imdbRating,
            episode_count=updated.episodeCount,
            original_language_code=updated.originalLanguageCode,
            production_countries=updated.productionCountries,
            cinema_industry_clusters=updated.cinemaIndustryClusters,
            audio_languages=updated.audioLanguages,
            subtitle_languages=updated.subtitleLanguages,
        )
        changed.append(updated)
        if len(changed) >= max_records:
            break

    if not changed:
        return 0
    return repo.upsert_catalog_records(changed)


async def run_catalog_sync_cycle(
    request: Optional[AdminCatalogSyncRequestV3] = None,
    *,
    fetch_home: Optional[Callable[[], Any]] = None,
    fetch_filter: Optional[Callable[..., Any]] = None,
    fetch_detail: Optional[Callable[[str], Any]] = None,
    check_stream: Optional[Callable[..., Any]] = None,
    time_budget_sec: Optional[float] = None,
) -> AdminCatalogSyncResponseV3:
    """Runs one bounded, resumable MovieBox catalog sweep + selective hydration + enrichment + embedding cycle."""
    req = request or AdminCatalogSyncRequestV3()
    repo = get_ei_v3_repository()
    policy = get_model_gateway().get_policy()
    if not policy.catalogIndexingEnabled:
        return AdminCatalogSyncResponseV3(
            ok=True,
            stoppedEarlyReason="catalog_indexing_disabled",
            status=repo.get_catalog_sync_state(),
            indexStats=repo.get_catalog_index_stats(),
        )

    owner_id = f"sync_{uuid.uuid4().hex[:10]}"
    lock_ttl = 55.0 if is_serverless_runtime() else 120.0
    acquired, current_state = repo.try_acquire_catalog_sync_lock(owner_id, ttl_sec=lock_ttl)
    if not acquired:
        return AdminCatalogSyncResponseV3(
            ok=True,
            alreadyRunning=True,
            stoppedEarlyReason="lock_held",
            status=current_state,
            indexStats=repo.get_catalog_index_stats(),
        )

    t_start = time.monotonic()
    max_budget = 24.0 if is_serverless_runtime() else 90.0
    default_budget = 20.0 if is_serverless_runtime() else 50.0
    budget = min(max_budget, float(time_budget_sec if time_budget_sec is not None else default_budget))
    deadline = t_start + max(3.0, budget)
    circuit = get_provider_circuit("moviebox")

    home_fn = fetch_home or _default_fetch_home
    filter_fn = fetch_filter or _default_fetch_filter
    detail_fn = fetch_detail or _default_fetch_detail

    # Inspect whether a custom test filter_fn accepts a 6th `country` argument
    _filter_accepts_country = True
    if fetch_filter is not None:
        try:
            sig = inspect.signature(fetch_filter)
            params = list(sig.parameters.values())
            _filter_accepts_country = (
                "country" in sig.parameters
                or any(p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params)
                or len(params) >= 6
            )
        except Exception:
            _filter_accepts_country = False

    state = current_state.model_copy(deep=True)
    if req.resetCursor:
        state.cursor = CatalogSyncCursorV3()

    pages_processed = 0
    titles_discovered = 0
    titles_updated = 0
    details_hydrated = 0
    enriched_count = 0
    embedded_count = 0
    streams_checked = 0
    stopped_reason = ""

    max_pages = req.maxPages if req.maxPages is not None else policy.catalogSweepPagesPerInvocation
    max_hydrate = req.maxHydrateItems if req.maxHydrateItems is not None else policy.hydrationMaxItemsPerInvocation
    max_enrich = req.maxEnrichItems if req.maxEnrichItems is not None else policy.catalogEnrichmentMaxPerInvocation
    max_embed = req.maxEmbedItems if req.maxEmbedItems is not None else policy.embeddingMaxPerInvocation
    max_streams = req.maxVerifyStreams if req.maxVerifyStreams is not None else policy.streamVerificationCronBudget

    slices = list(CATALOG_SWEEP_SLICES)
    targeted_categories = False
    saved_global_cursor: Optional[CatalogSyncCursorV3] = None
    if req.categories:
        wanted = {c.strip().lower() for c in req.categories if c.strip()}
        filtered_slices = [s for s in slices if str(s["label"]).lower() in wanted]
        if filtered_slices:
            targeted_categories = True
            saved_global_cursor = state.cursor.model_copy(deep=True)
            slices = filtered_slices
            state.cursor.sliceIndex = 0
            state.cursor.page = 1

    try:
        # 0. Zero-API-call deterministic regional/language backfill on local SQLite (idempotent, fast)
        if repo.is_local_sqlite_backed():
            try:
                backfilled = backfill_deterministic_regional_metadata(max_records=5000)
                if backfilled > 0:
                    titles_updated += backfilled
                    logger.info("EI deterministic regional backfill updated %d records", backfilled)
            except Exception as bf_exc:
                logger.debug("Deterministic regional backfill skipped: %s", type(bf_exc).__name__)

        # 1. Bounded Resumable Catalog Discovery Sweep
        skipped_invalid_slices = 0
        while pages_processed < max_pages:
            if time.monotonic() > deadline - 3.5:
                stopped_reason = "time_budget"
                break
            if circuit.is_circuit_open():
                stopped_reason = "provider_rate_limited"
                state.status = "RATE_LIMITED"
                break

            idx = state.cursor.sliceIndex % len(slices)
            sl = slices[idx]
            label = str(sl["label"])
            channel_id = int(sl["channelId"])
            sort = str(sl["sort"])
            genre = sl["genre"]
            country = sl.get("country")
            slice_max_pages = int(sl["maxPages"])

            state.cursor.categoryLabel = label
            state.cursor.channelId = channel_id
            state.cursor.sort = sort
            state.cursor.genre = genre

            try:
                await circuit.pace_async(0.18)
                if channel_id == 0:
                    payload = await home_fn()
                    has_more = False
                elif _filter_accepts_country and country is not None:
                    payload = await filter_fn(channel_id, state.cursor.page, 24, sort, genre, country)
                    has_more = bool(isinstance(payload, dict) and payload.get("has_more", True))
                else:
                    payload = await filter_fn(channel_id, state.cursor.page, 24, sort, genre)
                    has_more = bool(isinstance(payload, dict) and payload.get("has_more", True))
                circuit.record_success()
            except Exception as exc:
                code, _, _, ra = _classify_exception(exc)
                # Never let a deterministic 400/404/410 slice validation error wedge the sweep cursor forever.
                if code in (400, 404, 410):
                    state.failedJobsCount += 1
                    state.lastError = f"sweep_skip_{code}:{label}"
                    logger.warning("Skipping invalid EI sweep slice %s (HTTP %s): %s", label, code, exc)
                    next_idx = idx + 1
                    if next_idx >= len(slices):
                        next_idx = 0
                        state.cursor.completedFullCycleCount += 1
                    state.cursor.sliceIndex = next_idx
                    state.cursor.page = 1
                    state.cursor.lastPageSignature = ""
                    skipped_invalid_slices += 1
                    if skipped_invalid_slices >= len(slices):
                        stopped_reason = f"all_slices_invalid:{code}"
                        break
                    continue
                circuit.record_failure(status_code=code, retry_after_sec=ra)
                state.retryCount += 1
                if code == 429:
                    state.upstream429Count += 1
                    stopped_reason = "upstream_429"
                    state.status = "RATE_LIMITED"
                elif code is not None and code >= 500:
                    state.upstream5xxCount += 1
                    stopped_reason = f"upstream_{code}"
                else:
                    state.failedJobsCount += 1
                    stopped_reason = f"sweep_error:{type(exc).__name__}"
                state.lastError = stopped_reason
                break

            records = v3_catalog.extract_catalog_records_from_payload(payload, default_country=country)
            sig = hashlib.sha256(
                "|".join(sorted(r.mediaKey for r in records)).encode("utf-8")
            ).hexdigest()[:16] if records else ""

            if records and sig != state.cursor.lastPageSignature:
                up = repo.upsert_catalog_records(records)
                titles_discovered += len(records)
                titles_updated += up
                state.titlesDiscoveredTotal += len(records)
                state.titlesUpdatedTotal += up

            pages_processed += 1
            state.pagesProcessedTotal += 1
            advance_slice = (
                channel_id == 0
                or not records
                or not has_more
                or sig == state.cursor.lastPageSignature
                or state.cursor.page >= slice_max_pages
            )
            state.cursor.lastPageSignature = sig
            if advance_slice:
                next_idx = idx + 1
                if next_idx >= len(slices):
                    next_idx = 0
                    if not targeted_categories:
                        state.cursor.completedFullCycleCount += 1
                state.cursor.sliceIndex = next_idx
                state.cursor.page = 1
                state.cursor.lastPageSignature = ""
            else:
                state.cursor.page += 1

            if not targeted_categories:
                repo.save_catalog_sync_state(state)

        # 2. Selective Detail Hydration (incomplete high-priority titles)
        if req.hydrateDetails and max_hydrate > 0 and not circuit.is_circuit_open():
            all_recs = repo.list_all_catalog_records(include_unavailable=False)
            now_ms = int(time.time() * 1000)
            cooldown_ms = max(60_000, int(getattr(policy, "hydrationCooldownSec", 900) or 900) * 1000)
            to_hydrate = [
                r
                for r in all_recs
                if "moviebox" in r.providers
                and (
                    r.hydrationStatus == "BASIC"
                    or (r.contentType == "series" and not r.seasons)
                    or not r.synopsis
                )
                and r.hydrationAttempts < 3
                and (r.lastHydrationAttemptAtMs == 0 or (now_ms - r.lastHydrationAttemptAtMs) > cooldown_ms)
            ]
            to_hydrate.sort(
                key=lambda r: (1 if r.hydrationStatus == "BASIC" else 0, r.popularityScore, r.imdbRating or 0.0),
                reverse=True,
            )
            for rec in to_hydrate[:max_hydrate]:
                if time.monotonic() > deadline - 3.0 or circuit.is_circuit_open():
                    if not stopped_reason:
                        stopped_reason = "time_budget" if time.monotonic() > deadline - 3.0 else "provider_rate_limited"
                    break
                pres = rec.providers["moviebox"]
                try:
                    await circuit.pace_async(0.18)
                    detail_payload = await detail_fn(pres.providerItemId)
                    circuit.record_success()
                    extracted = v3_catalog.extract_catalog_records_from_payload(detail_payload)
                    matched_target = False
                    if extracted:
                        for item in extracted:
                            if item.titleId == pres.providerItemId:
                                matched_target = True
                                item.hydrationAttempts = rec.hydrationAttempts + 1
                                item.lastHydrationAttemptAtMs = int(time.time() * 1000)
                                item.lastHydrationError = ""
                                # Optional non-blocking TMDB origin enrichment if still missing or low confidence
                                if (
                                    (not item.originalLanguageCode or not item.productionCountries)
                                    and time.monotonic() < deadline - 4.0
                                ):
                                    try:
                                        tmdb_origin = await metadata_enrichment.resolve_tmdb_origin_metadata(
                                            title=item.title,
                                            tmdb_id=item.tmdbId or rec.tmdbId,
                                            imdb_id=item.imdbId or rec.imdbId,
                                            content_type=item.contentType,
                                            release_year=item.releaseYear or rec.releaseYear,
                                        )
                                        if tmdb_origin:
                                            t_lang = tmdb_origin.get("original_language")
                                            if t_lang and not item.originalLanguageCode:
                                                c_code, c_name = v3_regional.normalize_language_value(t_lang)
                                                if c_code:
                                                    item.originalLanguageCode = c_code
                                                    item.originalLanguageName = c_name or item.originalLanguageName
                                                    if not item.language:
                                                        item.language = c_name or c_code
                                            t_countries = tmdb_origin.get("production_countries") or tmdb_origin.get("origin_country")
                                            if t_countries and not item.productionCountries:
                                                item.productionCountries = v3_regional.normalize_countries(t_countries)
                                                if item.productionCountries and not item.country:
                                                    item.country = ", ".join(item.productionCountries)[:64]
                                            if tmdb_origin.get("tmdb_id") and not item.tmdbId:
                                                item.tmdbId = str(tmdb_origin["tmdb_id"])[:64]
                                            cl_list, cl_conf, cl_sources = v3_regional.classify_cinema_industries(
                                                original_language_code=item.originalLanguageCode,
                                                production_countries=item.productionCountries,
                                                content_type=item.contentType,
                                                genres=item.genres,
                                                keywords=item.keywords,
                                                title=item.title,
                                                synopsis=item.synopsis,
                                            )
                                            if cl_list:
                                                item.cinemaIndustryClusters = list(
                                                    dict.fromkeys([*item.cinemaIndustryClusters, *cl_list])
                                                )[:6]
                                            item.regionalOriginConfidence = round(
                                                max(item.regionalOriginConfidence, cl_conf, 0.85 if t_lang else 0.75),
                                                3,
                                            )
                                            for s in ["tmdb_origin", *cl_sources]:
                                                if s not in item.regionalOriginSources:
                                                    item.regionalOriginSources = [*item.regionalOriginSources, s][:8]
                                            item.metadataVersion = v3_catalog._compute_metadata_version(
                                                title=item.title,
                                                synopsis=item.synopsis,
                                                genres=item.genres,
                                                themes=item.themes,
                                                narrative_characteristics=item.narrativeCharacteristics,
                                                keywords=item.keywords,
                                                cast=item.cast,
                                                directors=item.directors,
                                                creators=item.creators,
                                                content_type=item.contentType,
                                                release_year=item.releaseYear,
                                                country=item.country,
                                                language=item.language,
                                                imdb_rating=item.imdbRating,
                                                episode_count=item.episodeCount,
                                                original_language_code=item.originalLanguageCode,
                                                production_countries=item.productionCountries,
                                                cinema_industry_clusters=item.cinemaIndustryClusters,
                                                audio_languages=item.audioLanguages,
                                                subtitle_languages=item.subtitleLanguages,
                                            )
                                    except Exception:
                                        pass
                        repo.upsert_catalog_records(extracted)
                        details_hydrated += 1
                        state.detailsHydratedTotal += 1
                    if not extracted or not matched_target:
                        empty_copy = rec.model_copy(deep=True)
                        empty_copy.hydrationAttempts += 1
                        empty_copy.lastHydrationAttemptAtMs = int(time.time() * 1000)
                        empty_copy.lastHydrationError = "empty_detail_payload"
                        repo.upsert_catalog_records([empty_copy])
                except Exception as exc:
                    code, _, cat, ra = _classify_exception(exc)
                    circuit.record_failure(status_code=code, retry_after_sec=ra)
                    if code == 429:
                        state.upstream429Count += 1
                    elif code is not None and code >= 500:
                        state.upstream5xxCount += 1
                    else:
                        state.failedJobsCount += 1
                    failed_copy = rec.model_copy(deep=True)
                    failed_copy.hydrationAttempts += 1
                    failed_copy.lastHydrationAttemptAtMs = int(time.time() * 1000)
                    failed_copy.lastHydrationError = cat[:120]
                    repo.upsert_catalog_records([failed_copy])

        # 3. Async Selective Gemini Catalog Enrichment
        if req.runEnrichment and max_enrich > 0 and time.monotonic() < deadline - 2.5:
            enr_res = await enrich_catalog_records_selective(max_items=max_enrich, deadline_mono=deadline)
            enriched_count = enr_res["enriched"]

        # 4. Incremental Embeddings Backfill
        if req.runEmbeddings and max_embed > 0 and time.monotonic() < deadline - 2.0:
            embedded_count = await v3_catalog.backfill_catalog_embeddings(
                max_items=max_embed,
                include_outdated=True,
            )

        # 5. Bounded Stream Availability Spot-Verification (prioritize unverified popular/fresh non-CAM titles)
        if req.verifyStreams and max_streams > 0 and time.monotonic() < deadline - 1.5 and not circuit.is_circuit_open():
            verify_pool: List[CatalogRecordV3] = []
            if repo.is_local_sqlite_backed():
                idx_entries = repo.get_catalog_scoring_index(include_unavailable=True) or []
                now_verify_ms = int(time.time() * 1000)
                eligible_idx = [
                    e
                    for e in idx_entries
                    if not e.hasPlayable
                    and not e.isCam
                    and not v3_catalog.is_unreleased_release_date(e.releaseDate, e.releaseYear)
                    and (
                        e.hasUnknown
                        or (e.unavailableRetryAfterMs > 0 and now_verify_ms >= e.unavailableRetryAfterMs)
                    )
                ]
                eligible_idx.sort(
                    key=lambda e: (
                        1 if e.hasUnknown else 0,
                        1 if e.hydrationStatus == "COMPLETE" else 0,
                        e.popularityScore,
                        e.imdbRating or 0.0,
                    ),
                    reverse=True,
                )
                target_cids = [e.canonicalId for e in eligible_idx[: max_streams * 3]]
                hydrated_map = repo.get_catalog_records_by_ids(target_cids)
                verify_pool = [hydrated_map[cid] for cid in target_cids if cid in hydrated_map]
            else:
                verify_pool = sorted(
                    repo.list_all_catalog_records(include_unavailable=False),
                    key=lambda r: (
                        0 if any(p.streamStatus == "PLAYABLE" for p in r.providers.values()) else 1,
                        r.popularityScore,
                        r.imdbRating or 0.0,
                    ),
                    reverse=True,
                )[: max_streams * 3]
            sv = await spot_verify_catalog_streams(
                verify_pool,
                max_checks=max_streams,
                stream_checker=check_stream,
            )
            streams_checked = sv["checked"]

        all_now = repo.list_all_catalog_records(include_unavailable=True)
        state.pendingHydrationCount = sum(1 for r in all_now if r.hydrationStatus == "BASIC")
        state.enrichedCompletedCount = sum(1 for r in all_now if r.enrichmentStatus == "COMPLETED")
        state.enrichedPendingCount = sum(1 for r in all_now if r.enrichmentStatus == "PENDING")
        state.enrichedFailedCount = sum(1 for r in all_now if r.enrichmentStatus == "FAILED")
        state.embeddedCount = sum(1 for r in all_now if r.embedding256 is not None)
        state.lastRunLatencyMs = int((time.monotonic() - t_start) * 1000)
        if state.status != "RATE_LIMITED":
            if stopped_reason:
                state.status = "PARTIAL"
                made_progress = bool(
                    pages_processed > 0
                    or details_hydrated > 0
                    or enriched_count > 0
                    or embedded_count > 0
                    or streams_checked > 0
                )
                if stopped_reason == "time_budget" and made_progress:
                    # Normal bounded checkpoint: record progress freshness and clear error string
                    # so admin dashboards do not mistake a healthy incremental run for a stale failure.
                    state.lastSuccessfulSyncAtMs = int(time.time() * 1000)
                    state.lastError = ""
                else:
                    state.lastError = stopped_reason
            else:
                state.status = "COMPLETED"
                state.lastSuccessfulSyncAtMs = int(time.time() * 1000)
                state.lastError = ""
    except BaseException as exc:
        if state.status == "RUNNING":
            state.status = "FAILED"
            state.lastError = f"{type(exc).__name__}"
        state.lastRunLatencyMs = int((time.monotonic() - t_start) * 1000)
        raise
    finally:
        if saved_global_cursor is not None:
            state.cursor = saved_global_cursor
        saved_state = repo.release_catalog_sync_lock(owner_id, final_state=state)

    return AdminCatalogSyncResponseV3(
        ok=True,
        alreadyRunning=False,
        stoppedEarlyReason=stopped_reason,
        pagesProcessed=pages_processed,
        titlesDiscovered=titles_discovered,
        titlesUpdated=titles_updated,
        detailsHydrated=details_hydrated,
        enrichedCount=enriched_count,
        embeddedCount=embedded_count,
        streamsVerified=streams_checked,
        latencyMs=int((time.monotonic() - t_start) * 1000),
        status=saved_state,
        indexStats=repo.get_catalog_index_stats(),
    )
