"""Segment timestamp resolver: validates episode numbering, enforces bounds/confidence, caches, and isolates providers."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import service as config_service
import metadata_enrichment
from segments.models import (
    MatchClassification,
    ProviderAttribution,
    SegmentMarker,
    SegmentProvider,
    SegmentType,
    SegmentsResponse,
)
from segments.providers import (
    INTRODB_ATTRIBUTION,
    INTRODB_LICENSE_ID,
    INTRODB_LICENSE_URL,
    INTRODB_PROVIDER_NAME,
    INTRODB_SOURCE_URL,
    ProviderCircuitBreaker,
    ProviderFetchResult,
    ProviderRateLimitedError,
    ProviderTransientError,
    SKIPDB_ATTRIBUTION,
    SKIPDB_LICENSE_ID,
    SKIPDB_LICENSE_URL,
    SKIPDB_PROVIDER_NAME,
    SKIPDB_SOURCE_URL,
    fetch_introdb_segments,
    fetch_skipdb_segments,
)

logger = logging.getLogger("laterbox_segments_resolver")

MIN_CONFIDENCE = 0.50
AUTO_SEEK_MIN_CONFIDENCE = 0.75
MIN_SEGMENT_DURATION_MS = 3_000
MAX_SEGMENT_DURATION_MS = 600_000
MAX_OUTRO_SEGMENT_DURATION_MS = 960_000
DURATION_END_CLAMP_TOLERANCE_MS = 2_000
DURATION_END_REJECT_TOLERANCE_MS = 15_000
CONFLICT_TOLERANCE_MS = 3_000

_POSITIVE_CACHE_TTL_SEC = 3600.0
_NEGATIVE_CACHE_TTL_SEC = 300.0
_DEGRADED_CACHE_TTL_SEC = 30.0
_CACHE_MAX_ENTRIES = 4096
_SEGMENTS_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="segments-io")

_cache_lock = threading.Lock()
_segment_cache: Dict[Tuple[Any, ...], Tuple[float, SegmentsResponse]] = {}
_circuit_breaker = ProviderCircuitBreaker(failure_threshold=3, open_duration_sec=60.0)


class _Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class _SingleFlight:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flights: Dict[Tuple[Any, ...], _Flight] = {}

    def run(self, key: Tuple[Any, ...], fn: Callable[[], SegmentsResponse]) -> SegmentsResponse:
        with self._lock:
            existing = self._flights.get(key)
            if existing is None:
                flight = _Flight()
                self._flights[key] = flight
                leader = True
            else:
                flight = existing
                leader = False

        if not leader:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            return flight.result

        try:
            flight.result = fn()
            return flight.result
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                if self._flights.get(key) is flight:
                    del self._flights[key]
            flight.event.set()


_single_flight = _SingleFlight()


def reset_segment_resolver_state() -> None:
    """Reset in-memory caches and circuit breakers (used in unit tests)."""
    with _cache_lock:
        _segment_cache.clear()
    _circuit_breaker.reset()


def get_segment_provider_flags() -> Tuple[bool, bool]:
    """Read `(introdb_enabled, skipdb_enabled)` from published Remote Config with safe defaults."""
    introdb_enabled = True
    skipdb_enabled = True
    try:
        if config_service._is_repo_configured_fast():
            record = config_service.get_published_policy_cached()
            features = getattr(record.config, "features", {}) or {}
            introdb_enabled = bool(features.get("segments_introdb_enabled", True))
            skipdb_enabled = bool(features.get("segments_skipdb_enabled", True))
    except Exception as exc:
        logger.debug("Falling back to default segment feature flags: %s", type(exc).__name__)
    return introdb_enabled, skipdb_enabled


def _verify_mapping(
    *,
    subject_id: str,
    imdb_id: Optional[str],
    media_type: str,
    season: int,
    episode: int,
    details: Optional[Dict[str, Any]],
    season_metadata_resolver: Callable[[str, int, Optional[str]], Dict[str, Any]],
) -> Tuple[bool, str]:
    if not imdb_id:
        return False, "missing_imdb_id"

    if media_type == "movie":
        if season > 0 or episode > 0:
            return False, "movie_cannot_have_episode_numbers"
        return True, "movie_imdb_matched"

    if season <= 0 or episode <= 0:
        return False, "tv_missing_season_or_episode"

    # Cross-check against TVDB/TMDB/TVMaze aired season metadata when available.
    try:
        meta = season_metadata_resolver(subject_id, season, imdb_id)
    except Exception:
        meta = {}

    episodes = meta.get("episodes") if isinstance(meta, dict) else None
    if isinstance(episodes, list) and episodes:
        aired_numbers = {
            ep.get("episode")
            for ep in episodes
            if isinstance(ep, dict) and isinstance(ep.get("episode"), int)
        }
        if episode not in aired_numbers:
            return False, "episode_not_in_aired_season"
        return True, "aired_season_episode_verified"

    # Guard against long-running anime / absolute numbering mismatches mapped into Season 1.
    if season == 1 and episode > 150:
        return False, "suspected_absolute_episode_numbering"

    # Validate against MovieBox seasons array if present.
    seasons_raw = details.get("seasons") if isinstance(details, dict) else None
    if isinstance(seasons_raw, list) and seasons_raw:
        matched_season = False
        for s in seasons_raw:
            if not isinstance(s, dict):
                continue
            s_num = s.get("se") if s.get("se") is not None else s.get("season")
            max_ep = (
                s.get("maxEp")
                if s.get("maxEp") is not None
                else (s.get("max_ep") if s.get("max_ep") is not None else s.get("episode_count"))
            )
            if isinstance(s_num, int) and not isinstance(s_num, bool) and s_num == season:
                matched_season = True
                if isinstance(max_ep, int) and not isinstance(max_ep, bool) and max_ep > 0 and episode > max_ep:
                    return False, "episode_exceeds_season_bounds"
                break
        if not matched_season:
            return False, "season_not_in_title_metadata"

    return True, "imdb_and_season_matched"


def _validate_and_normalize_marker(
    marker: SegmentMarker,
    *,
    stream_duration_ms: Optional[int],
) -> Optional[SegmentMarker]:
    if marker.confidence < MIN_CONFIDENCE:
        return None
    if marker.matchType == MatchClassification.OUT_OF_RANGE:
        return None

    start_ms = int(marker.startMs)
    end_ms = int(marker.endMs)
    if start_ms < 0 or end_ms <= start_ms:
        return None

    has_reliable_duration = stream_duration_ms is not None and stream_duration_ms > 0
    if has_reliable_duration and stream_duration_ms is not None:
        if start_ms >= stream_duration_ms:
            return None
        if marker.segmentType in (SegmentType.OUTRO, SegmentType.POST_CREDITS, SegmentType.PREVIEW):
            if end_ms > stream_duration_ms:
                end_ms = stream_duration_ms
        else:
            if end_ms > stream_duration_ms + DURATION_END_REJECT_TOLERANCE_MS:
                return None
            if end_ms > stream_duration_ms:
                if end_ms <= stream_duration_ms + DURATION_END_CLAMP_TOLERANCE_MS:
                    end_ms = stream_duration_ms
                else:
                    return None

        if marker.segmentType in (SegmentType.INTRO, SegmentType.RECAP):
            if start_ms > int(stream_duration_ms * 0.70):
                return None
        elif marker.segmentType in (SegmentType.OUTRO, SegmentType.POST_CREDITS, SegmentType.PREVIEW):
            if start_ms < int(stream_duration_ms * 0.40):
                return None

    seg_len = end_ms - start_ms
    max_len = (
        MAX_OUTRO_SEGMENT_DURATION_MS
        if marker.segmentType in (SegmentType.OUTRO, SegmentType.POST_CREDITS, SegmentType.PREVIEW)
        else MAX_SEGMENT_DURATION_MS
    )
    if seg_len < MIN_SEGMENT_DURATION_MS or seg_len > max_len:
        return None

    safe_auto = (
        has_reliable_duration
        and marker.segmentType not in (SegmentType.POST_CREDITS, SegmentType.PREVIEW)
        and marker.confidence >= AUTO_SEEK_MIN_CONFIDENCE
        and marker.matchType in (MatchClassification.EXACT, MatchClassification.VERIFIED)
        and not marker.adjusted
    )
    return marker.model_copy(
        update={
            "endMs": end_ms,
            "streamDurationMs": stream_duration_ms if has_reliable_duration else None,
            "safeForAutoSeek": safe_auto,
        }
    )


def _priority_rank(marker: SegmentMarker) -> Tuple[int, int, float]:
    provider_weight = {
        SegmentProvider.INTRODB: 3,
        SegmentProvider.SKIPDB: 2,
        SegmentProvider.MOVIEBOX: 1,
    }.get(marker.source, 0)
    match_weight = {
        MatchClassification.VERIFIED: 4,
        MatchClassification.EXACT: 3,
        MatchClassification.SHIFTED: 2,
        MatchClassification.AGNOSTIC: 1,
        MatchClassification.OUT_OF_RANGE: 0,
    }.get(marker.matchType, 0)
    return (provider_weight if not marker.adjusted else provider_weight - 1, match_weight, marker.confidence)


def _reconcile_provider_markers(
    candidates: List[SegmentMarker],
) -> Tuple[List[SegmentMarker], List[SegmentProvider]]:
    """
    Reconcile markers by segmentType without blindly merging conflicting positions.
    Returns `(accepted_markers, contributing_providers)`.
    """
    by_type: Dict[SegmentType, List[SegmentMarker]] = {}
    for m in candidates:
        by_type.setdefault(m.segmentType, []).append(m)

    accepted: List[SegmentMarker] = []
    contributors: List[SegmentProvider] = []
    order = (
        SegmentType.RECAP,
        SegmentType.INTRO,
        SegmentType.OUTRO,
        SegmentType.POST_CREDITS,
        SegmentType.PREVIEW,
    )
    for seg_type in order:
        group = by_type.get(seg_type)
        if not group:
            continue
        if len(group) == 1:
            chosen = group[0]
            accepted.append(chosen)
            if chosen.source not in contributors:
                contributors.append(chosen.source)
            continue

        # Sort highest priority first.
        ranked = sorted(group, key=_priority_rank, reverse=True)
        top = ranked[0]
        second = ranked[1]
        close_agreement = (
            abs(top.startMs - second.startMs) <= CONFLICT_TOLERANCE_MS
            and abs(top.endMs - second.endMs) <= CONFLICT_TOLERANCE_MS
        )
        if close_agreement:
            accepted.append(top)
            if top.source not in contributors:
                contributors.append(top.source)
            continue

        # Irreconcilable difference (> 3s apart). Do not blindly average/merge.
        # Keep top (with safeForAutoSeek=False for manual skip pill) when it is clearly higher authority
        # (unadjusted exact/verified vs adjusted/shifted/agnostic/moviebox or low confidence).
        top_is_authoritative = (
            top.matchType in (MatchClassification.EXACT, MatchClassification.VERIFIED)
            and not top.adjusted
            and (
                (top.confidence >= 0.85 and (
                    second.adjusted
                    or second.matchType not in (MatchClassification.EXACT, MatchClassification.VERIFIED)
                    or second.confidence < 0.75
                ))
                or (
                    top.confidence >= 0.70
                    and (
                        second.adjusted
                        or second.source == SegmentProvider.MOVIEBOX
                        or second.matchType not in (MatchClassification.EXACT, MatchClassification.VERIFIED)
                    )
                )
            )
        )
        if top_is_authoritative:
            chosen = top.model_copy(update={"safeForAutoSeek": False})
            accepted.append(chosen)
            if chosen.source not in contributors:
                contributors.append(chosen.source)
        else:
            logger.info(
                "Dropping conflicting segmentType=%s across providers due to discrepancy (%dms vs %dms)",
                seg_type.value,
                top.startMs,
                second.startMs,
            )

    return accepted, contributors


def _extract_moviebox_fallback_markers(
    *,
    details: Optional[Dict[str, Any]],
    stream_markers: Optional[Dict[str, Optional[int]]],
    canonical_content_id: str,
    imdb_id: Optional[str],
    media_type: str,
    season: int,
    episode: int,
    stream_duration_ms: Optional[int],
) -> List[SegmentMarker]:
    merged_raw: Dict[str, Optional[int]] = {}
    for src in (details, stream_markers):
        if not isinstance(src, dict):
            continue
        for key in ("intro_start_ms", "intro_end_ms", "recap_start_ms", "recap_end_ms"):
            if merged_raw.get(key) is None and isinstance(src.get(key), int):
                merged_raw[key] = src.get(key)

    out: List[SegmentMarker] = []
    pairs = (
        ("intro_start_ms", "intro_end_ms", SegmentType.INTRO),
        ("recap_start_ms", "recap_end_ms", SegmentType.RECAP),
    )
    for sk, ek, stype in pairs:
        s_val = merged_raw.get(sk)
        e_val = merged_raw.get(ek)
        if s_val is not None and e_val is not None and s_val >= 0 and e_val > s_val:
            out.append(
                SegmentMarker(
                    canonicalContentId=canonical_content_id,
                    imdbId=imdb_id,
                    mediaType="movie" if media_type == "movie" else "tv",
                    seasonNumber=season if media_type == "tv" else None,
                    episodeNumber=episode if media_type == "tv" else None,
                    segmentType=stype,
                    startMs=s_val,
                    endMs=e_val,
                    source=SegmentProvider.MOVIEBOX,
                    confidence=0.80,
                    matchType=MatchClassification.EXACT,
                    adjusted=False,
                    streamDurationMs=stream_duration_ms,
                    safeForAutoSeek=False,
                )
            )
    return out


def resolve_segments_for_title(
    *,
    subject_id: str,
    season: int = 0,
    episode: int = 0,
    stream_duration_ms: Optional[int] = None,
    imdb_id_override: Optional[str] = None,
    details_fetcher: Optional[Callable[[str], Dict[str, Any]]] = None,
    stream_marker_fetcher: Optional[Callable[[str, int, int], Dict[str, Optional[int]]]] = None,
    season_metadata_resolver: Optional[Callable[[str, int, Optional[str]], Dict[str, Any]]] = None,
    imdb_resolver: Optional[Callable[..., Optional[str]]] = None,
    introdb_fetcher: Optional[Callable[..., ProviderFetchResult]] = None,
    skipdb_fetcher: Optional[Callable[..., ProviderFetchResult]] = None,
    provider_flags_override: Optional[Tuple[bool, bool]] = None,
    use_cache: bool = True,
) -> SegmentsResponse:
    clean_id = str(subject_id).strip()
    norm_season = max(0, int(season))
    norm_episode = max(0, int(episode))
    duration_bucket_sec = int(stream_duration_ms // 5000) * 5 if (stream_duration_ms and stream_duration_ms > 0) else 0

    if provider_flags_override is not None:
        introdb_enabled, skipdb_enabled = provider_flags_override
    else:
        introdb_enabled, skipdb_enabled = get_segment_provider_flags()

    cache_key = (
        clean_id,
        norm_season,
        norm_episode,
        duration_bucket_sec,
        metadata_enrichment.normalize_imdb_id(imdb_id_override) or "",
        introdb_enabled,
        skipdb_enabled,
    )

    if use_cache:
        now = time.monotonic()
        with _cache_lock:
            cached = _segment_cache.get(cache_key)
            if cached is not None and cached[0] > now:
                return cached[1].model_copy(update={"cached": True})

    def _compute() -> SegmentsResponse:
        if use_cache:
            inner_now = time.monotonic()
            with _cache_lock:
                inner_cached = _segment_cache.get(cache_key)
                if inner_cached is not None and inner_cached[0] > inner_now:
                    return inner_cached[1].model_copy(update={"cached": True})

        details: Optional[Dict[str, Any]] = None
        had_transient_error = False
        if details_fetcher is not None:
            try:
                details = details_fetcher(clean_id)
            except Exception as exc:
                had_transient_error = True
                logger.debug("Details lookup failed for segment resolution subject_id=%s: %s", clean_id, type(exc).__name__)

        raw_imdb = imdb_id_override or (details.get("imdb_id") if isinstance(details, dict) else None)
        norm_imdb = metadata_enrichment.normalize_imdb_id(raw_imdb)

        # Infer mediaType reliably.
        subject_type = details.get("subject_type") if isinstance(details, dict) else None
        seasons_list = details.get("seasons") if isinstance(details, dict) else None
        if norm_season > 0 or norm_episode > 0 or subject_type == 2 or (isinstance(seasons_list, list) and len(seasons_list) > 0):
            media_type = "tv"
        else:
            media_type = "movie"

        # Resolve missing IMDb ID deterministically via catalog/TMDB/TVMaze before giving up.
        if not norm_imdb and isinstance(details, dict) and details.get("title"):
            resolve_fn = imdb_resolver or metadata_enrichment.resolve_imdb_id_for_title
            rel_year = metadata_enrichment._extract_year(
                str(details.get("release_date") or details.get("releaseDate") or "")
            )
            try:
                norm_imdb = metadata_enrichment.normalize_imdb_id(
                    resolve_fn(
                        subject_id=clean_id,
                        title=details.get("title"),
                        release_year=rel_year,
                        media_type=media_type,
                        imdb_id=None,
                    )
                )
            except Exception:
                norm_imdb = None

        effective_duration_ms = stream_duration_ms
        if (effective_duration_ms is None or effective_duration_ms <= 0) and isinstance(details, dict):
            detail_dur = details.get("duration_sec")
            if isinstance(detail_dur, (int, float)) and detail_dur > 0:
                effective_duration_ms = int(detail_dur * 1000)

        def _default_meta_fn(sid: str, se: int, imdb: Optional[str]) -> Dict[str, Any]:
            try:
                return metadata_enrichment.resolve_season_episode_metadata(
                    sid, se, imdb_id=imdb, include_stills_fallback=False
                )
            except TypeError:
                return metadata_enrichment.resolve_season_episode_metadata(sid, se, imdb_id=imdb)

        meta_fn = season_metadata_resolver or _default_meta_fn
        mapping_verified, mapping_reason = _verify_mapping(
            subject_id=clean_id,
            imdb_id=norm_imdb,
            media_type=media_type,
            season=norm_season,
            episode=norm_episode,
            details=details,
            season_metadata_resolver=meta_fn,
        )

        canonical_content_id = f"mb:{clean_id}"
        if media_type == "tv" and norm_season > 0 and norm_episode > 0:
            canonical_content_id = f"mb:{clean_id}:s{norm_season:02d}e{norm_episode:02d}"

        providers_queried: List[str] = []
        raw_markers: List[SegmentMarker] = []
        confirmed_absent: List[SegmentType] = []
        provider_results: Dict[SegmentProvider, ProviderFetchResult] = {}

        if mapping_verified and norm_imdb:
            provider_tasks: List[Tuple[SegmentProvider, str, Callable[..., ProviderFetchResult]]] = []
            if introdb_enabled:
                if _circuit_breaker.is_open("introdb"):
                    had_transient_error = True
                else:
                    providers_queried.append("introdb")
                    provider_tasks.append((SegmentProvider.INTRODB, "introdb", introdb_fetcher or fetch_introdb_segments))
            if skipdb_enabled:
                if _circuit_breaker.is_open("skipdb"):
                    had_transient_error = True
                else:
                    providers_queried.append("skipdb")
                    provider_tasks.append((SegmentProvider.SKIPDB, "skipdb", skipdb_fetcher or fetch_skipdb_segments))

            def _run_provider_fetch(fn: Callable[..., ProviderFetchResult]) -> ProviderFetchResult:
                return fn(
                    imdb_id=norm_imdb,
                    media_type=media_type,
                    season=norm_season,
                    episode=norm_episode,
                    canonical_content_id=canonical_content_id,
                    stream_duration_ms=effective_duration_ms,
                )

            if len(provider_tasks) == 1:
                prov_enum, prov_name, fn = provider_tasks[0]
                try:
                    res = _run_provider_fetch(fn)
                    _circuit_breaker.record_success(prov_name)
                    provider_results[prov_enum] = res
                    raw_markers.extend(res.markers)
                    for ca in res.confirmed_absent:
                        if ca not in confirmed_absent:
                            confirmed_absent.append(ca)
                except ProviderRateLimitedError as exc:
                    had_transient_error = True
                    _circuit_breaker.record_failure(prov_name, cooldown_sec=exc.retry_after_sec)
                    logger.warning("%s rate limited: %s", prov_enum.value, exc)
                except ProviderTransientError as exc:
                    had_transient_error = True
                    _circuit_breaker.record_failure(prov_name)
                    logger.warning("%s transient failure: %s", prov_enum.value, exc)
                except Exception as exc:
                    had_transient_error = True
                    _circuit_breaker.record_failure(prov_name)
                    logger.warning("%s unexpected error: %s", prov_enum.value, type(exc).__name__)
            elif len(provider_tasks) > 1:
                futures = [
                    (prov_enum, prov_name, _SEGMENTS_EXECUTOR.submit(_run_provider_fetch, fn))
                    for prov_enum, prov_name, fn in provider_tasks
                ]
                for prov_enum, prov_name, fut in futures:
                    try:
                        res = fut.result(timeout=12.0)
                        _circuit_breaker.record_success(prov_name)
                        provider_results[prov_enum] = res
                        raw_markers.extend(res.markers)
                        for ca in res.confirmed_absent:
                            if ca not in confirmed_absent:
                                confirmed_absent.append(ca)
                    except ProviderRateLimitedError as exc:
                        had_transient_error = True
                        _circuit_breaker.record_failure(prov_name, cooldown_sec=exc.retry_after_sec)
                        logger.warning("%s rate limited: %s", prov_enum.value, exc)
                    except ProviderTransientError as exc:
                        had_transient_error = True
                        _circuit_breaker.record_failure(prov_name)
                        logger.warning("%s transient failure: %s", prov_enum.value, exc)
                    except Exception as exc:
                        had_transient_error = True
                        _circuit_breaker.record_failure(prov_name)
                        logger.warning("%s unexpected error: %s", prov_enum.value, type(exc).__name__)

        # Validate & reconcile authoritative external provider markers FIRST so noisy MovieBox fallback
        # markers never degrade verified IntroDB/SkipDB markers and invalid external markers still fall back.
        validated_external: List[SegmentMarker] = []
        for marker in raw_markers:
            norm = _validate_and_normalize_marker(marker, stream_duration_ms=effective_duration_ms)
            if norm is not None:
                validated_external.append(norm)

        accepted, contributors = _reconcile_provider_markers(validated_external)

        accepted_types = {m.segmentType for m in accepted}
        missing_types = {SegmentType.INTRO, SegmentType.RECAP} - accepted_types - set(confirmed_absent)
        if missing_types:
            cached_stream_markers: Optional[Dict[str, Optional[int]]] = None
            if stream_marker_fetcher is not None:
                try:
                    cached_stream_markers = stream_marker_fetcher(clean_id, norm_season, norm_episode)
                except Exception as exc:
                    had_transient_error = True
                    cached_stream_markers = None
                    logger.debug("Stream marker lookup failed for subject_id=%s: %s", clean_id, type(exc).__name__)

            mb_fallback = _extract_moviebox_fallback_markers(
                details=details,
                stream_markers=cached_stream_markers,
                canonical_content_id=canonical_content_id,
                imdb_id=norm_imdb,
                media_type=media_type,
                season=norm_season,
                episode=norm_episode,
                stream_duration_ms=effective_duration_ms,
            )
            mb_validated: List[SegmentMarker] = []
            for marker in mb_fallback:
                if marker.segmentType not in missing_types:
                    continue
                norm = _validate_and_normalize_marker(marker, stream_duration_ms=effective_duration_ms)
                if norm is not None:
                    mb_validated.append(norm)
            if mb_validated:
                mb_accepted, mb_contributors = _reconcile_provider_markers(mb_validated)
                accepted.extend(mb_accepted)
                for contrib in mb_contributors:
                    if contrib not in contributors:
                        contributors.append(contrib)
                accepted.sort(key=lambda m: (m.startMs, m.endMs))

        final_accepted_types = {m.segmentType for m in accepted}
        confirmed_absent = [st for st in confirmed_absent if st not in final_accepted_types]

        provider_defaults = {
            SegmentProvider.INTRODB: (
                INTRODB_PROVIDER_NAME,
                INTRODB_ATTRIBUTION,
                INTRODB_LICENSE_ID,
                INTRODB_LICENSE_URL,
                INTRODB_SOURCE_URL,
            ),
            SegmentProvider.SKIPDB: (
                SKIPDB_PROVIDER_NAME,
                SKIPDB_ATTRIBUTION,
                SKIPDB_LICENSE_ID,
                SKIPDB_LICENSE_URL,
                SKIPDB_SOURCE_URL,
            ),
        }
        attribution: List[str] = []
        provider_attributions: List[ProviderAttribution] = []
        for provider_enum in (SegmentProvider.INTRODB, SegmentProvider.SKIPDB):
            if provider_enum not in contributors:
                continue
            default_name, default_text, default_lic, default_lic_url, default_src_url = provider_defaults[provider_enum]
            fetched = provider_results.get(provider_enum)
            attr_text = (fetched.attribution if fetched and fetched.attribution else None) or default_text
            if attr_text not in attribution:
                attribution.append(attr_text)
            provider_attributions.append(
                ProviderAttribution(
                    provider=provider_enum,
                    providerName=(fetched.provider_name if fetched and fetched.provider_name else None) or default_name,
                    attributionText=attr_text,
                    licenseId=(fetched.license_id if fetched and fetched.license_id else None) or default_lic,
                    licenseUrl=(fetched.license_url if fetched and fetched.license_url else None) or default_lic_url,
                    sourceUrl=(fetched.source_url if fetched and fetched.source_url else None) or default_src_url,
                )
            )

        response_obj = SegmentsResponse(
            subjectId=clean_id,
            canonicalContentId=canonical_content_id,
            imdbId=norm_imdb,
            mediaType="movie" if media_type == "movie" else "tv",
            seasonNumber=norm_season if media_type == "tv" and norm_season > 0 else None,
            episodeNumber=norm_episode if media_type == "tv" and norm_episode > 0 else None,
            streamDurationMs=effective_duration_ms,
            mappingVerified=mapping_verified,
            mappingReason=mapping_reason,
            segments=accepted,
            confirmedAbsent=confirmed_absent,
            providersQueried=providers_queried,
            attribution=attribution,
            providerAttributions=provider_attributions,
            cached=False,
        )
        # Attach non-serialized transient-error marker so HTTP route avoids caching degraded/partial responses
        object.__setattr__(response_obj, "_had_transient_error", had_transient_error)

        if use_cache and not (had_transient_error and not accepted):
            if had_transient_error:
                ttl = _DEGRADED_CACHE_TTL_SEC
            else:
                ttl = _POSITIVE_CACHE_TTL_SEC if accepted else _NEGATIVE_CACHE_TTL_SEC
            with _cache_lock:
                if len(_segment_cache) >= _CACHE_MAX_ENTRIES:
                    now_mono = time.monotonic()
                    expired = [k for k, v in _segment_cache.items() if v[0] <= now_mono]
                    for k in expired:
                        _segment_cache.pop(k, None)
                    if len(_segment_cache) >= _CACHE_MAX_ENTRIES:
                        oldest = min(_segment_cache.items(), key=lambda kv: kv[1][0])[0]
                        _segment_cache.pop(oldest, None)
                _segment_cache[cache_key] = (time.monotonic() + ttl, response_obj)

        return response_obj

    if use_cache:
        return _single_flight.run(cache_key, _compute)
    return _compute()
