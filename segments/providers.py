"""Read-only segment timestamp provider clients (IntroDB and SkipDB)."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

if TYPE_CHECKING:
    import httpx

def _get_httpx():
    import httpx as _httpx
    return _httpx

from segments.models import (
    MatchClassification,
    SegmentMarker,
    SegmentProvider,
    SegmentType,
)

logger = logging.getLogger("laterbox_segments_providers")

INTRODB_BASE_URL = "https://api.introdb.app"
SKIPDB_BASE_URL = "https://api.skipdb.tv"

INTRODB_PROVIDER_NAME = "IntroDB"
INTRODB_ATTRIBUTION = "Contains data from IntroDB (introdb.app), available under the ODbL."
INTRODB_LICENSE_ID = "ODbL-1.0"
INTRODB_LICENSE_URL = "https://api.introdb.app/open-data/"
INTRODB_SOURCE_URL = "https://introdb.app"

SKIPDB_PROVIDER_NAME = "SkipDB"
SKIPDB_ATTRIBUTION = "Contains data from SkipDB (skipdb.tv), available under ODbL 1.0."
SKIPDB_LICENSE_ID = "ODbL-1.0"
SKIPDB_LICENSE_URL = "https://skipdb.tv/license"
SKIPDB_SOURCE_URL = "https://skipdb.tv"

USER_AGENT = "Laterbox-Segments/1.0 (+https://laterbox.xyz)"


class ProviderRateLimitedError(Exception):
    def __init__(self, provider: str, retry_after_sec: float = 30.0) -> None:
        super().__init__(f"{provider} rate limited for {retry_after_sec}s")
        self.provider = provider
        self.retry_after_sec = retry_after_sec


class ProviderTransientError(Exception):
    def __init__(self, provider: str, message: str) -> None:
        super().__init__(f"{provider}: {message}")
        self.provider = provider


@dataclass
class ProviderFetchResult:
    provider: SegmentProvider
    markers: List[SegmentMarker] = field(default_factory=list)
    confirmed_absent: List[SegmentType] = field(default_factory=list)
    attribution: Optional[str] = None
    provider_name: Optional[str] = None
    license_id: Optional[str] = None
    license_url: Optional[str] = None
    source_url: Optional[str] = None
    hit: bool = False


class ProviderCircuitBreaker:
    """Thread-safe per-provider circuit breaker and rate-limit cooldown tracker."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        open_duration_sec: float = 60.0,
    ) -> None:
        self._lock = threading.Lock()
        self._failure_threshold = max(1, failure_threshold)
        self._open_duration_sec = max(5.0, open_duration_sec)
        self._consecutive_failures: Dict[str, int] = {}
        self._open_until: Dict[str, float] = {}

    def is_open(self, provider: str) -> bool:
        now = time.monotonic()
        with self._lock:
            until = self._open_until.get(provider, 0.0)
            if until > now:
                return True
            if provider in self._open_until and until <= now:
                self._open_until.pop(provider, None)
                self._consecutive_failures[provider] = 0
            return False

    def record_success(self, provider: str) -> None:
        with self._lock:
            self._consecutive_failures[provider] = 0
            self._open_until.pop(provider, None)

    def record_failure(self, provider: str, *, cooldown_sec: Optional[float] = None) -> None:
        now = time.monotonic()
        with self._lock:
            if cooldown_sec is not None and cooldown_sec > 0:
                self._open_until[provider] = max(
                    self._open_until.get(provider, 0.0),
                    now + cooldown_sec,
                )
                return
            count = self._consecutive_failures.get(provider, 0) + 1
            self._consecutive_failures[provider] = count
            if count >= self._failure_threshold:
                self._open_until[provider] = now + self._open_duration_sec

    def reset(self) -> None:
        with self._lock:
            self._consecutive_failures.clear()
            self._open_until.clear()


def _parse_retry_after(headers: Any, default_sec: float = 30.0) -> float:
    if not headers:
        return default_sec
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return default_sec
    try:
        val = float(str(raw).strip())
        return max(1.0, min(300.0, val))
    except Exception:
        return default_sec


def _coerce_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value))
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _coerce_confidence(value: Any, *, default: float = 0.75) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        num = float(value)
        if num > 1.0 and num <= 100.0:
            num = num / 100.0
        return max(0.0, min(1.0, num))
    return default


_shared_segments_client: Optional[Any] = None
_shared_segments_client_lock = threading.Lock()


def _get_shared_segments_client() -> httpx.Client:
    global _shared_segments_client
    timeout = max(1.0, min(10.0, float(os.getenv("LATERBOX_SEGMENTS_HTTP_TIMEOUT_SEC", "3.5") or "3.5")))
    client = _shared_segments_client
    if client is not None and not getattr(client, "is_closed", False):
        return client
    with _shared_segments_client_lock:
        client = _shared_segments_client
        if client is not None and not getattr(client, "is_closed", False):
            return client
        hx = _get_httpx()
        client = hx.Client(
            timeout=timeout,
            follow_redirects=True,
            limits=hx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=30.0),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        _shared_segments_client = client
        return client


def default_http_client_factory() -> httpx.Client:
    timeout = float(os.getenv("LATERBOX_SEGMENTS_HTTP_TIMEOUT_SEC", "3.5") or "3.5")
    return _get_httpx().Client(
        timeout=max(1.0, min(10.0, timeout)),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )


def _coerce_ms(seg: Dict[str, Any], ms_key: str, sec_key: str) -> Optional[int]:
    val = _coerce_int(seg.get(ms_key))
    if val is not None:
        return val
    raw_sec = seg.get(sec_key)
    if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool):
        return int(round(float(raw_sec) * 1000.0))
    return None


def fetch_introdb_segments(
    *,
    imdb_id: str,
    media_type: str,
    season: int,
    episode: int,
    canonical_content_id: Optional[str] = None,
    stream_duration_ms: Optional[int] = None,
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> ProviderFetchResult:
    """Fetch read-only segment timestamps from IntroDB (ODbL 1.0)."""
    params: Dict[str, Any] = {"imdb_id": imdb_id}
    if media_type == "movie":
        params["is_movie"] = "true"
    else:
        params["season"] = int(season)
        params["episode"] = int(episode)

    hx = _get_httpx()
    try:
        if http_client_factory is not None:
            with http_client_factory() as client:
                resp = client.get(f"{INTRODB_BASE_URL}/segments", params=params)
        else:
            resp = _get_shared_segments_client().get(f"{INTRODB_BASE_URL}/segments", params=params)
    except hx.TimeoutException as exc:
        raise ProviderTransientError("introdb", f"timeout: {exc}") from exc
    except hx.HTTPError as exc:
        raise ProviderTransientError("introdb", f"http_error: {type(exc).__name__}") from exc

    if resp.status_code == 404:
        return ProviderFetchResult(provider=SegmentProvider.INTRODB, hit=False)
    if resp.status_code == 429:
        raise ProviderRateLimitedError(
            "introdb",
            retry_after_sec=_parse_retry_after(getattr(resp, "headers", None), default_sec=30.0),
        )
    if resp.status_code >= 500:
        raise ProviderTransientError("introdb", f"HTTP {resp.status_code}")
    if resp.status_code != 200:
        logger.warning("IntroDB unexpected HTTP %s for imdb_id=%s", resp.status_code, imdb_id)
        return ProviderFetchResult(provider=SegmentProvider.INTRODB, hit=False)

    payload = resp.json() if resp.content else {}
    if not isinstance(payload, dict):
        return ProviderFetchResult(provider=SegmentProvider.INTRODB, hit=False)

    confirmed_absent: List[SegmentType] = []
    if payload.get("no_intro") is True:
        confirmed_absent.append(SegmentType.INTRO)
    if payload.get("no_recap") is True:
        confirmed_absent.append(SegmentType.RECAP)
    if payload.get("no_outro") is True:
        confirmed_absent.append(SegmentType.OUTRO)
    if payload.get("no_post_credits") is True:
        confirmed_absent.append(SegmentType.POST_CREDITS)

    mapping = (
        ("intro", SegmentType.INTRO),
        ("recap", SegmentType.RECAP),
        ("outro", SegmentType.OUTRO),
        ("post_credits", SegmentType.POST_CREDITS),
        ("post-credits", SegmentType.POST_CREDITS),
    )

    markers: List[SegmentMarker] = []
    seen_types: set[SegmentType] = set()
    for raw_key, seg_type in mapping:
        if seg_type in seen_types:
            continue
        seg = payload.get(raw_key)
        if not isinstance(seg, dict):
            continue
        start_ms = _coerce_ms(seg, "start_ms", "start_sec")
        end_ms = _coerce_ms(seg, "end_ms", "end_sec")
        if start_ms is None or end_ms is None or start_ms < 0 or end_ms <= start_ms:
            continue
        seen_types.add(seg_type)
        confidence = _coerce_confidence(seg.get("confidence"), default=0.80)
        submissions = _coerce_int(seg.get("submission_count")) or 0
        match_type = (
            MatchClassification.VERIFIED
            if (confidence >= 0.85 or submissions >= 3)
            else MatchClassification.EXACT
        )
        updated_at = seg.get("updated_at")
        markers.append(
            SegmentMarker(
                canonicalContentId=canonical_content_id,
                imdbId=imdb_id,
                mediaType="movie" if media_type == "movie" else "tv",
                seasonNumber=season if media_type == "tv" else None,
                episodeNumber=episode if media_type == "tv" else None,
                segmentType=seg_type,
                startMs=start_ms,
                endMs=end_ms,
                source=SegmentProvider.INTRODB,
                confidence=confidence,
                matchType=match_type,
                adjusted=False,
                streamDurationMs=stream_duration_ms,
                updatedAt=str(updated_at) if updated_at else None,
                safeForAutoSeek=False,
            )
        )

    return ProviderFetchResult(
        provider=SegmentProvider.INTRODB,
        markers=markers,
        confirmed_absent=confirmed_absent,
        attribution=INTRODB_ATTRIBUTION if markers else None,
        provider_name=INTRODB_PROVIDER_NAME,
        license_id=INTRODB_LICENSE_ID,
        license_url=INTRODB_LICENSE_URL,
        source_url=INTRODB_SOURCE_URL,
        hit=bool(markers or confirmed_absent),
    )


def fetch_skipdb_segments(
    *,
    imdb_id: str,
    media_type: str,
    season: int,
    episode: int,
    canonical_content_id: Optional[str] = None,
    stream_duration_ms: Optional[int] = None,
    http_client_factory: Optional[Callable[[], httpx.Client]] = None,
) -> ProviderFetchResult:
    """
    Fetch read-only segment timestamps from SkipDB (ODbL 1.0 + reciprocity).
    Supports TV episodes and movies; uses conservative timestamp adjustment when stream duration is provided.
    """
    is_movie = media_type == "movie"
    if not is_movie and (media_type != "tv" or season <= 0 or episode <= 0):
        return ProviderFetchResult(provider=SegmentProvider.SKIPDB, hit=False)

    params: Dict[str, Any] = {
        "imdb_id": imdb_id,
        "adjust": "conservative",
    }
    if not is_movie:
        params["season"] = int(season)
        params["episode"] = int(episode)
    if stream_duration_ms and stream_duration_ms > 0:
        params["duration"] = int(round(stream_duration_ms / 1000.0))

    hx = _get_httpx()
    try:
        if http_client_factory is not None:
            with http_client_factory() as client:
                resp = client.get(f"{SKIPDB_BASE_URL}/api/segments", params=params)
        else:
            resp = _get_shared_segments_client().get(f"{SKIPDB_BASE_URL}/api/segments", params=params)
    except hx.TimeoutException as exc:
        raise ProviderTransientError("skipdb", f"timeout: {exc}") from exc
    except hx.HTTPError as exc:
        raise ProviderTransientError("skipdb", f"http_error: {type(exc).__name__}") from exc

    if resp.status_code == 404:
        return ProviderFetchResult(provider=SegmentProvider.SKIPDB, hit=False)
    if resp.status_code == 429:
        raise ProviderRateLimitedError(
            "skipdb",
            retry_after_sec=_parse_retry_after(getattr(resp, "headers", None), default_sec=60.0),
        )
    if resp.status_code >= 500:
        raise ProviderTransientError("skipdb", f"HTTP {resp.status_code}")
    if resp.status_code != 200:
        logger.warning("SkipDB unexpected HTTP %s for imdb_id=%s", resp.status_code, imdb_id)
        return ProviderFetchResult(provider=SegmentProvider.SKIPDB, hit=False)

    payload = resp.json() if resp.content else {}
    raw_segments = payload.get("segments") if isinstance(payload, dict) else None
    if not isinstance(raw_segments, dict):
        return ProviderFetchResult(provider=SegmentProvider.SKIPDB, hit=False)

    type_map = (
        ("intro", SegmentType.INTRO),
        ("recap", SegmentType.RECAP),
        ("outro", SegmentType.OUTRO),
        ("preview", SegmentType.PREVIEW),
    )
    match_map = {
        "exact": MatchClassification.EXACT,
        "shifted": MatchClassification.SHIFTED,
        "agnostic": MatchClassification.AGNOSTIC,
        "out-of-range": MatchClassification.OUT_OF_RANGE,
        "out_of_range": MatchClassification.OUT_OF_RANGE,
    }

    markers: List[SegmentMarker] = []
    confirmed_absent: List[SegmentType] = []
    for raw_key, seg_type in type_map:
        seg = raw_segments.get(raw_key)
        if not isinstance(seg, dict):
            continue
        raw_match = str(seg.get("match") or "agnostic").strip().lower()
        match_type = match_map.get(raw_match, MatchClassification.AGNOSTIC)
        if match_type == MatchClassification.OUT_OF_RANGE:
            continue
        start_ms = _coerce_ms(seg, "start_ms", "start_sec")
        end_ms = _coerce_ms(seg, "end_ms", "end_sec")
        if start_ms == 0 and end_ms == 0:
            confirmed_absent.append(seg_type)
            continue
        # SkipDB docs allow outro.end_ms to be omitted when credits run to stream duration_ms.
        if (
            seg_type == SegmentType.OUTRO
            and end_ms is None
            and start_ms is not None
            and stream_duration_ms is not None
            and stream_duration_ms > start_ms
        ):
            end_ms = int(stream_duration_ms)
        if start_ms is None or end_ms is None or start_ms < 0 or end_ms <= start_ms:
            continue
        adjusted = bool(seg.get("adjusted", False))
        confidence = _coerce_confidence(seg.get("confidence"), default=0.70)
        updated_at = seg.get("updated_at")
        markers.append(
            SegmentMarker(
                canonicalContentId=canonical_content_id,
                imdbId=imdb_id,
                mediaType="movie" if is_movie else "tv",
                seasonNumber=None if is_movie else season,
                episodeNumber=None if is_movie else episode,
                segmentType=seg_type,
                startMs=start_ms,
                endMs=end_ms,
                source=SegmentProvider.SKIPDB,
                confidence=confidence,
                matchType=match_type,
                adjusted=adjusted,
                streamDurationMs=stream_duration_ms,
                updatedAt=str(updated_at) if updated_at else None,
                safeForAutoSeek=False,
            )
        )

    return ProviderFetchResult(
        provider=SegmentProvider.SKIPDB,
        markers=markers,
        confirmed_absent=confirmed_absent,
        attribution=SKIPDB_ATTRIBUTION if markers else None,
        provider_name=SKIPDB_PROVIDER_NAME,
        license_id=SKIPDB_LICENSE_ID,
        license_url=SKIPDB_LICENSE_URL,
        source_url=SKIPDB_SOURCE_URL,
        hit=bool(markers or confirmed_absent),
    )
