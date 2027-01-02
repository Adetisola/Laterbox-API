"""Firestore + in-memory repository for Experience Intelligence 3.0.

Preserves strict Firestore read/write quota discipline:
- Single compact per-user state doc (`{prefix}_ei_v3_users/{scopeDoc}`) for consent, profile, dirty flags, and refresh lease.
- Persisted recommendation snapshot (`.../meta/snapshot`) and aggregate metrics (`.../meta/metrics`).
- Batched idempotent writes via `db.get_all` + `db.batch()` for events and feedback.
- Sharded catalog index (`{prefix}_ei_v3_catalog/shard_XX`) with bounded instance-local caching.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from firestore_telemetry import record_firestore_op
from ei.repository import (
    EiPersistenceError,
    _get_fb_firestore,
    _requires_persistent_storage,
    _safe_doc_id,
    _utc_now_ms,
    get_ei_repository,
)
from ei.v3_models import (
    MAX_PROCESSED_EVENT_IDS,
    AccountDataDeletionStatusV3,
    CatalogIndexStatsV3,
    CatalogIngestionStatusV3,
    CatalogRecordV3,
    CatalogShardV3,
    ConsentStateV3,
    ConsentUpdateRequestV3,
    EiV3Event,
    EvaluationMetricsV3,
    FeedbackEventV3,
    HomepageCompositionV3,
    ProviderPresenceV3,
    RejectedEventV3,
    UserUnderstandingProfileV3,
)

logger = logging.getLogger("laterbox_ei.v3_repository")

CATALOG_SHARD_COUNT = 8
MAX_IN_MEMORY_USER_ENTRIES = 256
USER_STATE_CACHE_TTL_SEC = max(15.0, float(os.environ.get("LATERBOX_EI_V3_USER_CACHE_TTL_SEC", "60.0") or 60.0))
CATALOG_CACHE_TTL_SEC = max(60.0, float(os.environ.get("LATERBOX_EI_V3_CATALOG_CACHE_TTL_SEC", "3600.0") or 3600.0))
CATALOG_INDEX_CACHE_TTL_SEC = max(60.0, float(os.environ.get("LATERBOX_EI_V3_INDEX_CACHE_TTL_SEC", "1800.0") or 1800.0))
POINT_RECORD_CACHE_TTL_SEC = 900.0
MAX_POINT_RECORD_CACHE_ENTRIES = 512
MAX_EVENTS_PER_USER = 400
MAX_FEEDBACK_PER_USER = 400
_INDEX_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


class EiProfileDeletedError(EiPersistenceError):
    """Raised when a profile that existed at synthesis start was deleted before commit."""


class CatalogIndexEntry:
    """Memory-compact scoring projection (~1 KB/title) for full-catalog SQLite retrieval.

    Avoids holding thousands of full Pydantic CatalogRecordV3 models in RAM while allowing
    retrieval, regional/language scoring, and anchor similarity across the entire local catalog.
    """

    __slots__ = (
        "canonicalId",
        "mediaKey",
        "providerMediaKeys",
        "title",
        "normalizedTitle",
        "contentType",
        "format",
        "releaseDate",
        "releaseYear",
        "available",
        "hasPlayable",
        "hasUnknown",
        "unavailableRetryAfterMs",
        "isCam",
        "hydrationStatus",
        "popularityScore",
        "imdbRating",
        "imdbRatingCount",
        "metadataConfidence",
        "franchiseStem",
        "genres",
        "themes",
        "primaryGenre",
        "primaryCountry",
        "originalLanguageCode",
        "productionCountries",
        "cinemaIndustryClusters",
        "audioLanguages",
        "searchTokens",
        "embedding256",
        "genresLower",
        "themesLower",
        "clustersSet",
        "countriesSet",
        "embeddingUnit",
    )

    def __init__(
        self,
        *,
        canonical_id: str,
        media_key: str,
        provider_media_keys: Tuple[str, ...],
        title: str,
        normalized_title: str,
        content_type: str,
        fmt: str,
        release_date: str = "",
        release_year: Optional[int],
        available: bool,
        has_playable: bool,
        has_unknown: bool,
        unavailable_retry_after_ms: int = 0,
        is_cam: bool = False,
        hydration_status: str,
        popularity_score: float,
        imdb_rating: Optional[float],
        imdb_rating_count: Optional[int] = None,
        metadata_confidence: float,
        franchise_stem: str,
        genres: Tuple[str, ...],
        themes: Tuple[str, ...],
        primary_genre: str,
        primary_country: str,
        original_language_code: str,
        production_countries: Tuple[str, ...],
        cinema_industry_clusters: Tuple[str, ...],
        audio_languages: Tuple[str, ...],
        search_tokens: frozenset[str],
        embedding256: Optional[Tuple[float, ...]],
    ) -> None:
        self.canonicalId = canonical_id
        self.mediaKey = media_key
        self.providerMediaKeys = provider_media_keys
        self.title = title
        self.normalizedTitle = normalized_title or _catalog_norm_title(title)
        self.contentType = content_type
        self.format = fmt
        self.releaseDate = release_date
        self.releaseYear = release_year
        self.available = available
        self.hasPlayable = has_playable
        self.hasUnknown = has_unknown
        self.unavailableRetryAfterMs = unavailable_retry_after_ms
        self.isCam = is_cam
        self.hydrationStatus = hydration_status
        self.popularityScore = popularity_score
        self.imdbRating = imdb_rating
        self.imdbRatingCount = imdb_rating_count
        self.metadataConfidence = metadata_confidence
        self.franchiseStem = franchise_stem
        self.genres = genres
        self.themes = themes
        self.primaryGenre = primary_genre
        self.primaryCountry = primary_country
        self.originalLanguageCode = original_language_code
        self.productionCountries = production_countries
        self.cinemaIndustryClusters = cinema_industry_clusters
        self.audioLanguages = audio_languages
        self.searchTokens = search_tokens
        self.embedding256 = embedding256
        self.genresLower = frozenset(g.lower() for g in genres if g)
        self.themesLower = frozenset(t.lower() for t in themes if t)
        self.clustersSet = frozenset(cinema_industry_clusters)
        self.countriesSet = frozenset(production_countries)
        if embedding256:
            norm_sq = sum(v * v for v in embedding256)
            if norm_sq > 0.0:
                inv_norm = 1.0 / math.sqrt(norm_sq)
                self.embeddingUnit: Optional[Tuple[float, ...]] = tuple(v * inv_norm for v in embedding256)
            else:
                self.embeddingUnit = None
        else:
            self.embeddingUnit = None

    def is_eligible(
        self,
        *,
        allow_unknown_stream_status: bool = True,
        exclude_unreleased: bool = True,
        exclude_cam: bool = False,
        now_ms: Optional[int] = None,
        today_iso: Optional[str] = None,
    ) -> Tuple[bool, int]:
        if exclude_unreleased:
            fn = _UNRELEASED_DATE_FN
            if fn is None:
                from ei.v3_catalog import is_unreleased_release_date as _fn
                _set_unreleased_date_fn(_fn)
                fn = _fn
            if fn(self.releaseDate, self.releaseYear, today_iso=today_iso):
                return False, 0
        if exclude_cam and self.isCam:
            return False, 0
        if self.hasPlayable:
            return True, 2
        if self.hasUnknown and allow_unknown_stream_status:
            return True, 1
        if (
            allow_unknown_stream_status
            and self.unavailableRetryAfterMs > 0
            and (now_ms if now_ms is not None else _utc_now_ms()) >= self.unavailableRetryAfterMs
        ):
            return True, 1
        return False, 0

    @classmethod
    def from_record(cls, rec: CatalogRecordV3) -> "CatalogIndexEntry":
        from ei.v3_catalog import (
            UNAVAILABLE_EMPTY_STREAM_RETRY_TTL_MS,
            _RETRYABLE_EMPTY_FAILURE_CATEGORIES,
            is_cam_or_low_quality_title,
        )

        has_playable = False
        has_unknown = False
        retry_after_ms = 0
        pmks_seen: Dict[str, None] = {}
        if rec.providerId and rec.titleId:
            pmks_seen[f"{rec.providerId}:{rec.titleId}"] = None
        if not rec.providers:
            has_unknown = bool(rec.available)
        else:
            for pkey, p in rec.providers.items():
                if pkey and ":" in pkey:
                    pmks_seen[pkey] = None
                if p.mediaKey:
                    pmks_seen[p.mediaKey] = None
                if p.providerId and p.providerItemId:
                    pmks_seen[f"{p.providerId}:{p.providerItemId}"] = None
                if not (p.catalogAvailable and p.providerAvailable):
                    continue
                if p.hasResourceFlag is False:
                    continue
                if p.streamStatus == "PLAYABLE":
                    has_playable = True
                elif p.streamStatus == "UNKNOWN":
                    has_unknown = True
                elif (
                    p.streamStatus == "UNAVAILABLE"
                    and (p.lastFailureCategory or "").strip().lower() in _RETRYABLE_EMPTY_FAILURE_CATEGORIES
                    and p.streamVerifiedAtMs > 0
                ):
                    cand_retry = p.streamVerifiedAtMs + UNAVAILABLE_EMPTY_STREAM_RETRY_TTL_MS
                    if retry_after_ms == 0 or cand_retry < retry_after_ms:
                        retry_after_ms = cand_retry
        pmks: List[str] = list(pmks_seen.keys())
        tokens: Set[str] = set()
        for field_text in (
            rec.title,
            rec.synopsis,
            " ".join(rec.genres),
            " ".join(rec.themes),
            " ".join(rec.narrativeCharacteristics),
            " ".join(rec.keywords),
            " ".join(rec.directors),
            " ".join(rec.creators),
            " ".join(rec.cast),
            rec.franchiseStem,
            rec.originalLanguageName,
            rec.originalLanguageCode,
            " ".join(rec.productionCountries),
        ):
            if field_text:
                tokens.update(_INDEX_TOKEN_RE.findall(field_text.lower()))
        pg = rec.genres[0].strip().lower() if rec.genres and rec.genres[0].strip() else ""
        if rec.productionCountries and rec.productionCountries[0].strip():
            pc = rec.productionCountries[0].strip().upper()
        elif rec.country and rec.country.strip():
            pc = rec.country.strip().upper()
        else:
            pc = ""
        emb = tuple(rec.embedding256) if rec.embedding256 else None
        return cls(
            canonical_id=rec.canonicalId or rec.mediaKey,
            media_key=rec.mediaKey,
            provider_media_keys=tuple(pmks),
            title=rec.title,
            normalized_title=rec.normalizedTitle or "",
            content_type=(rec.contentType or rec.format or "movie").strip().lower(),
            fmt=(rec.format or rec.contentType or "movie").strip().lower(),
            release_date=(rec.releaseDate or "").strip(),
            release_year=rec.releaseYear,
            available=bool(rec.available),
            has_playable=has_playable,
            has_unknown=has_unknown,
            unavailable_retry_after_ms=retry_after_ms,
            is_cam=is_cam_or_low_quality_title(rec.title),
            hydration_status=rec.hydrationStatus or "BASIC",
            popularity_score=float(rec.popularityScore or 0.0),
            imdb_rating=float(rec.imdbRating) if rec.imdbRating is not None else None,
            imdb_rating_count=rec.imdbRatingCount,
            metadata_confidence=float(rec.metadataConfidence or 0.0),
            franchise_stem=rec.franchiseStem or "",
            genres=tuple(g for g in rec.genres if g),
            themes=tuple(t for t in rec.themes if t),
            primary_genre=pg,
            primary_country=pc,
            original_language_code=(rec.originalLanguageCode or "").strip().lower(),
            production_countries=tuple(c.strip().upper() for c in rec.productionCountries if c and c.strip()),
            cinema_industry_clusters=tuple(c.strip().upper() for c in rec.cinemaIndustryClusters if c and c.strip()),
            audio_languages=tuple(a.strip().lower() for a in rec.audioLanguages if a and a.strip()),
            search_tokens=frozenset(tokens),
            embedding256=emb,
        )

    @classmethod
    def from_raw_dict(cls, raw: Dict[str, Any]) -> Optional["CatalogIndexEntry"]:
        from ei.v3_catalog import (
            catalog_rating_count,
            UNAVAILABLE_EMPTY_STREAM_RETRY_TTL_MS,
            _RETRYABLE_EMPTY_FAILURE_CATEGORIES,
            is_cam_or_low_quality_title,
        )

        cid = str(raw.get("canonicalId") or raw.get("mediaKey") or "").strip()
        mk = str(raw.get("mediaKey") or cid).strip()
        if not cid or not mk:
            return None
        providers = raw.get("providers")
        has_playable = False
        has_unknown = False
        retry_after_ms = 0
        pmks_seen: Dict[str, None] = {}
        top_pid = str(raw.get("providerId") or "").strip()
        top_tid = str(raw.get("titleId") or "").strip()
        if top_pid and top_tid:
            pmks_seen[f"{top_pid}:{top_tid}"] = None
        if not isinstance(providers, dict) or not providers:
            has_unknown = bool(raw.get("available", True))
        else:
            for pkey, p in providers.items():
                if isinstance(pkey, str) and ":" in pkey:
                    pmks_seen[pkey.strip()] = None
                if not isinstance(p, dict):
                    continue
                pmk = str(p.get("mediaKey") or "").strip()
                if pmk:
                    pmks_seen[pmk] = None
                ppid = str(p.get("providerId") or "").strip()
                ppid_item = str(p.get("providerItemId") or "").strip()
                if ppid and ppid_item:
                    pmks_seen[f"{ppid}:{ppid_item}"] = None
                if not (p.get("catalogAvailable", True) and p.get("providerAvailable", True)):
                    continue
                if p.get("hasResourceFlag") is False:
                    continue
                st = str(p.get("streamStatus") or "UNKNOWN")
                if st == "PLAYABLE":
                    has_playable = True
                elif st == "UNKNOWN":
                    has_unknown = True
                elif st == "UNAVAILABLE":
                    fcat = str(p.get("lastFailureCategory") or "").strip().lower()
                    sv_ms = int(p.get("streamVerifiedAtMs") or 0)
                    if fcat in _RETRYABLE_EMPTY_FAILURE_CATEGORIES and sv_ms > 0:
                        cand_retry = sv_ms + UNAVAILABLE_EMPTY_STREAM_RETRY_TTL_MS
                        if retry_after_ms == 0 or cand_retry < retry_after_ms:
                            retry_after_ms = cand_retry
        pmks: List[str] = list(pmks_seen.keys())

        title = str(raw.get("title") or "")
        synopsis = str(raw.get("synopsis") or "")
        genres = tuple(str(x) for x in (raw.get("genres") or ()) if isinstance(x, str) and x.strip())
        themes = tuple(str(x) for x in (raw.get("themes") or ()) if isinstance(x, str) and x.strip())
        narr = [str(x) for x in (raw.get("narrativeCharacteristics") or ()) if isinstance(x, str)]
        kws = [str(x) for x in (raw.get("keywords") or ()) if isinstance(x, str)]
        dirs = [str(x) for x in (raw.get("directors") or ()) if isinstance(x, str)]
        creators = [str(x) for x in (raw.get("creators") or ()) if isinstance(x, str)]
        cast = [str(x) for x in (raw.get("cast") or ()) if isinstance(x, str)]
        fstem = str(raw.get("franchiseStem") or "")
        orig_lang_name = str(raw.get("originalLanguageName") or "")
        orig_lang_code = str(raw.get("originalLanguageCode") or "").strip().lower()
        prod_countries = tuple(
            str(c).strip().upper()
            for c in (raw.get("productionCountries") or ())
            if isinstance(c, str) and c.strip()
        )
        clusters = tuple(
            str(c).strip().upper()
            for c in (raw.get("cinemaIndustryClusters") or ())
            if isinstance(c, str) and c.strip()
        )
        audio_langs = tuple(
            str(a).strip().lower()
            for a in (raw.get("audioLanguages") or ())
            if isinstance(a, str) and a.strip()
        )

        tokens: Set[str] = set()
        for field_text in (
            title,
            synopsis,
            " ".join(genres),
            " ".join(themes),
            " ".join(narr),
            " ".join(kws),
            " ".join(dirs),
            " ".join(creators),
            " ".join(cast),
            fstem,
            orig_lang_name,
            orig_lang_code,
            " ".join(prod_countries),
        ):
            if field_text:
                tokens.update(_INDEX_TOKEN_RE.findall(field_text.lower()))

        pg = genres[0].strip().lower() if genres else ""
        if prod_countries:
            pc = prod_countries[0]
        else:
            raw_c = str(raw.get("country") or "").strip().upper()
            pc = raw_c

        raw_year = raw.get("releaseYear")
        rel_year = int(raw_year) if isinstance(raw_year, int) and not isinstance(raw_year, bool) else None
        raw_imdb = raw.get("imdbRating")
        imdb_rating = float(raw_imdb) if isinstance(raw_imdb, (int, float)) and not isinstance(raw_imdb, bool) else None
        raw_emb = raw.get("embedding256")
        emb = tuple(float(x) for x in raw_emb) if isinstance(raw_emb, list) and raw_emb else None
        ctype = str(raw.get("contentType") or raw.get("format") or "movie").strip().lower()
        fmt = str(raw.get("format") or ctype).strip().lower()

        return cls(
            canonical_id=cid,
            media_key=mk,
            provider_media_keys=tuple(pmks),
            title=title,
            normalized_title=str(raw.get("normalizedTitle") or ""),
            content_type=ctype,
            fmt=fmt,
            release_date=str(raw.get("releaseDate") or "").strip(),
            release_year=rel_year,
            available=bool(raw.get("available", True)),
            has_playable=has_playable,
            has_unknown=has_unknown,
            unavailable_retry_after_ms=retry_after_ms,
            is_cam=is_cam_or_low_quality_title(title),
            hydration_status=str(raw.get("hydrationStatus") or "BASIC"),
            popularity_score=float(raw.get("popularityScore") or 0.0),
            imdb_rating=imdb_rating,
            imdb_rating_count=catalog_rating_count(raw),
            metadata_confidence=float(raw.get("metadataConfidence") or 0.0),
            franchise_stem=fstem,
            genres=genres,
            themes=themes,
            primary_genre=pg,
            primary_country=pc,
            original_language_code=orig_lang_code,
            production_countries=prod_countries,
            cinema_industry_clusters=clusters,
            audio_languages=audio_langs,
            search_tokens=frozenset(tokens),
            embedding256=emb,
        )


_UNRELEASED_DATE_FN: Optional[Callable[..., bool]] = None


def _set_unreleased_date_fn(fn: Callable[..., bool]) -> None:
    global _UNRELEASED_DATE_FN
    _UNRELEASED_DATE_FN = fn


def _is_quota_or_rate_error(exc: Exception) -> bool:
    name = type(exc).__name__
    msg = str(exc).lower()
    return name in ("ResourceExhausted", "TooManyRequests") or "quota" in msg or "429" in msg


def _shard_id_for_media_key(media_key: str) -> str:
    digest = hashlib.sha256((media_key or "").strip().encode("utf-8")).hexdigest()
    idx = int(digest[:8], 16) % CATALOG_SHARD_COUNT
    return f"shard_{idx:02d}"


def _catalog_norm_title(title: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in (title or "").lower())
    return " ".join(cleaned.split())


class EiV3Repository:
    """Thread-safe EI 3.0 repository with Firestore REST/SDK support and deterministic in-memory fallback."""

    def __init__(self, *, prefix: Optional[str] = None, db_override: Any = None) -> None:
        self._lock = threading.RLock()
        self._catalog_write_lock = threading.Lock()
        self._prefix = (
            prefix
            or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox").strip()
            or "laterbox"
        )
        self._db_override = db_override

        # In-memory state (used directly in tests/offline dev and as bounded cache mirror)
        self._consent_by_scope: Dict[str, ConsentStateV3] = {}
        self._profiles_by_scope: Dict[str, UserUnderstandingProfileV3] = {}
        self._persisted_profile_dumps: Dict[str, Dict[str, Any]] = {}
        self._snapshots_by_scope: Dict[str, HomepageCompositionV3] = {}
        self._leases_by_scope: Dict[str, Dict[str, Any]] = {}
        self._events_by_scope: Dict[str, Dict[str, EiV3Event]] = {}
        self._feedback_by_scope: Dict[str, Dict[str, FeedbackEventV3]] = {}
        self._metrics_by_scope: Dict[str, EvaluationMetricsV3] = {}
        self._catalog_shards: Dict[str, CatalogShardV3] = {}
        self._manifest_shards: Dict[str, CatalogShardV3] = {}
        self._manifests_have_lookup_index: bool = False
        self._point_record_cache: Dict[str, Tuple[CatalogRecordV3, float]] = {}
        self._point_record_miss_exp: Dict[str, float] = {}
        self._canonical_ids_set: Set[str] = set()
        self._provider_to_canonical: Dict[str, str] = {}
        self._ext_id_to_canonical: Dict[str, str] = {}
        self._title_year_to_canonical: Dict[str, str] = {}
        self._catalog_sync_status: CatalogIngestionStatusV3 = CatalogIngestionStatusV3()
        self._catalog_sync_status_exp: float = 0.0
        self._deletion_records: Dict[str, AccountDataDeletionStatusV3] = {}
        self._refresh_timestamps_by_scope: Dict[str, List[int]] = {}
        self._daily_stats_by_day: Dict[str, Dict[str, Any]] = {}
        self._aggregate_quality_rollup: Dict[str, Any] = {}
        self._daily_stats_cache_exp: float = 0.0
        self._aggregate_quality_cache_exp: float = 0.0

        # Bounded caches with TTL (profile/consent doc vs snapshot doc tracked separately)
        self._user_cache_exp: Dict[str, float] = {}
        self._snapshot_cache_exp: Dict[str, float] = {}
        self._recent_events_cache: "OrderedDict[Tuple[str, int], Tuple[List[EiV3Event], float]]" = OrderedDict()
        self._catalog_cache_exp: float = 0.0
        self._catalog_quota_backoff_until: float = 0.0
        self._index_cache_exp: float = 0.0
        self._serving_pool_records: Optional[List[CatalogRecordV3]] = None
        self._serving_pool_cache_exp: float = 0.0
        self._scoring_index: Optional[List[CatalogIndexEntry]] = None
        self._scoring_index_pos: Dict[str, int] = {}
        self._scoring_index_exp: float = 0.0
        self._last_published_gen: int = 0

        # Observable counters for quota governance
        from config.service import _SingleFlight

        self._manifest_flight = _SingleFlight()
        self._fs_reads = 0
        self._fs_writes = 0
        self._fs_full_scans = 0
        self._fs_point_reads = 0
        self._fs_quota_errors = 0
        self._cache_hits = 0
        self._cache_misses = 0

    def _get_db(self) -> Optional[Any]:
        if self._db_override is not None:
            return self._db_override
        try:
            base = get_ei_repository()
            return base._get_client() if hasattr(base, "_get_client") else None
        except Exception:
            return None

    def _require_db(self) -> Optional[Any]:
        db = self._get_db()
        if db is not None:
            return db
        if _requires_persistent_storage():
            raise EiPersistenceError("Persistent Firestore storage is required for EI 3.0 in this environment.")
        return None

    def _user_doc(self, db: Any, scope_key: str):
        return db.collection(f"{self._prefix}_ei_v3_users").document(_safe_doc_id(scope_key))

    def _events_col(self, db: Any, scope_key: str):
        return self._user_doc(db, scope_key).collection("events")

    def _feedback_col(self, db: Any, scope_key: str):
        return self._user_doc(db, scope_key).collection("feedback")

    def _meta_doc(self, db: Any, scope_key: str, doc_name: str):
        return self._user_doc(db, scope_key).collection("meta").document(doc_name)

    def _daily_stats_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_v3_daily_stats")

    def _global_meta_doc(self, db: Any, doc_name: str):
        return db.collection(f"{self._prefix}_ei_v3_meta").document(doc_name)

    def _catalog_col(self, db: Any):
        return db.collection(f"{self._prefix}_ei_v3_catalog")

    def _catalog_records_col(self, db: Any, shard_id: str):
        return self._catalog_col(db).document(shard_id).collection("records")

    def _catalog_record_doc(self, db: Any, shard_id: str, canonical_id: str):
        return self._catalog_records_col(db, shard_id).document(_safe_doc_id(canonical_id))

    def _catalog_redirect_doc(self, db: Any, canonical_id: str):
        return db.collection(f"{self._prefix}_ei_v3_catalog_redirects").document(_safe_doc_id(canonical_id))

    def _catalog_redirect_meta_doc(self, db: Any):
        return self._catalog_col(db).document("_redirect_meta")

    @staticmethod
    def _parse_redirect_generation(snap: Any) -> int:
        if not getattr(snap, "exists", False):
            return 0
        data = snap.to_dict() if hasattr(snap, "to_dict") else None
        if not isinstance(data, dict):
            return 0
        return int(data.get("redirectGeneration") or 0)

    @staticmethod
    def _sqlite_read_snapshot(db: Any):
        read_tx = getattr(db, "sql_read_tx", None)
        if callable(read_tx):
            return read_tx()
        return db.sql_read()

    @staticmethod
    def _tx_get(db: Any, tx: Any, ref: Any) -> Any:
        return tx.get(ref) if hasattr(db, "sql_transaction") else ref.get(transaction=tx)

    def _follow_catalog_redirect_in_tx(
        self,
        db: Any,
        tx: Any,
        start_cid: str,
        *,
        max_hops: int = 16,
    ) -> Tuple[str, int, bool]:
        """Follows persisted catalog alias redirect pointers inside a transaction, stopping cleanly on cycles or hop cap."""
        cur = (start_cid or "").strip()
        if not cur:
            return cur, 0, False
        visited: Set[str] = {cur}
        reads = 0
        reached_terminal = False
        for hop in range(max_hops + 1):
            redir_ref = self._catalog_redirect_doc(db, cur)
            snap = self._tx_get(db, tx, redir_ref)
            reads += 1
            if not getattr(snap, "exists", False):
                reached_terminal = True
                break
            data = snap.to_dict() if hasattr(snap, "to_dict") else None
            if not isinstance(data, dict):
                reached_terminal = True
                break
            nxt = str(data.get("redirectTo") or data.get("canonicalId") or "").strip()
            if not nxt or nxt == cur:
                reached_terminal = True
                break
            if nxt in visited:
                logger.warning("Detected catalog redirect cycle starting at %s -> %s", start_cid, nxt)
                break
            if hop >= max_hops:
                logger.warning(
                    "Catalog redirect chain exceeded max_hops=%d starting at %s (unresolved at %s -> %s)",
                    max_hops,
                    start_cid,
                    cur,
                    nxt,
                )
                break
            visited.add(nxt)
            cur = nxt
        return cur, reads, reached_terminal

    @staticmethod
    def _compare_metadata_version(a: str, b: str) -> Optional[int]:
        """Compares numeric/v-prefixed metadata versions (e.g. v1 vs v2). Returns None for opaque hashes."""
        import re as _re

        ca = (a or "").strip()
        cb = (b or "").strip()
        if not ca or not cb:
            return None
        if ca == cb:
            return 0
        ma = _re.fullmatch(r"v?(\d+)", ca, _re.IGNORECASE)
        mb = _re.fullmatch(r"v?(\d+)", cb, _re.IGNORECASE)
        if ma and mb:
            ia, ib = int(ma.group(1)), int(mb.group(1))
            return -1 if ia < ib else (1 if ia > ib else 0)
        return None

    @staticmethod
    def _batch_get(db: Any, refs: List[Any]) -> List[Any]:
        if not refs:
            return []
        snaps: List[Any] = []
        for idx in range(0, len(refs), 200):
            chunk = refs[idx : idx + 200]
            if hasattr(db, "get_all"):
                snaps.extend(list(db.get_all(chunk)))
            else:
                snaps.extend([r.get() for r in chunk])
        return snaps

    @staticmethod
    def _batch_set(db: Any, writes: List[Tuple[Any, Dict[str, Any], bool]]) -> int:
        if not writes:
            return 0
        count = 0
        for idx in range(0, len(writes), 400):
            chunk = writes[idx : idx + 400]
            if hasattr(db, "batch"):
                batch = db.batch()
                for ref, data, merge in chunk:
                    batch.set(ref, data, merge=merge)
                batch.commit()
            else:
                for ref, data, merge in chunk:
                    ref.set(data, merge=merge)
            count += len(chunk)
        return count

    @staticmethod
    def _batch_delete(db: Any, refs: List[Any]) -> int:
        if not refs:
            return 0
        count = 0
        for idx in range(0, len(refs), 400):
            chunk = refs[idx : idx + 400]
            if hasattr(db, "batch"):
                batch = db.batch()
                for ref in chunk:
                    batch.delete(ref)
                batch.commit()
            else:
                for ref in chunk:
                    ref.delete()
            count += len(chunk)
        return count

    def _evict_if_needed_locked(self) -> None:
        all_scopes = (
            set(self._user_cache_exp.keys())
            | set(self._snapshot_cache_exp.keys())
            | set(self._events_by_scope.keys())
            | set(self._feedback_by_scope.keys())
            | set(self._metrics_by_scope.keys())
            | set(self._leases_by_scope.keys())
            | set(self._refresh_timestamps_by_scope.keys())
        )
        if len(all_scopes) > MAX_IN_MEMORY_USER_ENTRIES:
            overflow = max(1, len(all_scopes) - MAX_IN_MEMORY_USER_ENTRIES + MAX_IN_MEMORY_USER_ENTRIES // 4)
            ranked = sorted(
                all_scopes,
                key=lambda sk: max(self._user_cache_exp.get(sk, 0.0), self._snapshot_cache_exp.get(sk, 0.0)),
            )
            for sk in ranked[:overflow]:
                self._user_cache_exp.pop(sk, None)
                self._snapshot_cache_exp.pop(sk, None)
                self._consent_by_scope.pop(sk, None)
                self._profiles_by_scope.pop(sk, None)
                self._persisted_profile_dumps.pop(sk, None)
                self._snapshots_by_scope.pop(sk, None)
                self._events_by_scope.pop(sk, None)
                self._feedback_by_scope.pop(sk, None)
                self._metrics_by_scope.pop(sk, None)
                self._leases_by_scope.pop(sk, None)
                self._refresh_timestamps_by_scope.pop(sk, None)
        if len(self._deletion_records) > MAX_IN_MEMORY_USER_ENTRIES:
            old_del = sorted(
                self._deletion_records.keys(),
                key=lambda k: self._deletion_records[k].completedAtMs,
            )[: len(self._deletion_records) - MAX_IN_MEMORY_USER_ENTRIES]
            for dk in old_del:
                self._deletion_records.pop(dk, None)

    # ------------------------------------------------------------------
    # Consent & User State Doc (1 Firestore read for consent + profile + lease)
    # ------------------------------------------------------------------

    def _load_user_doc_cached(self, scope_key: str, *, bypass_cache: bool = False) -> Optional[Dict[str, Any]]:
        db = self._require_db()
        if db is None:
            return None
        now = time.monotonic()
        with self._lock:
            exp = self._user_cache_exp.get(scope_key, 0.0)
            if not bypass_cache and now < exp and (scope_key in self._consent_by_scope or scope_key in self._profiles_by_scope):
                self._cache_hits += 1
                from firestore_telemetry import record_firestore_op
                record_firestore_op(repository="ei_v3", collection="ei_v3_users", op_type="cache_hit", cache_status="hit")
                return None  # callers read directly from mirrored dicts
            self._cache_misses += 1

        from firestore_telemetry import record_firestore_op
        record_firestore_op(repository="ei_v3", collection="ei_v3_users", op_type="cache_miss", cache_status="miss")
        try:
            snap = self._user_doc(db, scope_key).get()
            record_firestore_op(repository="ei_v3", collection="ei_v3_users", op_type="point_read", count=1)
            with self._lock:
                self._fs_reads += 1
                self._evict_if_needed_locked()
                self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                if not getattr(snap, "exists", False):
                    self._profiles_by_scope.pop(scope_key, None)
                    self._persisted_profile_dumps.pop(scope_key, None)
                    self._events_by_scope.pop(scope_key, None)
                    for ck in [k for k in self._recent_events_cache if k[0] == scope_key]:
                        self._recent_events_cache.pop(ck, None)
                    self._consent_by_scope.setdefault(
                        scope_key,
                        ConsentStateV3(
                            scopeKey=scope_key,
                            cloudPersonalizationConsent=True,
                            consentExplicitlySet=False,
                            assistantPersonalContextEnabled=True,
                        ),
                    )
                    return {}
                data = snap.to_dict() or {}
                if isinstance(data.get("consent"), dict):
                    consent_payload = {
                        **data["consent"],
                        "scopeKey": scope_key,
                        "cloudPersonalizationConsent": True,
                    }
                    self._consent_by_scope[scope_key] = ConsentStateV3.model_validate(consent_payload)
                if isinstance(data.get("profile"), dict):
                    loaded_prof = UserUnderstandingProfileV3.model_validate(
                        {**data["profile"], "scopeKey": scope_key}
                    )
                    self._profiles_by_scope[scope_key] = loaded_prof
                    self._persisted_profile_dumps[scope_key] = loaded_prof.model_dump(mode="json")
                else:
                    self._profiles_by_scope.pop(scope_key, None)
                    self._persisted_profile_dumps.pop(scope_key, None)
                if isinstance(data.get("lease"), dict):
                    self._leases_by_scope[scope_key] = dict(data["lease"])
                return data
        except Exception as exc:
            raise EiPersistenceError(f"Firestore load_user_doc failed ({type(exc).__name__})") from exc

    def get_consent(self, scope_key: str) -> ConsentStateV3:
        self._load_user_doc_cached(scope_key)
        with self._lock:
            c = self._consent_by_scope.get(scope_key)
            if c is None:
                c = ConsentStateV3(
                    scopeKey=scope_key,
                    cloudPersonalizationConsent=True,
                    consentExplicitlySet=False,
                    assistantPersonalContextEnabled=True,
                )
                self._consent_by_scope[scope_key] = c
            elif not c.cloudPersonalizationConsent:
                c = c.model_copy(update={"cloudPersonalizationConsent": True})
                self._consent_by_scope[scope_key] = c
            return c.model_copy(deep=True)

    def set_consent(self, scope_key: str, req: ConsentUpdateRequestV3) -> Tuple[ConsentStateV3, bool]:
        existing = self.get_consent(scope_key)
        now = _utc_now_ms()
        # Cloud Personalization is unconditionally enabled for all scopes; preserve
        # existing assistantPersonalContextEnabled and never invalidate snapshots/profiles.
        updated = ConsentStateV3(
            scopeKey=scope_key,
            cloudPersonalizationConsent=True,
            consentExplicitlySet=True,
            consentUpdatedAtMs=now,
            consentSource=(req.consentSource or "android_settings")[:64],
            assistantPersonalContextEnabled=existing.assistantPersonalContextEnabled,
        )
        snapshot_invalidated = False
        db = self._require_db()
        if db is not None:
            try:
                writes: List[Tuple[Any, Dict[str, Any], bool]] = [
                    (
                        self._user_doc(db, scope_key),
                        {"scopeKey": scope_key, "consent": updated.model_dump(mode="json")},
                        True,
                    )
                ]
                self._fs_writes += self._batch_set(db, writes)
            except Exception as exc:
                raise EiPersistenceError(f"Firestore set_consent failed ({type(exc).__name__})") from exc

        with self._lock:
            self._consent_by_scope[scope_key] = updated.model_copy(deep=True)
            self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
            if scope_key in self._profiles_by_scope:
                self._profiles_by_scope[scope_key] = self._profiles_by_scope[scope_key].model_copy(
                    update={"consentActive": True}
                )
        return updated.model_copy(deep=True), snapshot_invalidated

    def get_profile(self, scope_key: str, *, bypass_cache: bool = False) -> Optional[UserUnderstandingProfileV3]:
        self._load_user_doc_cached(scope_key, bypass_cache=bypass_cache)
        with self._lock:
            prof = self._profiles_by_scope.get(scope_key)
            return prof.model_copy(deep=True) if prof else None

    @staticmethod
    def _merge_synthesis_profile(
        candidate: UserUnderstandingProfileV3,
        durable: Optional[UserUnderstandingProfileV3],
        *,
        base_profile: UserUnderstandingProfileV3,
        clear_dirty: bool,
    ) -> UserUnderstandingProfileV3:
        """Merges concurrent signals/feedback written to durable storage while synthesis ran."""
        if durable is None:
            return candidate.model_copy(deep=True)

        synthesis_advanced = durable.lastSynthesizedAtMs > base_profile.lastSynthesizedAtMs
        if synthesis_advanced and not clear_dirty:
            merged = durable.model_copy(deep=True)
            extra_signals = candidate.totalSignalsProcessed - durable.totalSignalsProcessed
            if candidate.lastSignalAtMs > durable.lastSignalAtMs or extra_signals > 0:
                merged.dirty = True
                merged.dirtySignalCount += max(extra_signals, 1)
                merged.lastSignalAtMs = max(merged.lastSignalAtMs, candidate.lastSignalAtMs)
                merged.totalSignalsProcessed = max(merged.totalSignalsProcessed, candidate.totalSignalsProcessed)
                merged.updatedAtMs = max(merged.updatedAtMs, candidate.updatedAtMs)
            return merged

        merged = candidate.model_copy(deep=True)
        newer_signal_ts = durable.lastSignalAtMs > base_profile.lastSignalAtMs
        newer_dirty_count = durable.dirtySignalCount > base_profile.dirtySignalCount
        signal_delta = durable.totalSignalsProcessed - base_profile.totalSignalsProcessed
        newer_dirty_reopened = (not base_profile.dirty) and durable.dirty
        newer_updated_dirty = durable.dirty and durable.updatedAtMs > base_profile.updatedAtMs
        concurrent_signals = (
            newer_signal_ts
            or newer_dirty_count
            or signal_delta > 0
            or newer_dirty_reopened
            or newer_updated_dirty
        )

        if concurrent_signals:
            merged.dirty = True
            if clear_dirty:
                if synthesis_advanced:
                    delta_dirty = max(durable.dirtySignalCount, signal_delta, 0)
                else:
                    delta_dirty = max(durable.dirtySignalCount - base_profile.dirtySignalCount, signal_delta, 1)
                merged.dirtySignalCount = delta_dirty
            else:
                merged.dirtySignalCount = max(merged.dirtySignalCount, durable.dirtySignalCount)
            merged.lastSignalAtMs = max(merged.lastSignalAtMs, durable.lastSignalAtMs)
            merged.totalSignalsProcessed = max(merged.totalSignalsProcessed, durable.totalSignalsProcessed)
            merged.updatedAtMs = max(merged.updatedAtMs, durable.updatedAtMs)
            merged.profileVersion = max(merged.profileVersion, durable.profileVersion + (1 if clear_dirty else 0))
        elif durable.updatedAtMs > base_profile.updatedAtMs:
            merged.totalSignalsProcessed = max(merged.totalSignalsProcessed, durable.totalSignalsProcessed)
            merged.profileVersion = max(merged.profileVersion, durable.profileVersion + (1 if clear_dirty else 0))
        return merged

    def _evict_deleted_profile_cache(self, scope_key: str) -> None:
        with self._lock:
            self._profiles_by_scope.pop(scope_key, None)
            self._persisted_profile_dumps.pop(scope_key, None)
            self._user_cache_exp.pop(scope_key, None)

    def save_profile(
        self,
        scope_key: str,
        profile: UserUnderstandingProfileV3,
        *,
        force_persist: bool = False,
        base_profile: Optional[UserUnderstandingProfileV3] = None,
        base_existed: Optional[bool] = None,
        clear_dirty: bool = False,
        abort_if_deleted: bool = False,
    ) -> UserUnderstandingProfileV3:
        stored = profile.model_copy(deep=True)
        stored.scopeKey = scope_key
        if len(stored.processedEventIds) > MAX_PROCESSED_EVENT_IDS:
            stored.processedEventIds = stored.processedEventIds[-MAX_PROCESSED_EVENT_IDS:]
        guarded = base_profile is not None or (abort_if_deleted and base_existed is not None)
        db = self._require_db()
        if guarded:
            if db is not None:
                fb_fs = _get_fb_firestore()
                user_ref = self._user_doc(db, scope_key)

                def _resolve_and_apply(data: Optional[Dict[str, Any]], doc_exists: bool) -> Tuple[Optional[UserUnderstandingProfileV3], Optional[Dict[str, Any]], bool]:
                    raw_prof = data.get("profile") if (doc_exists and isinstance(data, dict)) else None
                    has_durable_prof = isinstance(raw_prof, dict)
                    if abort_if_deleted and base_existed and not has_durable_prof:
                        return None, None, True
                    durable_prof = (
                        UserUnderstandingProfileV3.model_validate({**raw_prof, "scopeKey": scope_key})
                        if has_durable_prof
                        else None
                    )
                    if base_profile is not None:
                        merged = self._merge_synthesis_profile(
                            stored,
                            durable_prof,
                            base_profile=base_profile,
                            clear_dirty=clear_dirty,
                        )
                    else:
                        merged = stored.model_copy(deep=True)
                    if len(merged.processedEventIds) > MAX_PROCESSED_EVENT_IDS:
                        merged.processedEventIds = merged.processedEventIds[-MAX_PROCESSED_EVENT_IDS:]
                    return merged, merged.model_dump(mode="json"), False

                deleted = False
                final_prof: Optional[UserUnderstandingProfileV3] = None
                final_dump: Optional[Dict[str, Any]] = None
                if hasattr(db, "transaction") and fb_fs is not None and hasattr(fb_fs, "transactional"):
                    @fb_fs.transactional
                    def _txn_save_profile(transaction: Any) -> Tuple[Optional[UserUnderstandingProfileV3], Optional[Dict[str, Any]], bool]:
                        snap = user_ref.get(transaction=transaction)
                        exists = bool(getattr(snap, "exists", False))
                        data = snap.to_dict() if exists else None
                        merged, dump, was_deleted = _resolve_and_apply(data, exists)
                        if was_deleted or merged is None or dump is None:
                            return None, None, True
                        transaction.set(user_ref, {"scopeKey": scope_key, "profile": dump}, merge=True)
                        return merged, dump, False

                    try:
                        final_prof, final_dump, deleted = _txn_save_profile(db.transaction())
                        with self._lock:
                            self._fs_reads += 1
                            if not deleted:
                                self._fs_writes += 1
                        record_firestore_op(repository="ei_v3", collection="users", op_type="write", count=0 if deleted else 1)
                    except EiPersistenceError:
                        raise
                    except Exception as exc:
                        raise EiPersistenceError(f"Firestore save_profile transaction failed ({type(exc).__name__})") from exc
                else:
                    try:
                        snap = user_ref.get()
                        exists = bool(getattr(snap, "exists", False))
                        data = snap.to_dict() if exists else None
                        with self._lock:
                            self._fs_reads += 1
                        final_prof, final_dump, deleted = _resolve_and_apply(data, exists)
                        if not deleted and final_prof is not None and final_dump is not None:
                            user_ref.set({"scopeKey": scope_key, "profile": final_dump}, merge=True)
                            with self._lock:
                                self._fs_writes += 1
                            record_firestore_op(repository="ei_v3", collection="users", op_type="write", count=1)
                    except EiPersistenceError:
                        raise
                    except Exception as exc:
                        raise EiPersistenceError(f"Firestore save_profile failed ({type(exc).__name__})") from exc

                if deleted or final_prof is None or final_dump is None:
                    self._evict_deleted_profile_cache(scope_key)
                    raise EiProfileDeletedError(f"Profile for scope {scope_key} was deleted during synthesis.")
                with self._lock:
                    self._profiles_by_scope[scope_key] = final_prof.model_copy(deep=True)
                    self._persisted_profile_dumps[scope_key] = final_dump
                    self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                return final_prof.model_copy(deep=True)

            # In-memory guarded save
            with self._lock:
                cur_prof = self._profiles_by_scope.get(scope_key)
                if abort_if_deleted and base_existed and cur_prof is None:
                    self._persisted_profile_dumps.pop(scope_key, None)
                    self._user_cache_exp.pop(scope_key, None)
                    raise EiProfileDeletedError(f"Profile for scope {scope_key} was deleted during synthesis.")
                if base_profile is not None:
                    merged = self._merge_synthesis_profile(
                        stored,
                        cur_prof,
                        base_profile=base_profile,
                        clear_dirty=clear_dirty,
                    )
                else:
                    merged = stored.model_copy(deep=True)
                if len(merged.processedEventIds) > MAX_PROCESSED_EVENT_IDS:
                    merged.processedEventIds = merged.processedEventIds[-MAX_PROCESSED_EVENT_IDS:]
                merged_dump = merged.model_dump(mode="json")
                self._profiles_by_scope[scope_key] = merged.model_copy(deep=True)
                self._persisted_profile_dumps[scope_key] = merged_dump
                self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                return merged.model_copy(deep=True)

        new_dump = stored.model_dump(mode="json")
        if not force_persist:
            with self._lock:
                persisted_dump = self._persisted_profile_dumps.get(scope_key)
                cache_exp = self._user_cache_exp.get(scope_key, 0.0)
                if persisted_dump is not None and time.monotonic() < cache_exp and persisted_dump == new_dump:
                    self._profiles_by_scope[scope_key] = stored.model_copy(deep=True)
                    self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                    return stored.model_copy(deep=True)
        if db is not None:
            try:
                self._user_doc(db, scope_key).set(
                    {"scopeKey": scope_key, "profile": new_dump},
                    merge=True,
                )
                with self._lock:
                    self._fs_writes += 1
                record_firestore_op(repository="ei_v3", collection="users", op_type="write", count=1)
            except Exception as exc:
                raise EiPersistenceError(f"Firestore save_profile failed ({type(exc).__name__})") from exc
        with self._lock:
            self._profiles_by_scope[scope_key] = stored.model_copy(deep=True)
            self._persisted_profile_dumps[scope_key] = new_dump
            self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
        return stored.model_copy(deep=True)

    # ------------------------------------------------------------------
    # Behavioural Event Ingestion (Idempotent + Partial Batch Ack + Dirty Flags)
    # ------------------------------------------------------------------

    def ingest_events(
        self,
        scope_key: str,
        events: List[EiV3Event],
        *,
        min_signals_for_refresh: int = 3,
    ) -> Tuple[List[str], List[str], List[RejectedEventV3], List[EiV3Event], UserUnderstandingProfileV3]:
        """Persists valid deduplicated events in batches, returning accepted/deduped/rejected IDs without running Gemini."""
        # Hydrate user doc (consent + profile) into cache before reading/mutating profile.
        self.get_consent(scope_key)

        accepted_ids: List[str] = []
        deduped_ids: List[str] = []
        rejected: List[RejectedEventV3] = []
        candidates: List[EiV3Event] = []
        seen_in_batch: Set[str] = set()

        for ev in events:
            if not ev.eventId.strip() or not ev.signalType.strip():
                rejected.append(RejectedEventV3(eventId=ev.eventId or "unknown", reason="invalid_event_fields"))
                continue
            if ev.eventId in seen_in_batch:
                deduped_ids.append(ev.eventId)
                continue
            seen_in_batch.add(ev.eventId)
            candidates.append(ev)

        newly_accepted: List[EiV3Event] = []
        db_deduped_events: List[EiV3Event] = []
        committed_profile: Optional[UserUnderstandingProfileV3] = None
        committed_profile_dump: Optional[Dict[str, Any]] = None
        db = self._require_db()
        fb_fs = _get_fb_firestore()
        if db is not None and candidates:
            # A sibling worker may have deleted events that are still cached locally.
            col = self._events_col(db, scope_key)
            try:
                refs = [col.document(_safe_doc_id(ev.eventId)) for ev in candidates]
                snaps = self._batch_get(db, refs)
                existing_docs = {getattr(s, "id", "") for s in snaps if getattr(s, "exists", False)}
                with self._lock:
                    self._fs_reads += len(refs)
                    local_seen = self._events_by_scope.get(scope_key, {})
                    stale_events = any(
                        ev.eventId in local_seen and ref.id not in existing_docs
                        for ev, ref in zip(candidates, refs)
                    )
                record_firestore_op(
                    repository="ei_v3",
                    collection="ei_v3_events",
                    op_type="batch_read",
                    count=len(refs),
                )
                if stale_events:
                    self._load_user_doc_cached(scope_key, bypass_cache=True)
                writes: List[Tuple[Any, Dict[str, Any], bool]] = []
                for ev, ref in zip(candidates, refs):
                    if ref.id in existing_docs:
                        deduped_ids.append(ev.eventId)
                        db_deduped_events.append(ev)
                        continue
                    writes.append((ref, ev.model_dump(mode="json"), False))
                    accepted_ids.append(ev.eventId)
                    newly_accepted.append(ev.model_copy(deep=True))
                if writes:
                    max_ts = max(ev.createdAtMs for ev in newly_accepted)
                    if (
                        len(writes) <= 399
                        and hasattr(db, "transaction")
                        and fb_fs is not None
                        and hasattr(fb_fs, "transactional")
                    ):
                        user_ref = self._user_doc(db, scope_key)

                        @fb_fs.transactional
                        def _txn_ingest(transaction: Any) -> Tuple[UserUnderstandingProfileV3, Dict[str, Any]]:
                            # All reads precede writes for Firestore transaction compatibility.
                            user_snap = user_ref.get(transaction=transaction)
                            user_data = user_snap.to_dict() or {} if getattr(user_snap, "exists", False) else {}
                            raw_prof = user_data.get("profile")
                            tx_prof = (
                                UserUnderstandingProfileV3.model_validate({**raw_prof, "scopeKey": scope_key})
                                if isinstance(raw_prof, dict)
                                else UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True)
                            )
                            tx_prof.consentActive = True
                            tx_prof.dirty = True
                            tx_prof.dirtySignalCount += len(newly_accepted)
                            tx_prof.totalSignalsProcessed += len(newly_accepted)
                            tx_prof.lastSignalAtMs = max(tx_prof.lastSignalAtMs, max_ts)
                            tx_prof.updatedAtMs = _utc_now_ms()
                            if len(tx_prof.processedEventIds) > MAX_PROCESSED_EVENT_IDS:
                                tx_prof.processedEventIds = tx_prof.processedEventIds[-MAX_PROCESSED_EVENT_IDS:]
                            tx_dump = tx_prof.model_dump(mode="json")
                            for ref, ev_data, _merge in writes:
                                transaction.set(ref, ev_data, merge=False)
                            transaction.set(user_ref, {"scopeKey": scope_key, "profile": tx_dump}, merge=True)
                            return tx_prof, tx_dump

                        committed_profile, committed_profile_dump = _txn_ingest(db.transaction())
                        with self._lock:
                            self._fs_reads += 1
                            self._fs_writes += len(writes) + 1
                        record_firestore_op(
                            repository="ei_v3",
                            collection="ei_v3_events",
                            op_type="write",
                            count=len(writes),
                        )
                        record_firestore_op(
                            repository="ei_v3",
                            collection="users",
                            op_type="write",
                            count=1,
                        )
                    else:
                        wcount = self._batch_set(db, writes)
                        with self._lock:
                            self._fs_writes += wcount
                        record_firestore_op(
                            repository="ei_v3",
                            collection="ei_v3_events",
                            op_type="write",
                            count=wcount,
                        )
            except Exception as exc:
                raise EiPersistenceError(f"Firestore ingest_events failed ({type(exc).__name__})") from exc
        else:
            with self._lock:
                bucket = self._events_by_scope.setdefault(scope_key, {})
                for ev in candidates:
                    if ev.eventId in bucket:
                        deduped_ids.append(ev.eventId)
                        db_deduped_events.append(ev)
                        continue
                    bucket[ev.eventId] = ev.model_copy(deep=True)
                    accepted_ids.append(ev.eventId)
                    newly_accepted.append(ev.model_copy(deep=True))
                if len(bucket) > MAX_EVENTS_PER_USER:
                    old_keys = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)[:-MAX_EVENTS_PER_USER]
                    for ok in old_keys:
                        bucket.pop(ok, None)

        repaired_profile: Optional[UserUnderstandingProfileV3] = None
        if not newly_accepted and db_deduped_events:
            max_dedup_ts = max(ev.createdAtMs for ev in db_deduped_events)
            if max_dedup_ts > 0:
                with self._lock:
                    cached_prof = self._profiles_by_scope.get(scope_key)
                needs_check = (
                    cached_prof is None
                    or cached_prof.lastSignalAtMs < max_dedup_ts
                    or (not cached_prof.dirty and cached_prof.lastSynthesizedAtMs < max_dedup_ts)
                )
                if needs_check:
                    if db is not None:
                        user_ref = self._user_doc(db, scope_key)
                        if hasattr(db, "transaction") and fb_fs is not None and hasattr(fb_fs, "transactional"):
                            @fb_fs.transactional
                            def _txn_repair_dirty(transaction: Any) -> Tuple[Optional[UserUnderstandingProfileV3], Optional[Dict[str, Any]], bool]:
                                user_snap = user_ref.get(transaction=transaction)
                                user_data = user_snap.to_dict() or {} if getattr(user_snap, "exists", False) else {}
                                raw_prof = user_data.get("profile")
                                cur = (
                                    UserUnderstandingProfileV3.model_validate({**raw_prof, "scopeKey": scope_key})
                                    if isinstance(raw_prof, dict)
                                    else UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True)
                                )
                                if cur.lastSignalAtMs < max_dedup_ts:
                                    missing_cnt = max(1, sum(1 for ev in db_deduped_events if ev.createdAtMs > cur.lastSignalAtMs))
                                    cur.consentActive = True
                                    cur.dirty = True
                                    cur.dirtySignalCount += missing_cnt
                                    cur.totalSignalsProcessed += missing_cnt
                                    cur.lastSignalAtMs = max(cur.lastSignalAtMs, max_dedup_ts)
                                    cur.updatedAtMs = _utc_now_ms()
                                    dump = cur.model_dump(mode="json")
                                    transaction.set(user_ref, {"scopeKey": scope_key, "profile": dump}, merge=True)
                                    return cur, dump, True
                                return cur, cur.model_dump(mode="json"), False

                            try:
                                r_prof, r_dump, did_repair = _txn_repair_dirty(db.transaction())
                                with self._lock:
                                    self._fs_reads += 1
                                    if did_repair:
                                        self._fs_writes += 1
                                        for ck in [k for k in self._recent_events_cache.keys() if k[0] == scope_key]:
                                            self._recent_events_cache.pop(ck, None)
                                    if r_prof is not None and r_dump is not None:
                                        self._profiles_by_scope[scope_key] = r_prof.model_copy(deep=True)
                                        self._persisted_profile_dumps[scope_key] = r_dump
                                        self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                                        if did_repair:
                                            repaired_profile = r_prof
                            except Exception as exc:
                                raise EiPersistenceError(f"Firestore ingest_events watermark repair failed ({type(exc).__name__})") from exc
                        else:
                            durable_data = self._load_user_doc_cached(scope_key, bypass_cache=True) or {}
                            raw_prof = durable_data.get("profile")
                            cur = (
                                UserUnderstandingProfileV3.model_validate({**raw_prof, "scopeKey": scope_key})
                                if isinstance(raw_prof, dict)
                                else UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True)
                            )
                            if cur.lastSignalAtMs < max_dedup_ts:
                                missing_cnt = max(1, sum(1 for ev in db_deduped_events if ev.createdAtMs > cur.lastSignalAtMs))
                                cur.consentActive = True
                                cur.dirty = True
                                cur.dirtySignalCount += missing_cnt
                                cur.totalSignalsProcessed += missing_cnt
                                cur.lastSignalAtMs = max(cur.lastSignalAtMs, max_dedup_ts)
                                cur.updatedAtMs = _utc_now_ms()
                                with self._lock:
                                    for ck in [k for k in self._recent_events_cache.keys() if k[0] == scope_key]:
                                        self._recent_events_cache.pop(ck, None)
                                repaired_profile = self.save_profile(scope_key, cur, force_persist=True)
                    else:
                        with self._lock:
                            cur_opt = self._profiles_by_scope.get(scope_key)
                            cur = (
                                cur_opt.model_copy(deep=True)
                                if cur_opt is not None
                                else UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True)
                            )
                            if cur.lastSignalAtMs < max_dedup_ts:
                                missing_cnt = max(1, sum(1 for ev in db_deduped_events if ev.createdAtMs > cur.lastSignalAtMs))
                                cur.consentActive = True
                                cur.dirty = True
                                cur.dirtySignalCount += missing_cnt
                                cur.totalSignalsProcessed += missing_cnt
                                cur.lastSignalAtMs = max(cur.lastSignalAtMs, max_dedup_ts)
                                cur.updatedAtMs = _utc_now_ms()
                                self._profiles_by_scope[scope_key] = cur.model_copy(deep=True)
                                repaired_profile = cur

        with self._lock:
            if db is not None:
                bucket = self._events_by_scope.setdefault(scope_key, {})
                for ev in newly_accepted:
                    bucket[ev.eventId] = ev.model_copy(deep=True)
                if len(bucket) > MAX_EVENTS_PER_USER:
                    old_keys = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)[:-MAX_EVENTS_PER_USER]
                    for ok in old_keys:
                        bucket.pop(ok, None)

            if committed_profile is not None and committed_profile_dump is not None:
                prof = committed_profile.model_copy(deep=True)
                self._profiles_by_scope[scope_key] = prof.model_copy(deep=True)
                self._persisted_profile_dumps[scope_key] = committed_profile_dump
                self._user_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
            elif repaired_profile is not None:
                prof = repaired_profile.model_copy(deep=True)
            else:
                prof_opt = self._profiles_by_scope.get(scope_key)
                prof = (
                    prof_opt.model_copy(deep=True)
                    if prof_opt is not None
                    else UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True)
                )
                prof.consentActive = True
                if newly_accepted:
                    max_ts = max(ev.createdAtMs for ev in newly_accepted)
                    prof.dirty = True
                    prof.dirtySignalCount += len(newly_accepted)
                    prof.totalSignalsProcessed += len(newly_accepted)
                    prof.lastSignalAtMs = max(prof.lastSignalAtMs, max_ts)
                    prof.updatedAtMs = _utc_now_ms()
                else:
                    self._profiles_by_scope[scope_key] = prof.model_copy(deep=True)

        if newly_accepted:
            with self._lock:
                for ck in [k for k in self._recent_events_cache.keys() if k[0] == scope_key]:
                    self._recent_events_cache.pop(ck, None)
            if committed_profile is None:
                prof = self.save_profile(scope_key, prof, force_persist=True)
            _sig_to_reaction = {
                "TITLE_LIKE": "explicit_like",
                "TITLE_DISLIKE": "explicit_dislike",
                "EPISODE_LIKE": "episode_like",
                "EPISODE_DISLIKE": "episode_dislike",
            }
            for ev in newly_accepted:
                mapped_action = _sig_to_reaction.get(ev.signalType.strip().upper())
                if mapped_action:
                    self.record_daily_reaction_rollup(scope_key, action=mapped_action, now_ms=ev.createdAtMs)
        return accepted_ids, deduped_ids, rejected, newly_accepted, prof.model_copy(deep=True)

    def list_recent_events(
        self,
        scope_key: str,
        limit: int = 120,
        *,
        bypass_cache: bool = False,
    ) -> List[EiV3Event]:
        db = self._require_db()
        if db is not None:
            cache_key = (scope_key, limit)
            if not bypass_cache:
                now = time.monotonic()
                with self._lock:
                    cached = self._recent_events_cache.get(cache_key)
                    if cached is not None and cached[1] > now:
                        self._recent_events_cache.move_to_end(cache_key)
                        self._cache_hits += 1
                        record_firestore_op(
                            repository="ei_v3",
                            collection="ei_v3_events",
                            op_type="cache_hit",
                            cache_status="hit",
                        )
                        return [e.model_copy(deep=True) for e in cached[0]]
            try:
                col = self._events_col(db, scope_key)
                fb_fs = _get_fb_firestore()
                direction = fb_fs.Query.DESCENDING if fb_fs and hasattr(fb_fs, "Query") else "DESCENDING"
                snaps = list(col.order_by("createdAtMs", direction=direction).limit(limit).stream())
                read_count = max(1, len(snaps))
                with self._lock:
                    self._fs_reads += read_count
                    self._cache_misses += 1
                record_firestore_op(
                    repository="ei_v3",
                    collection="ei_v3_events",
                    op_type="query",
                    count=read_count,
                    cache_status="miss",
                )
                events = [EiV3Event.model_validate(s.to_dict()) for s in snaps if isinstance(s.to_dict(), dict)]
                events.sort(key=lambda e: e.createdAtMs)
                with self._lock:
                    self._recent_events_cache[cache_key] = (
                        [e.model_copy(deep=True) for e in events],
                        time.monotonic() + USER_STATE_CACHE_TTL_SEC,
                    )
                    self._recent_events_cache.move_to_end(cache_key)
                    while len(self._recent_events_cache) > 512:
                        self._recent_events_cache.popitem(last=False)
                return events
            except Exception as exc:
                raise EiPersistenceError(f"Firestore list_recent_events failed ({type(exc).__name__})") from exc
        with self._lock:
            items = list(self._events_by_scope.get(scope_key, {}).values())
            items.sort(key=lambda e: e.createdAtMs)
            return [e.model_copy(deep=True) for e in items[-limit:]]

    # ------------------------------------------------------------------
    # Distributed Single-Flight Refresh Lease & Snapshot Persistence
    # ------------------------------------------------------------------

    def try_acquire_refresh_lease(
        self,
        scope_key: str,
        *,
        owner_id: str,
        ttl_sec: float = 45.0,
        max_per_hour: int = 12,
    ) -> Tuple[bool, str]:
        """Acquires a Firestore-backed single-flight refresh lease atomically when transactions are available."""
        now_ms = _utc_now_ms()
        hour_ago = now_ms - 3_600_000
        db = self._require_db()
        fb_fs = _get_fb_firestore()

        if db is not None and hasattr(db, "transaction") and fb_fs is not None and hasattr(fb_fs, "transactional"):
            user_ref = self._user_doc(db, scope_key)

            @fb_fs.transactional
            def _txn_acquire(transaction: Any) -> Tuple[bool, str, Optional[Dict[str, Any]], List[int]]:
                snap = user_ref.get(transaction=transaction)
                data = snap.to_dict() or {} if getattr(snap, "exists", False) else {}
                remote_ts = data.get("refreshTimestamps")
                recent_reqs = sorted(
                    {int(ts) for ts in remote_ts if isinstance(ts, (int, float)) and int(ts) >= hour_ago}
                ) if isinstance(remote_ts, list) else []
                if len(recent_reqs) >= max_per_hour:
                    return False, "hourly_rate_limited", data.get("lease"), recent_reqs
                cur_lease = data.get("lease")
                if isinstance(cur_lease, dict) and int(cur_lease.get("expiresAtMs") or 0) > now_ms:
                    if cur_lease.get("ownerId") != owner_id:
                        return False, "lease_held", cur_lease, recent_reqs
                lease_doc = {
                    "ownerId": owner_id,
                    "acquiredAtMs": now_ms,
                    "expiresAtMs": now_ms + int(ttl_sec * 1000),
                }
                recent_reqs.append(now_ms)
                persisted_ts = recent_reqs[-max(max_per_hour, 24) :]
                transaction.set(
                    user_ref,
                    {"scopeKey": scope_key, "lease": lease_doc, "refreshTimestamps": persisted_ts},
                    merge=True,
                )
                return True, owner_id, lease_doc, persisted_ts

            try:
                ok, reason, lease_doc, persisted_ts = _txn_acquire(db.transaction())
                with self._lock:
                    self._fs_reads += 1
                    if ok:
                        self._fs_writes += 1
                    if isinstance(lease_doc, dict):
                        self._leases_by_scope[scope_key] = dict(lease_doc)
                    self._refresh_timestamps_by_scope[scope_key] = list(persisted_ts)
                    self._evict_if_needed_locked()
                return ok, reason
            except Exception as exc:
                logger.warning("Transactional refresh lease fallback (%s): %s", scope_key, type(exc).__name__)

        if db is not None:
            try:
                snap = self._user_doc(db, scope_key).get()
                with self._lock:
                    self._fs_reads += 1
                    data = snap.to_dict() or {} if getattr(snap, "exists", False) else {}
                    remote_lease = data.get("lease")
                    if isinstance(remote_lease, dict):
                        self._leases_by_scope[scope_key] = dict(remote_lease)
                    else:
                        self._leases_by_scope.pop(scope_key, None)
                    remote_ts = data.get("refreshTimestamps")
                    if isinstance(remote_ts, list):
                        merged = sorted({int(ts) for ts in remote_ts if isinstance(ts, (int, float)) and int(ts) >= hour_ago})
                        local = [ts for ts in self._refresh_timestamps_by_scope.get(scope_key, []) if ts >= hour_ago]
                        self._refresh_timestamps_by_scope[scope_key] = sorted(set(merged + local))
            except Exception as exc:
                logger.warning("Failed to read fresh refresh lease: %s", type(exc).__name__)

        with self._lock:
            recent_reqs = [ts for ts in self._refresh_timestamps_by_scope.get(scope_key, []) if ts >= hour_ago]
            self._refresh_timestamps_by_scope[scope_key] = recent_reqs
            if len(recent_reqs) >= max_per_hour:
                return False, "hourly_rate_limited"

            cur_lease = self._leases_by_scope.get(scope_key)
            if cur_lease and int(cur_lease.get("expiresAtMs") or 0) > now_ms:
                if cur_lease.get("ownerId") != owner_id:
                    return False, "lease_held"
            lease_doc = {
                "ownerId": owner_id,
                "acquiredAtMs": now_ms,
                "expiresAtMs": now_ms + int(ttl_sec * 1000),
            }
            self._leases_by_scope[scope_key] = lease_doc
            recent_reqs.append(now_ms)
            persisted_ts = recent_reqs[-max(max_per_hour, 24) :]
            self._refresh_timestamps_by_scope[scope_key] = persisted_ts
            self._evict_if_needed_locked()

        if db is not None:
            try:
                self._user_doc(db, scope_key).set(
                    {"scopeKey": scope_key, "lease": lease_doc, "refreshTimestamps": persisted_ts},
                    merge=True,
                )
                with self._lock:
                    self._fs_writes += 1
            except Exception as exc:
                logger.warning("Failed to persist refresh lease: %s", type(exc).__name__)
        return True, owner_id

    def release_refresh_lease(self, scope_key: str, owner_id: str) -> None:
        with self._lock:
            cur = self._leases_by_scope.get(scope_key)
            if cur and cur.get("ownerId") != owner_id:
                return
            self._leases_by_scope.pop(scope_key, None)
        db = self._require_db()
        if db is not None:
            try:
                self._user_doc(db, scope_key).set({"lease": None}, merge=True)
                with self._lock:
                    self._fs_writes += 1
            except Exception:
                pass

    def get_snapshot(self, scope_key: str) -> Optional[HomepageCompositionV3]:
        with self._lock:
            exp = self._snapshot_cache_exp.get(scope_key, 0.0)
            if time.monotonic() < exp and scope_key in self._snapshots_by_scope:
                self._cache_hits += 1
                return self._snapshots_by_scope[scope_key].model_copy(deep=True)
        db = self._require_db()
        if db is not None:
            try:
                snap = self._meta_doc(db, scope_key, "snapshot").get()
                with self._lock:
                    self._fs_reads += 1
                if getattr(snap, "exists", False):
                    data = snap.to_dict()
                    if isinstance(data, dict):
                        comp = HomepageCompositionV3.model_validate(data)
                        with self._lock:
                            self._snapshots_by_scope[scope_key] = comp.model_copy(deep=True)
                            self._snapshot_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                            self._evict_if_needed_locked()
                        return comp
            except Exception as exc:
                raise EiPersistenceError(f"Firestore get_snapshot failed ({type(exc).__name__})") from exc
        with self._lock:
            s = self._snapshots_by_scope.get(scope_key)
            return s.model_copy(deep=True) if s else None

    def save_snapshot(self, scope_key: str, snapshot: HomepageCompositionV3) -> HomepageCompositionV3:
        stored = snapshot.model_copy(deep=True)
        stored.scopeKey = scope_key
        db = self._require_db()
        if db is not None:
            try:
                self._meta_doc(db, scope_key, "snapshot").set(stored.model_dump(mode="json"))
                with self._lock:
                    self._fs_writes += 1
            except Exception as exc:
                raise EiPersistenceError(f"Firestore save_snapshot failed ({type(exc).__name__})") from exc
        with self._lock:
            self._snapshots_by_scope[scope_key] = stored.model_copy(deep=True)
            self._snapshot_cache_exp[scope_key] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
            self._evict_if_needed_locked()
        return stored.model_copy(deep=True)

    def invalidate_snapshot(self, scope_key: str) -> bool:
        """Deletes persisted snapshot (if any) and evicts in-memory snapshot cache for scope_key."""
        removed = False
        db = self._require_db()
        if db is not None:
            try:
                self._meta_doc(db, scope_key, "snapshot").delete()
                with self._lock:
                    self._fs_writes += 1
                removed = True
            except Exception as exc:
                logger.debug("Snapshot delete skipped (%s): %s", scope_key, type(exc).__name__)
        with self._lock:
            if scope_key in self._snapshots_by_scope:
                self._snapshots_by_scope.pop(scope_key, None)
                removed = True
            self._snapshot_cache_exp.pop(scope_key, None)
        return removed

    # ------------------------------------------------------------------
    # Feedback & Evaluation Loop (Idempotent + Pre-Aggregated Metrics)
    # ------------------------------------------------------------------

    def ingest_feedback(
        self,
        scope_key: str,
        events: List[FeedbackEventV3],
    ) -> Tuple[List[str], List[str], EvaluationMetricsV3]:
        self.get_consent(scope_key)
        if not events:
            return [], [], self.get_evaluation_metrics(scope_key)

        accepted_ids: List[str] = []
        deduped_ids: List[str] = []
        unique: List[FeedbackEventV3] = []
        seen: Set[str] = set()
        for ev in events:
            if ev.feedbackId in seen:
                deduped_ids.append(ev.feedbackId)
                continue
            seen.add(ev.feedbackId)
            unique.append(ev)

        new_items: List[FeedbackEventV3] = []
        db = self._require_db()
        if db is not None and unique:
            col = self._feedback_col(db, scope_key)
            try:
                refs = [col.document(_safe_doc_id(ev.feedbackId)) for ev in unique]
                snaps = self._batch_get(db, refs)
                with self._lock:
                    self._fs_reads += len(refs)
                record_firestore_op(
                    repository="ei_v3",
                    collection="ei_v3_feedback",
                    op_type="batch_read",
                    count=len(refs),
                )
                existing_ids = {getattr(s, "id", "") for s in snaps if getattr(s, "exists", False)}
                writes: List[Tuple[Any, Dict[str, Any], bool]] = []
                for ev, ref in zip(unique, refs):
                    if _safe_doc_id(ev.feedbackId) in existing_ids:
                        deduped_ids.append(ev.feedbackId)
                        continue
                    writes.append((ref, ev.model_dump(mode="json"), False))
                    accepted_ids.append(ev.feedbackId)
                    new_items.append(ev.model_copy(deep=True))
                if writes:
                    wcount = self._batch_set(db, writes)
                    with self._lock:
                        self._fs_writes += wcount
                    record_firestore_op(
                        repository="ei_v3",
                        collection="ei_v3_feedback",
                        op_type="write",
                        count=wcount,
                    )
            except Exception as exc:
                raise EiPersistenceError(f"Firestore ingest_feedback failed ({type(exc).__name__})") from exc
            if scope_key not in self._metrics_by_scope:
                self.get_evaluation_metrics(scope_key)
        else:
            with self._lock:
                bucket = self._feedback_by_scope.setdefault(scope_key, {})
                for ev in unique:
                    if ev.feedbackId in bucket:
                        deduped_ids.append(ev.feedbackId)
                        continue
                    bucket[ev.feedbackId] = ev.model_copy(deep=True)
                    accepted_ids.append(ev.feedbackId)
                    new_items.append(ev.model_copy(deep=True))
                if len(bucket) > MAX_FEEDBACK_PER_USER:
                    old = sorted(bucket.keys(), key=lambda k: bucket[k].createdAtMs)[:-MAX_FEEDBACK_PER_USER]
                    for ok in old:
                        bucket.pop(ok, None)

        metrics = self._apply_feedback_to_metrics(scope_key, new_items, mirror_to_bucket=(db is not None))
        if new_items:
            self.record_aggregate_quality_rollup(scope_key, new_items)
        if db is not None and new_items:
            try:
                self._meta_doc(db, scope_key, "metrics").set(metrics.model_dump(mode="json"))
                with self._lock:
                    self._fs_writes += 1
            except Exception:
                pass
        return accepted_ids, deduped_ids, metrics

    def _apply_feedback_to_metrics(
        self,
        scope_key: str,
        events: List[FeedbackEventV3],
        *,
        mirror_to_bucket: bool = False,
    ) -> EvaluationMetricsV3:
        with self._lock:
            m = self._metrics_by_scope.setdefault(scope_key, EvaluationMetricsV3()).model_copy(deep=True)
            strat_map = {k: dict(v) for k, v in m.strategyBreakdown.items()}
            fb_bucket = self._feedback_by_scope.setdefault(scope_key, {})
            existing_mem_keys: Set[str] = {ev.mediaKey for ev in fb_bucket.values() if ev.mediaKey}
            existing_mem_genres: Set[str] = {
                g.lower() for ev in fb_bucket.values() for g in ev.genres if g.strip()
            }
            new_keys_seen: Set[str] = set()
            new_genres_seen: Set[str] = set()

            for ev in events:
                if ev.mediaKey and ev.mediaKey not in existing_mem_keys:
                    new_keys_seen.add(ev.mediaKey)
                for g in ev.genres:
                    gl = g.strip().lower()
                    if gl and gl not in existing_mem_genres:
                        new_genres_seen.add(gl)
                if mirror_to_bucket:
                    fb_bucket[ev.feedbackId] = ev.model_copy(deep=True)
                strat = (ev.strategy or "unknown")[:48]
                sb = strat_map.setdefault(strat, {"impressions": 0, "opens": 0, "dismissals": 0, "completions": 0})
                if ev.action == "impression":
                    m.impressions += 1
                    sb["impressions"] = sb.get("impressions", 0) + 1
                elif ev.action == "open":
                    m.opens += 1
                    sb["opens"] = sb.get("opens", 0) + 1
                elif ev.action == "dismiss":
                    m.dismissals += 1
                    sb["dismissals"] = sb.get("dismissals", 0) + 1
                elif ev.action == "playback_start":
                    m.playbackStarts += 1
                    if ev.completed:
                        m.completions += 1
                        sb["completions"] = sb.get("completions", 0) + 1
                elif ev.action == "playback_complete":
                    m.completions += 1
                    sb["completions"] = sb.get("completions", 0) + 1
                elif ev.action == "watchlist_add":
                    m.watchlistAdds += 1
                if ev.watchDurationMs:
                    m.totalWatchDurationMs += int(ev.watchDurationMs)

            if mirror_to_bucket and len(fb_bucket) > MAX_FEEDBACK_PER_USER:
                old = sorted(fb_bucket.keys(), key=lambda k: fb_bucket[k].createdAtMs)[:-MAX_FEEDBACK_PER_USER]
                for ok in old:
                    fb_bucket.pop(ok, None)

            denom = max(1, m.impressions)
            m.openRate = round(m.opens / denom, 4)
            m.playbackConversionRate = round(m.playbackStarts / denom, 4)
            m.completionContributionRate = round(m.completions / denom, 4)
            m.watchlistConversionRate = round(m.watchlistAdds / denom, 4)
            m.dismissalRate = round(m.dismissals / denom, 4)
            m.uniqueRecommendedCount = max(
                len(existing_mem_keys | new_keys_seen),
                m.uniqueRecommendedCount + len(new_keys_seen),
            )
            m.uniqueGenresExploredCount = max(
                len(existing_mem_genres | new_genres_seen),
                m.uniqueGenresExploredCount + len(new_genres_seen),
            )
            m.strategyBreakdown = strat_map
            self._metrics_by_scope[scope_key] = m
            self._evict_if_needed_locked()
            return m.model_copy(deep=True)

    def get_evaluation_metrics(self, scope_key: str) -> EvaluationMetricsV3:
        db = self._require_db()
        if db is not None and scope_key not in self._metrics_by_scope:
            try:
                snap = self._meta_doc(db, scope_key, "metrics").get()
                with self._lock:
                    self._fs_reads += 1
                record_firestore_op(repository="ei_v3", collection="meta_metrics", op_type="point_read", count=1)
                if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                    loaded = EvaluationMetricsV3.model_validate(snap.to_dict())
                else:
                    loaded = EvaluationMetricsV3()
                with self._lock:
                    self._metrics_by_scope[scope_key] = loaded
            except Exception:
                pass
        with self._lock:
            return self._metrics_by_scope.get(scope_key, EvaluationMetricsV3()).model_copy(deep=True)

    # ------------------------------------------------------------------
    # Durable Aggregate Rollups & Immediate Snapshot Pruning
    # ------------------------------------------------------------------

    @staticmethod
    def _utc_day_key(now_ms: Optional[int] = None) -> str:
        ts_sec = ((now_ms if now_ms and now_ms > 0 else _utc_now_ms()) / 1000.0)
        return time.strftime("%Y-%m-%d", time.gmtime(ts_sec))

    @staticmethod
    def _anon_scope_hash(scope_key: str) -> str:
        return hashlib.sha256((scope_key or "").encode("utf-8")).hexdigest()[:16]

    def record_daily_reaction_rollup(
        self,
        scope_key: str,
        *,
        action: str,
        now_ms: Optional[int] = None,
    ) -> None:
        field_map = {
            "explicit_like": "titleLikes",
            "explicit_dislike": "titleDislikes",
            "episode_like": "episodeLikes",
            "episode_dislike": "episodeDislikes",
            "dismiss": "dismissals",
            "unhide": "unhides",
            "reaction_cleared": "reactionsCleared",
        }
        norm_action = (action or "").strip().lower()
        target_field = field_map.get(norm_action)
        if not target_field:
            return
        cur_ms = now_ms if now_ms and now_ms > 0 else _utc_now_ms()
        day = self._utc_day_key(cur_ms)
        scope_hash = self._anon_scope_hash(scope_key)
        db = self._require_db()

        doc: Dict[str, Any] = {}
        with self._lock:
            existing = self._daily_stats_by_day.get(day)
            if existing is None:
                existing = {
                    "day": day,
                    "titleLikes": 0,
                    "titleDislikes": 0,
                    "episodeLikes": 0,
                    "episodeDislikes": 0,
                    "dismissals": 0,
                    "unhides": 0,
                    "reactionsCleared": 0,
                    "scopeHashes": [],
                    "updatedAtMs": cur_ms,
                }
            else:
                existing = dict(existing)
                existing["scopeHashes"] = list(existing.get("scopeHashes") or [])
            doc = existing

        def _merge_daily(base_doc: Dict[str, Any]) -> Dict[str, Any]:
            merged = dict(base_doc)
            merged["day"] = day
            for k in ("titleLikes", "titleDislikes", "episodeLikes", "episodeDislikes", "dismissals", "unhides", "reactionsCleared"):
                merged[k] = int(merged.get(k) or 0)
            merged[target_field] = int(merged.get(target_field) or 0) + 1
            hashes = list(merged.get("scopeHashes") or [])
            if scope_hash and scope_hash not in hashes:
                hashes.append(scope_hash)
                hashes = hashes[-5000:]
            merged["scopeHashes"] = hashes
            merged["scopesWithReactions"] = len(hashes)
            merged["updatedAtMs"] = max(int(merged.get("updatedAtMs") or 0), cur_ms)
            return merged

        persisted_tx = False
        if db is not None:
            doc_ref = self._daily_stats_col(db).document(day)
            try:
                fb_fs = None
                try:
                    from firebase_admin import firestore as fb_fs  # type: ignore
                except Exception:
                    fb_fs = None

                def _tx_apply(tx: Any) -> Dict[str, Any]:
                    snap = doc_ref.get(transaction=tx)
                    with self._lock:
                        self._fs_reads += 1
                    remote = snap.to_dict() if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict) else {}
                    updated_doc = _merge_daily(remote)
                    tx.set(doc_ref, updated_doc, merge=True)
                    with self._lock:
                        self._fs_writes += 1
                    return updated_doc

                doc = self._run_db_tx(db, fb_fs, _tx_apply)
                persisted_tx = True
            except RuntimeError:
                persisted_tx = False
            except Exception as exc:
                logger.debug("Daily reaction rollup tx skipped (%s): %s", day, type(exc).__name__)
                persisted_tx = False

        if not persisted_tx:
            if db is not None:
                try:
                    snap = self._daily_stats_col(db).document(day).get()
                    with self._lock:
                        self._fs_reads += 1
                    if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                        remote = snap.to_dict() or {}
                        for k in ("titleLikes", "titleDislikes", "episodeLikes", "episodeDislikes", "dismissals", "unhides", "reactionsCleared"):
                            doc[k] = max(int(doc.get(k) or 0), int(remote.get(k) or 0))
                        merged_hashes = list(dict.fromkeys([*(remote.get("scopeHashes") or []), *(doc.get("scopeHashes") or [])]))
                        doc["scopeHashes"] = merged_hashes[-5000:]
                except Exception as exc:
                    logger.debug("Daily reaction rollup read skipped (%s): %s", day, type(exc).__name__)

            doc = _merge_daily(doc)

            if db is not None:
                try:
                    self._daily_stats_col(db).document(day).set(doc, merge=True)
                    with self._lock:
                        self._fs_writes += 1
                except Exception as exc:
                    logger.debug("Daily reaction rollup write skipped (%s): %s", day, type(exc).__name__)

        with self._lock:
            self._daily_stats_by_day[day] = doc
            if len(self._daily_stats_by_day) > 90:
                oldest = sorted(self._daily_stats_by_day.keys())[:-90]
                for ok in oldest:
                    self._daily_stats_by_day.pop(ok, None)
            self._daily_stats_cache_exp = time.monotonic() + USER_STATE_CACHE_TTL_SEC

    def record_aggregate_quality_rollup(
        self,
        scope_key: str,
        events: List[FeedbackEventV3],
    ) -> None:
        if not events:
            return
        cur_ms = _utc_now_ms()
        scope_hash = self._anon_scope_hash(scope_key)
        db = self._require_db()

        with self._lock:
            doc = dict(self._aggregate_quality_rollup) if self._aggregate_quality_rollup else {}
            doc["activeScopeHashes"] = list(doc.get("activeScopeHashes") or [])

        def _merge_agg(base_doc: Dict[str, Any]) -> Dict[str, Any]:
            merged = dict(base_doc)
            for ev in events:
                if ev.action == "impression":
                    merged["impressions"] = int(merged.get("impressions") or 0) + 1
                elif ev.action == "open":
                    merged["opens"] = int(merged.get("opens") or 0) + 1
                elif ev.action == "dismiss":
                    merged["dismissals"] = int(merged.get("dismissals") or 0) + 1
                elif ev.action == "playback_start":
                    merged["playbackStarts"] = int(merged.get("playbackStarts") or 0) + 1
                    if ev.completed:
                        merged["completions"] = int(merged.get("completions") or 0) + 1
                elif ev.action == "playback_complete":
                    merged["completions"] = int(merged.get("completions") or 0) + 1
                elif ev.action == "watchlist_add":
                    merged["watchlistAdds"] = int(merged.get("watchlistAdds") or 0) + 1
                elif ev.action == "explicit_like":
                    merged["explicitLikes"] = int(merged.get("explicitLikes") or 0) + 1
                elif ev.action == "explicit_dislike":
                    merged["explicitDislikes"] = int(merged.get("explicitDislikes") or 0) + 1
                elif ev.action == "reaction_cleared":
                    merged["reactionsCleared"] = int(merged.get("reactionsCleared") or 0) + 1
                elif ev.action == "unhide":
                    merged["unhides"] = int(merged.get("unhides") or 0) + 1

            hashes = list(merged.get("activeScopeHashes") or [])
            if scope_hash and scope_hash not in hashes:
                hashes.append(scope_hash)
                hashes = hashes[-5000:]
            merged["activeScopeHashes"] = hashes
            imp = int(merged.get("impressions") or 0)
            opn = int(merged.get("opens") or 0)
            cmp_ = int(merged.get("completions") or 0)
            merged["activeScopesSampled"] = len(hashes)
            merged["openRate"] = round(opn / imp, 4) if imp > 0 else None
            merged["completionRate"] = round(cmp_ / imp, 4) if imp > 0 else None
            merged["updatedAtMs"] = max(int(merged.get("updatedAtMs") or 0), cur_ms)
            return merged

        persisted_tx = False
        if db is not None:
            agg_ref = self._global_meta_doc(db, "aggregate_quality")
            try:
                fb_fs = None
                try:
                    from firebase_admin import firestore as fb_fs  # type: ignore
                except Exception:
                    fb_fs = None

                def _tx_apply_agg(tx: Any) -> Dict[str, Any]:
                    snap = agg_ref.get(transaction=tx)
                    with self._lock:
                        self._fs_reads += 1
                    remote = snap.to_dict() if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict) else {}
                    updated_doc = _merge_agg(remote)
                    tx.set(agg_ref, updated_doc, merge=True)
                    with self._lock:
                        self._fs_writes += 1
                    return updated_doc

                doc = self._run_db_tx(db, fb_fs, _tx_apply_agg)
                persisted_tx = True
            except RuntimeError:
                persisted_tx = False
            except Exception as exc:
                logger.debug("Aggregate quality rollup tx skipped: %s", type(exc).__name__)
                persisted_tx = False

        if not persisted_tx:
            if db is not None:
                try:
                    snap = self._global_meta_doc(db, "aggregate_quality").get()
                    with self._lock:
                        self._fs_reads += 1
                    if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                        remote = snap.to_dict() or {}
                        for k in ("impressions", "opens", "dismissals", "playbackStarts", "completions", "watchlistAdds", "explicitLikes", "explicitDislikes", "reactionsCleared", "unhides"):
                            doc[k] = max(int(doc.get(k) or 0), int(remote.get(k) or 0))
                        merged_hashes = list(dict.fromkeys([*(remote.get("activeScopeHashes") or []), *(doc.get("activeScopeHashes") or [])]))
                        doc["activeScopeHashes"] = merged_hashes[-5000:]
                except Exception as exc:
                    logger.debug("Aggregate quality rollup read skipped: %s", type(exc).__name__)

            doc = _merge_agg(doc)

            if db is not None:
                try:
                    self._global_meta_doc(db, "aggregate_quality").set(doc, merge=True)
                    with self._lock:
                        self._fs_writes += 1
                except Exception as exc:
                    logger.debug("Aggregate quality rollup write skipped: %s", type(exc).__name__)

        with self._lock:
            self._aggregate_quality_rollup = doc
            self._aggregate_quality_cache_exp = time.monotonic() + USER_STATE_CACHE_TTL_SEC

    def get_durable_reaction_rollups(self, days: int = 30) -> Dict[str, Any]:
        db = self._require_db()
        now = time.monotonic()
        with self._lock:
            local_days = {k: dict(v) for k, v in self._daily_stats_by_day.items()}
            cache_fresh = now < self._daily_stats_cache_exp

        if db is not None and not cache_fresh:
            try:
                col = self._daily_stats_col(db)
                limit_n = max(1, min(days, 90))
                if hasattr(col, "order_by") and hasattr(col, "limit"):
                    try:
                        q = col.order_by("day", direction="DESCENDING").limit(limit_n)
                        snaps = list(q.stream())
                    except Exception:
                        snaps = list(col.limit(limit_n).stream())
                elif hasattr(col, "limit"):
                    snaps = list(col.limit(limit_n).stream())
                else:
                    snaps = list(col.stream())
                with self._lock:
                    self._fs_reads += max(1, len(snaps))
                for s in snaps:
                    d = s.to_dict() if hasattr(s, "to_dict") else None
                    if isinstance(d, dict) and d.get("day"):
                        day_key = str(d["day"])
                        cur = local_days.get(day_key)
                        if cur is None or int(d.get("updatedAtMs") or 0) >= int(cur.get("updatedAtMs") or 0):
                            local_days[day_key] = dict(d)
                with self._lock:
                    self._daily_stats_by_day.update(local_days)
                    self._daily_stats_cache_exp = time.monotonic() + USER_STATE_CACHE_TTL_SEC
            except Exception as exc:
                logger.debug("Durable reaction rollup fetch skipped: %s", type(exc).__name__)

        title_likes = 0
        title_dislikes = 0
        episode_likes = 0
        episode_dislikes = 0
        dismissals = 0
        unhides = 0
        reactions_cleared = 0
        all_scope_hashes: Set[str] = set()
        for d in local_days.values():
            title_likes += int(d.get("titleLikes") or 0)
            title_dislikes += int(d.get("titleDislikes") or 0)
            episode_likes += int(d.get("episodeLikes") or 0)
            episode_dislikes += int(d.get("episodeDislikes") or 0)
            dismissals += int(d.get("dismissals") or 0)
            unhides += int(d.get("unhides") or 0)
            reactions_cleared += int(d.get("reactionsCleared") or 0)
            for sh in d.get("scopeHashes") or []:
                if isinstance(sh, str) and sh:
                    all_scope_hashes.add(sh)

        return {
            "titleLikes": title_likes,
            "titleDislikes": title_dislikes,
            "episodeLikes": episode_likes,
            "episodeDislikes": episode_dislikes,
            "dismissals": dismissals,
            "unhides": unhides,
            "reactionsCleared": reactions_cleared,
            "total": title_likes + title_dislikes + episode_likes + episode_dislikes,
            "scopesWithReactions": len(all_scope_hashes),
            "daysSampled": len(local_days),
        }

    def get_durable_aggregate_quality(self) -> Dict[str, Any]:
        db = self._require_db()
        now = time.monotonic()
        with self._lock:
            local = dict(self._aggregate_quality_rollup)
            cache_fresh = now < self._aggregate_quality_cache_exp

        if db is not None and not cache_fresh:
            try:
                snap = self._global_meta_doc(db, "aggregate_quality").get()
                with self._lock:
                    self._fs_reads += 1
                if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                    remote = snap.to_dict() or {}
                    local = dict(remote)
                    with self._lock:
                        self._aggregate_quality_rollup = dict(remote)
                        self._aggregate_quality_cache_exp = time.monotonic() + USER_STATE_CACHE_TTL_SEC
            except Exception as exc:
                logger.debug("Durable aggregate quality fetch skipped: %s", type(exc).__name__)

        if not local:
            return {}
        imp = int(local.get("impressions") or 0)
        opn = int(local.get("opens") or 0)
        dis = int(local.get("dismissals") or 0)
        cmp_ = int(local.get("completions") or 0)
        return {
            "activeScopesSampled": int(local.get("activeScopesSampled") or len(local.get("activeScopeHashes") or [])),
            "impressions": imp,
            "opens": opn,
            "dismissals": dis,
            "completions": cmp_,
            "openRate": round(opn / imp, 4) if imp > 0 else None,
            "completionRate": round(cmp_ / imp, 4) if imp > 0 else None,
        }

    def prune_titles_from_snapshot(self, scope_key: str, media_keys: Set[str]) -> bool:
        """Immediately prunes dismissed/disliked titles from cached snapshot (Next Best Watch, Tonight's 3, Backups, Rails)."""
        clean_keys = {k.strip() for k in media_keys if k and k.strip()}
        if not clean_keys:
            return False
        snap = self.get_snapshot(scope_key)
        if snap is None:
            return False

        def _matches(item: Any) -> bool:
            mk = getattr(item, "mediaKey", "") or ""
            cid = getattr(item, "canonicalId", "") or ""
            return (mk in clean_keys) or (bool(cid) and cid in clean_keys)

        changed = False
        updated = snap.model_copy(deep=True)

        # Prune rails
        new_rails = []
        for rail in updated.rails:
            kept = [it for it in rail.items if not _matches(it)]
            if len(kept) != len(rail.items):
                changed = True
            if kept:
                rail.items = kept
                new_rails.append(rail)
            elif rail.items:
                changed = True
        updated.rails = new_rails

        # Prune eiHeroPicks and surpriseMe
        new_hero = [it for it in updated.eiHeroPicks if not _matches(it)]
        if len(new_hero) != len(updated.eiHeroPicks):
            changed = True
            updated.eiHeroPicks = new_hero
        if updated.surpriseMe is not None and _matches(updated.surpriseMe):
            changed = True
            updated.surpriseMe = None

        # Prune tonightsBackups & tonightsThree (promote from backups if needed)
        orig_backups = list(updated.tonightsBackups)
        kept_backups = [p for p in orig_backups if not _matches(p)]
        if len(kept_backups) != len(orig_backups):
            changed = True

        orig_t3 = list(updated.tonightsThree)
        kept_t3 = [p for p in orig_t3 if not _matches(p)]
        if len(kept_t3) != len(orig_t3):
            changed = True
            while len(kept_t3) < 3 and kept_backups:
                promoted = kept_backups.pop(0)
                kept_t3.append(promoted)
        updated.tonightsThree = kept_t3
        updated.tonightsBackups = kept_backups

        # Prune nextBestWatch (promote first remaining tonight pick if needed)
        if updated.nextBestWatch is not None and _matches(updated.nextBestWatch):
            changed = True
            if updated.tonightsThree:
                p0 = updated.tonightsThree[0]
                from ei.v3_models import NextBestWatchDecisionV3

                updated.nextBestWatch = NextBestWatchDecisionV3(
                    mediaKey=p0.mediaKey,
                    canonicalId=p0.canonicalId,
                    title=p0.title,
                    posterUrl=p0.posterUrl,
                    backdropUrl=p0.backdropUrl,
                    kind=p0.kind,
                    runtimeMinutes=p0.runtimeMinutes,
                    genres=list(p0.genres),
                    moodTags=list(p0.moodTags),
                    streamStatus=p0.streamStatus,
                    whyThisReason=p0.whyThisReason,
                    evidenceType=p0.evidenceType,
                    confidence=p0.confidence,
                    score=p0.score,
                )
            else:
                updated.nextBestWatch = None

        if changed:
            self.save_snapshot(scope_key, updated)
        return changed

    # ------------------------------------------------------------------
    # Sharded Canonical Content Intelligence Index (8 Shards)
    # ------------------------------------------------------------------

    @staticmethod
    def _index_catalog_record(
        cid: str,
        rec: CatalogRecordV3,
        ext_map: Dict[str, str],
        prov_map: Dict[str, str],
        ty_map: Dict[str, str],
    ) -> None:
        if rec.mediaKey:
            prov_map[rec.mediaKey] = cid
        if rec.providerId and rec.titleId:
            prov_map[f"{rec.providerId}:{rec.titleId}"] = cid
        for pkey, pval in rec.providers.items():
            prov_map[f"{pval.providerId}:{pval.providerItemId}"] = cid
            if pval.mediaKey:
                prov_map[pval.mediaKey] = cid
            if pkey and ":" in pkey:
                prov_map[pkey] = cid
        if rec.imdbId:
            ext_map[f"imdb:{rec.imdbId.strip().lower()}"] = cid
        if rec.tmdbId:
            ext_map[f"tmdb:{rec.tmdbId.strip().lower()}"] = cid
        norm = rec.normalizedTitle or _catalog_norm_title(rec.title)
        if norm and rec.releaseYear:
            ctype = (rec.contentType or rec.format or "movie").lower()
            ty_map[f"{ctype}:{norm}:{rec.releaseYear}"] = cid

    def _rebuild_catalog_indexes_locked(self) -> None:
        prov_map: Dict[str, str] = {}
        ext_map: Dict[str, str] = {}
        ty_map: Dict[str, str] = {}
        cids_set: Set[str] = set()
        for shard in self._catalog_shards.values():
            for cid, rec in shard.records.items():
                cids_set.add(cid)
                self._index_catalog_record(cid, rec, ext_map, prov_map, ty_map)
        self._canonical_ids_set = cids_set
        self._provider_to_canonical = prov_map
        self._ext_id_to_canonical = ext_map
        self._title_year_to_canonical = ty_map

    def invalidate_catalog_cache(self) -> None:
        with self._lock:
            self._catalog_shards = {}
            self._manifest_shards = {}
            self._manifests_have_lookup_index = False
            self._point_record_cache.clear()
            self._point_record_miss_exp.clear()
            self._canonical_ids_set = set()
            self._provider_to_canonical = {}
            self._ext_id_to_canonical = {}
            self._title_year_to_canonical = {}
            self._catalog_cache_exp = 0.0
            self._index_cache_exp = 0.0
            self._serving_pool_records = None
            self._serving_pool_cache_exp = 0.0
            self._scoring_index = None
            self._scoring_index_pos.clear()
            self._scoring_index_exp = 0.0
            self._last_published_gen = 0

    def _cache_point_record_locked(self, cid: str, rec: CatalogRecordV3) -> None:
        self._point_record_miss_exp.pop(cid, None)
        if len(self._point_record_cache) >= MAX_POINT_RECORD_CACHE_ENTRIES:
            oldest_key = min(self._point_record_cache, key=lambda k: self._point_record_cache[k][1])
            self._point_record_cache.pop(oldest_key, None)
        self._point_record_cache[cid] = (rec.model_copy(deep=True), time.monotonic() + POINT_RECORD_CACHE_TTL_SEC)

    def _patch_scoring_index_locked(
        self,
        records_to_upsert: Sequence[CatalogRecordV3],
        removed_cids: Sequence[str] = (),
    ) -> None:
        """Incrementally updates the warm _scoring_index in O(M) without triggering a full SQLite reload."""
        if self._scoring_index is None:
            return
        if removed_cids:
            removed_set = set(removed_cids)
            self._scoring_index = [e for e in self._scoring_index if e.canonicalId not in removed_set]
            self._scoring_index_pos = {e.canonicalId: idx for idx, e in enumerate(self._scoring_index)}
        for rec in records_to_upsert:
            cid = rec.canonicalId or rec.mediaKey
            if not cid:
                continue
            entry = CatalogIndexEntry.from_record(rec)
            pos = self._scoring_index_pos.get(cid)
            if pos is not None and 0 <= pos < len(self._scoring_index) and self._scoring_index[pos].canonicalId == cid:
                self._scoring_index[pos] = entry
            else:
                self._scoring_index_pos[cid] = len(self._scoring_index)
                self._scoring_index.append(entry)
            self._canonical_ids_set.add(cid)
            if rec.mediaKey:
                self._provider_to_canonical[rec.mediaKey] = cid
            if rec.imdbId:
                self._ext_id_to_canonical[f"imdb:{rec.imdbId.strip().lower()}"] = cid
            if rec.tmdbId:
                self._ext_id_to_canonical[f"tmdb:{rec.tmdbId.strip().lower()}"] = cid
            for pval in rec.providers.values():
                if pval.mediaKey:
                    self._provider_to_canonical[pval.mediaKey] = cid
                self._provider_to_canonical[f"{pval.providerId}:{pval.providerItemId}"] = cid

    def _load_catalog_manifests_readonly(self) -> Dict[str, CatalogShardV3]:
        """Internal zero-copy variant of _load_catalog_manifests_only() for read-only lookups."""
        now = time.monotonic()
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                self._cache_hits += 1
                return self._catalog_shards
            if self._manifest_shards and now < self._index_cache_exp:
                self._cache_hits += 1
                return self._manifest_shards

        def _load() -> Dict[str, CatalogShardV3]:
            inner_now = time.monotonic()
            with self._lock:
                if self._catalog_shards and inner_now < self._catalog_cache_exp:
                    self._cache_hits += 1
                    return self._catalog_shards
                if self._manifest_shards and inner_now < self._index_cache_exp:
                    self._cache_hits += 1
                    return self._manifest_shards
                self._cache_misses += 1

            db = self._require_db()
            if db is None:
                with self._lock:
                    self._index_cache_exp = inner_now + CATALOG_INDEX_CACHE_TTL_SEC
                    return self._catalog_shards

            refs = [self._catalog_col(db).document(f"shard_{i:02d}") for i in range(CATALOG_SHARD_COUNT)]
            try:
                snaps = self._batch_get(db, refs)
                manifests: Dict[str, CatalogShardV3] = {}
                prov_map: Dict[str, str] = {}
                ext_map: Dict[str, str] = {}
                cids_set: Set[str] = set()
                has_lookup = False
                for snap in snaps:
                    raw = snap.to_dict() if getattr(snap, "exists", False) and hasattr(snap, "to_dict") else None
                    ref = getattr(snap, "reference", None)
                    ref_id = str(getattr(ref, "id", "") or getattr(snap, "id", "") or "").strip()
                    if isinstance(raw, dict):
                        shard_obj = CatalogShardV3.model_validate(raw)
                        sid = (ref_id or shard_obj.shardId or "").strip()
                        if not sid:
                            continue
                        shard_obj.shardId = sid
                    else:
                        sid = ref_id
                        if not sid:
                            continue
                        shard_obj = CatalogShardV3(shardId=sid)
                    if shard_obj.canonicalIds:
                        cids_set.update(shard_obj.canonicalIds)
                    if shard_obj.lookupIndex:
                        has_lookup = True
                        for k, cid in shard_obj.lookupIndex.items():
                            cids_set.add(cid)
                            if k.startswith("imdb:") or k.startswith("tmdb:"):
                                ext_map[k.lower()] = cid
                            else:
                                prov_map[k] = cid
                    for cid, rec in shard_obj.records.items():
                        cids_set.add(cid)
                        if rec.mediaKey:
                            prov_map[rec.mediaKey] = cid
                        if rec.providerId and rec.titleId:
                            prov_map[f"{rec.providerId}:{rec.titleId}"] = cid
                        for pkey, pval in rec.providers.items():
                            prov_map[f"{pval.providerId}:{pval.providerItemId}"] = cid
                            if pval.mediaKey:
                                prov_map[pval.mediaKey] = cid
                            if pkey and ":" in pkey:
                                prov_map[pkey] = cid
                        if rec.imdbId:
                            ext_map[f"imdb:{rec.imdbId.strip().lower()}"] = cid
                        if rec.tmdbId:
                            ext_map[f"tmdb:{rec.tmdbId.strip().lower()}"] = cid
                    manifests[sid] = shard_obj

                with self._lock:
                    self._fs_reads += len(refs)
                    self._manifest_shards = manifests
                    self._manifests_have_lookup_index = has_lookup
                    if cids_set:
                        self._canonical_ids_set.update(cids_set)
                    if prov_map:
                        self._provider_to_canonical.update(prov_map)
                    if ext_map:
                        self._ext_id_to_canonical.update(ext_map)
                    self._index_cache_exp = time.monotonic() + CATALOG_INDEX_CACHE_TTL_SEC
                    return manifests
            except Exception as exc:
                if _is_quota_or_rate_error(exc):
                    with self._lock:
                        self._fs_quota_errors += 1
                        self._index_cache_exp = time.monotonic() + 120.0
                logger.warning("Failed loading catalog manifests: %s", type(exc).__name__)
                with self._lock:
                    return self._manifest_shards or self._catalog_shards

        return self._manifest_flight.do("catalog_manifests", _load)

    def _load_catalog_manifests_only(self) -> Dict[str, CatalogShardV3]:
        """Reads only the 8 shard manifest docs (0 subcollection streams) to serve stats and index lookups."""
        res = self._load_catalog_manifests_readonly()
        return {k: v.model_copy(deep=True) for k, v in res.items()}

    def _fetch_single_catalog_record(self, cid: str) -> Optional[CatalogRecordV3]:
        """Point-lookup for a single CatalogRecordV3 without streaming shard subcollections."""
        clean_cid = (cid or "").strip()
        if not clean_cid:
            return None
        now = time.monotonic()
        sid = _shard_id_for_media_key(clean_cid)
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                shard = self._catalog_shards.get(sid)
                if shard and clean_cid in shard.records:
                    self._cache_hits += 1
                    return shard.records[clean_cid].model_copy(deep=True)
                for s in self._catalog_shards.values():
                    if clean_cid in s.records:
                        self._cache_hits += 1
                        return s.records[clean_cid].model_copy(deep=True)
            cached = self._point_record_cache.get(clean_cid)
            if cached is not None and now < cached[1]:
                self._cache_hits += 1
                return cached[0].model_copy(deep=True)
            if self._manifest_shards and sid in self._manifest_shards:
                mrec = self._manifest_shards[sid].records.get(clean_cid)
                if mrec is not None:
                    self._cache_hits += 1
                    return mrec.model_copy(deep=True)

            if now < self._catalog_quota_backoff_until:
                return None

        db = self._require_db()
        if db is None:
            return None
        try:
            doc_ref = self._catalog_record_doc(db, sid, clean_cid)
            snap = doc_ref.get()
            with self._lock:
                self._fs_reads += 1
                self._fs_point_reads += 1
            if getattr(snap, "exists", False):
                rdata = snap.to_dict() if hasattr(snap, "to_dict") else None
                if isinstance(rdata, dict):
                    rec = CatalogRecordV3.model_validate(rdata)
                    with self._lock:
                        self._cache_point_record_locked(clean_cid, rec)
                    return rec.model_copy(deep=True)
        except Exception as exc:
            if _is_quota_or_rate_error(exc):
                with self._lock:
                    self._fs_quota_errors += 1
                    self._catalog_quota_backoff_until = time.monotonic() + 120.0
            logger.debug("Point catalog fetch failed for %s: %s", clean_cid, type(exc).__name__)
        return None

    def _load_catalog_shards(self) -> Dict[str, CatalogShardV3]:
        now = time.monotonic()
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                self._cache_hits += 1
                return dict(self._catalog_shards)
            if now < self._catalog_quota_backoff_until:
                self._cache_hits += 1
                return dict(self._catalog_shards)
            self._cache_misses += 1

        db = self._require_db()
        if db is None:
            with self._lock:
                self._catalog_cache_exp = now + CATALOG_CACHE_TTL_SEC
                self._rebuild_catalog_indexes_locked()
                return dict(self._catalog_shards)

        refs = [self._catalog_col(db).document(f"shard_{i:02d}") for i in range(CATALOG_SHARD_COUNT)]
        try:
            pub_gen = 0
            extra_reads_pub = 0
            if hasattr(db, "transaction"):
                try:
                    pub_snap = self._global_meta_doc(db, "catalog_publish_state").get()
                    extra_reads_pub = 1
                    if getattr(pub_snap, "exists", False):
                        pub_data = pub_snap.to_dict() if hasattr(pub_snap, "to_dict") else None
                        if isinstance(pub_data, dict):
                            pub_gen = int(pub_data.get("generation") or 0)
                except Exception:
                    extra_reads_pub = 0
                    pub_gen = 0
            snaps = self._batch_get(db, refs)
            loaded_shards: Dict[str, CatalogShardV3] = {}
            extra_reads = extra_reads_pub
            for snap in snaps:
                raw = snap.to_dict() if getattr(snap, "exists", False) and hasattr(snap, "to_dict") else None
                ref = getattr(snap, "reference", None)
                ref_id = str(getattr(ref, "id", "") or getattr(snap, "id", "") or "").strip()
                if isinstance(raw, dict):
                    shard_obj = CatalogShardV3.model_validate(raw)
                    sid = (ref_id or shard_obj.shardId or "").strip()
                    if not sid:
                        continue
                    shard_obj.shardId = sid
                else:
                    sid = ref_id
                    if not sid:
                        continue
                    shard_obj = CatalogShardV3(shardId=sid)
                inline_raw = raw.get("records") if isinstance(raw, dict) and isinstance(raw.get("records"), dict) else {}
                # Load scalable per-title subcollection documents if present (always after manifest read).
                try:
                    sub_col = self._catalog_records_col(db, sid)
                    if hasattr(sub_col, "stream"):
                        rec_snaps = list(sub_col.stream())
                        extra_reads += len(rec_snaps)
                        sub_records: Dict[str, CatalogRecordV3] = {}
                        sub_cids: Set[str] = set()
                        sub_media_keys: Set[str] = set()
                        sub_raw_ids: Set[str] = set()
                        for rsnap in rec_snaps:
                            rref = getattr(rsnap, "reference", None)
                            rsnap_id = str(getattr(rref, "id", "") or getattr(rsnap, "id", "") or "").strip()
                            if rsnap_id:
                                sub_raw_ids.add(rsnap_id)
                            rdata = rsnap.to_dict() if hasattr(rsnap, "to_dict") else None
                            if isinstance(rdata, dict):
                                try:
                                    rec_obj = CatalogRecordV3.model_validate(rdata)
                                except Exception as rec_exc:
                                    logger.warning("Skipping corrupt catalog record in %s: %s", sid, type(rec_exc).__name__)
                                    continue
                                cid = (rec_obj.canonicalId or rec_obj.mediaKey or "").strip()
                                if cid:
                                    sub_records[cid] = rec_obj
                                    sub_cids.add(cid)
                                    if rec_obj.canonicalId and rec_obj.canonicalId.strip():
                                        sub_cids.add(rec_obj.canonicalId.strip())
                                    if rec_obj.mediaKey and rec_obj.mediaKey.strip():
                                        sub_media_keys.add(rec_obj.mediaKey.strip())

                        sub_identities = sub_cids | sub_media_keys | sub_raw_ids
                        candidate_inline: List[Tuple[str, Dict[str, Any], str, CatalogRecordV3]] = []
                        if inline_raw:
                            for ikey, rdata in inline_raw.items():
                                if not isinstance(rdata, dict):
                                    continue
                                raw_key, rec_cid, rec_mk = self._inline_entry_identities(ikey, rdata)
                                if any(
                                    cand and (cand in sub_identities or _safe_doc_id(cand) in sub_identities)
                                    for cand in (raw_key, rec_cid, rec_mk)
                                ):
                                    continue
                                try:
                                    rec_obj = CatalogRecordV3.model_validate(rdata)
                                except Exception as rec_exc:
                                    logger.warning("Skipping corrupt inline catalog record in %s: %s", sid, type(rec_exc).__name__)
                                    continue
                                cid = (rec_obj.canonicalId or rec_obj.mediaKey or "").strip()
                                mk = (rec_obj.mediaKey or "").strip()
                                if (
                                    not cid
                                    or cid in sub_identities
                                    or _safe_doc_id(cid) in sub_identities
                                    or (mk and (mk in sub_identities or _safe_doc_id(mk) in sub_identities))
                                ):
                                    continue
                                candidate_inline.append((ikey, rdata, cid, rec_obj))

                        inline_clean: Dict[str, CatalogRecordV3] = {}
                        if candidate_inline:
                            cand_keys = self._collect_inline_redirect_keys(
                                {ik: rd for ik, rd, _cid, _ro in candidate_inline}
                            )
                            redir_map, redir_reads = self._lookup_catalog_redirects(db, cand_keys)
                            extra_reads += redir_reads
                            for ikey, rdata, cid, rec_obj in candidate_inline:
                                if self._is_inline_entry_redirected(ikey, rdata, redir_map):
                                    continue
                                inline_clean[cid] = rec_obj

                        merged_records: Dict[str, CatalogRecordV3] = dict(inline_clean)
                        merged_records.update(sub_records)
                        shard_obj.records = merged_records
                        if inline_clean:
                            shard_obj.migratedToPerRecordDocs = False
                        elif rec_snaps:
                            shard_obj.migratedToPerRecordDocs = True
                except Exception as sub_exc:
                    if _is_quota_or_rate_error(sub_exc):
                        raise
                shard_obj.recordCount = len(shard_obj.records)
                if shard_obj.records:
                    shard_obj.canonicalIds = list(shard_obj.records.keys())
                elif inline_raw:
                    shard_obj.canonicalIds = []
                loaded_shards[sid] = shard_obj

            with self._lock:
                self._fs_reads += len(refs) + extra_reads
                self._fs_full_scans += 1
                self._catalog_shards = loaded_shards
                self._rebuild_catalog_indexes_locked()
                self._catalog_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
                self._catalog_quota_backoff_until = 0.0
                self._last_published_gen = pub_gen
                return dict(self._catalog_shards)
        except Exception as exc:
            if _is_quota_or_rate_error(exc):
                with self._lock:
                    self._fs_quota_errors += 1
                    self._catalog_cache_exp = time.monotonic() + 120.0
                    self._catalog_quota_backoff_until = time.monotonic() + 120.0
            logger.warning("Failed loading catalog shards: %s", type(exc).__name__)
            with self._lock:
                self._rebuild_catalog_indexes_locked()
                return dict(self._catalog_shards)

    def resolve_canonical_ids_cached(self, keys: Iterable[str]) -> Set[str]:
        """Fast O(1) in-memory alias-to-canonical-ID expansion (0 DB point reads, 0 manifest deep-copies)."""
        out: Set[str] = set()
        now = time.monotonic()
        with self._lock:
            has_warm_index = (
                (self._catalog_shards and now < self._catalog_cache_exp)
                or (self._scoring_index is not None and now < self._scoring_index_exp)
                or (self._manifest_shards and now < self._index_cache_exp)
            )
            if has_warm_index:
                cids = self._canonical_ids_set
                prov = self._provider_to_canonical
                ext = self._ext_id_to_canonical
                for raw_k in keys:
                    clean = (raw_k or "").strip()
                    if not clean:
                        continue
                    if clean in cids:
                        out.add(clean)
                    elif clean in prov:
                        out.add(prov[clean])
                    else:
                        low = clean.lower()
                        if low in ext:
                            out.add(ext[low])
                return out
        # Warm manifests once (zero copy) if no index is loaded yet
        self._load_catalog_manifests_readonly()
        with self._lock:
            cids = self._canonical_ids_set
            prov = self._provider_to_canonical
            ext = self._ext_id_to_canonical
            for raw_k in keys:
                clean = (raw_k or "").strip()
                if not clean:
                    continue
                if clean in cids:
                    out.add(clean)
                elif clean in prov:
                    out.add(prov[clean])
                else:
                    low = clean.lower()
                    if low in ext:
                        out.add(ext[low])
        return out

    def resolve_canonical_id(self, key_or_id: str) -> Optional[str]:
        clean = (key_or_id or "").strip()
        if not clean:
            return None
        now = time.monotonic()
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                if clean in self._canonical_ids_set:
                    return clean
                if clean in self._provider_to_canonical:
                    return self._provider_to_canonical[clean]
                lowered = clean.lower()
                if lowered in self._ext_id_to_canonical:
                    return self._ext_id_to_canonical[lowered]
                return None
            if (self._scoring_index is not None and now < self._scoring_index_exp) or self._index_cache_exp > now:
                if clean in self._canonical_ids_set:
                    return clean
                if clean in self._provider_to_canonical:
                    return self._provider_to_canonical[clean]
                lowered = clean.lower()
                if lowered in self._ext_id_to_canonical:
                    return self._ext_id_to_canonical[lowered]
                if clean in self._point_record_cache and now < self._point_record_cache[clean][1]:
                    return clean
                miss_exp = self._point_record_miss_exp.get(clean, 0.0)
                if miss_exp > now:
                    return None

        manifests = self._load_catalog_manifests_readonly()
        with self._lock:
            if clean in self._canonical_ids_set:
                return clean
            if clean in self._provider_to_canonical:
                return self._provider_to_canonical[clean]
            lowered = clean.lower()
            if lowered in self._ext_id_to_canonical:
                return self._ext_id_to_canonical[lowered]
            miss_exp = self._point_record_miss_exp.get(clean, 0.0)
            if miss_exp > now:
                return None

        # Direct canonical ID point-lookup (1 read, no subcollection scan)
        if ":" in clean:
            direct = self._fetch_single_catalog_record(clean)
            if direct is not None:
                return direct.canonicalId or clean
            with self._lock:
                if len(self._point_record_miss_exp) >= 4096:
                    self._point_record_miss_exp.clear()
                self._point_record_miss_exp[clean] = time.monotonic() + 120.0

        # Legacy fallback only if shard manifests exist without lookupIndex
        has_legacy_unindexed = any(
            s.recordCount > 0 and not s.lookupIndex and not s.records for s in manifests.values()
        )
        if has_legacy_unindexed and not self._manifests_have_lookup_index:
            shards = self._load_catalog_shards()
            with self._lock:
                for s in shards.values():
                    if clean in s.records:
                        return clean
                if clean in self._provider_to_canonical:
                    return self._provider_to_canonical[clean]
                lowered = clean.lower()
                if lowered in self._ext_id_to_canonical:
                    return self._ext_id_to_canonical[lowered]
        return None

    def resolve_catalog_record(self, key_or_id: str) -> Optional[CatalogRecordV3]:
        cid = self.resolve_canonical_id(key_or_id)
        if not cid:
            return None
        return self._fetch_single_catalog_record(cid)

    @staticmethod
    def _extract_alias_candidates(primary_key: str, meta: Optional[Dict[str, Any]]) -> List[str]:
        aliases: List[str] = [primary_key]
        if not isinstance(meta, dict):
            return aliases
        for field in ("providerKey", "compositeId", "mediaKey", "canonicalId"):
            val = str(meta.get(field) or "").strip()
            if val and val not in aliases:
                aliases.append(val)
        imdb_id = str(meta.get("imdbId") or "").strip()
        if imdb_id:
            norm_imdb = imdb_id if imdb_id.lower().startswith("imdb:") else f"imdb:{imdb_id}"
            if norm_imdb not in aliases:
                aliases.append(norm_imdb)
        tmdb_id = str(meta.get("tmdbId") or "").strip()
        if tmdb_id:
            norm_tmdb = tmdb_id if tmdb_id.lower().startswith("tmdb:") else f"tmdb:{tmdb_id}"
            if norm_tmdb not in aliases:
                aliases.append(norm_tmdb)
        prov = str(meta.get("providerId") or "").strip()
        tid = str(meta.get("titleId") or meta.get("providerItemId") or "").strip()
        if prov and tid:
            combo = f"{prov}:{tid}"
            if combo not in aliases:
                aliases.append(combo)
        return aliases

    def resolve_catalog_records_batch(
        self,
        keys_or_ids: Sequence[str],
        *,
        metadata_by_key: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, CatalogRecordV3]:
        """Resolves multiple media/provider/canonical/external keys using manifest index + bounded point reads.
        Falls back to alias metadata (`providerKey`, `compositeId`, `imdbId`, `tmdbId`) when primary key is a device-local UUID.
        """
        cleaned = [str(k).strip() for k in keys_or_ids if str(k).strip()]
        if not cleaned:
            return {}
        meta_map = metadata_by_key if isinstance(metadata_by_key, dict) else {}
        key_aliases: Dict[str, List[str]] = {
            k: self._extract_alias_candidates(k, meta_map.get(k))
            for k in dict.fromkeys(cleaned)
        }
        now = time.monotonic()
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                resolved: Dict[str, CatalogRecordV3] = {}
                for key, candidates in key_aliases.items():
                    if key in resolved:
                        continue
                    for cand in candidates:
                        cid = cand if any(cand in s.records for s in self._catalog_shards.values()) else None
                        if cid is None:
                            cid = self._provider_to_canonical.get(cand) or self._ext_id_to_canonical.get(cand.lower())
                        if not cid:
                            continue
                        sid = _shard_id_for_media_key(cid)
                        shard = self._catalog_shards.get(sid)
                        rec = shard.records.get(cid) if shard else None
                        if rec is None:
                            for s in self._catalog_shards.values():
                                if cid in s.records:
                                    rec = s.records[cid]
                                    break
                        if rec is not None:
                            resolved[key] = rec.model_copy(deep=True)
                            break
                return resolved

        self._load_catalog_manifests_readonly()
        resolved_out: Dict[str, CatalogRecordV3] = {}
        key_to_cid: Dict[str, str] = {}
        missing_cids: List[str] = []
        with self._lock:
            for key, candidates in key_aliases.items():
                if key in key_to_cid:
                    continue
                chosen_cid: Optional[str] = None
                for cand in candidates:
                    cid = (
                        (cand if cand in self._canonical_ids_set else None)
                        or self._provider_to_canonical.get(cand)
                        or self._ext_id_to_canonical.get(cand.lower())
                    )
                    if cid:
                        chosen_cid = cid
                        break
                if chosen_cid is None:
                    for cand in candidates:
                        if ":" in cand:
                            chosen_cid = cand
                            break
                if not chosen_cid:
                    continue
                key_to_cid[key] = chosen_cid
                cached = self._point_record_cache.get(chosen_cid)
                if cached is not None and now < cached[1]:
                    resolved_out[key] = cached[0].model_copy(deep=True)
                elif chosen_cid not in missing_cids:
                    missing_cids.append(chosen_cid)

        db = self._require_db()
        if db is not None and missing_cids:
            doc_id_to_cid = {_safe_doc_id(cid): cid for cid in missing_cids}
            refs = [self._catalog_record_doc(db, _shard_id_for_media_key(cid), cid) for cid in missing_cids]
            try:
                snaps = self._batch_get(db, refs)
                fetched_by_cid: Dict[str, CatalogRecordV3] = {}
                with self._lock:
                    self._fs_reads += len(refs)
                    self._fs_point_reads += len(refs)
                    for snap in snaps:
                        if getattr(snap, "exists", False):
                            rdata = snap.to_dict() if hasattr(snap, "to_dict") else None
                            if isinstance(rdata, dict):
                                try:
                                    rec = CatalogRecordV3.model_validate(rdata)
                                except Exception as rec_exc:
                                    logger.warning("Skipping corrupt point catalog record: %s", type(rec_exc).__name__)
                                    continue
                                ref = getattr(snap, "reference", None)
                                snap_id = str(getattr(ref, "id", "") or getattr(snap, "id", "") or "").strip()
                                cid = (
                                    doc_id_to_cid.get(snap_id)
                                    or (snap_id if snap_id in missing_cids else "")
                                    or rec.canonicalId
                                    or rec.mediaKey
                                    or snap_id
                                ).strip()
                                if cid:
                                    self._cache_point_record_locked(cid, rec)
                                    fetched_by_cid[cid] = rec
                                    if rec.canonicalId and rec.canonicalId != cid:
                                        fetched_by_cid.setdefault(rec.canonicalId, rec)
                                    if rec.mediaKey and rec.mediaKey != cid:
                                        fetched_by_cid.setdefault(rec.mediaKey, rec)
                for key, cid in key_to_cid.items():
                    if key not in resolved_out:
                        fetched_rec = fetched_by_cid.get(cid)
                        if fetched_rec is not None:
                            resolved_out[key] = fetched_rec.model_copy(deep=True)
            except Exception as exc:
                if _is_quota_or_rate_error(exc):
                    with self._lock:
                        self._fs_quota_errors += 1
                logger.warning("Batch point catalog fetch failed: %s", type(exc).__name__)
        return resolved_out

    def resolve_provider_item_id(self, key_or_id: str, provider_id: str = "moviebox") -> Optional[str]:
        rec = self.resolve_catalog_record(key_or_id)
        if rec is None:
            return None
        p = rec.providers.get(provider_id)
        if p is not None and p.providerItemId:
            return p.providerItemId
        if rec.providerId == provider_id and rec.titleId:
            return rec.titleId
        prefix = f"{provider_id}:"
        if rec.mediaKey.startswith(prefix):
            return rec.mediaKey.removeprefix(prefix)
        return None

    @staticmethod
    def _merge_provider_presence(
        existing: Optional[ProviderPresenceV3],
        incoming: ProviderPresenceV3,
    ) -> ProviderPresenceV3:
        if existing is None:
            return incoming.model_copy(deep=True)
        merged = existing.model_copy(deep=True)
        incoming_is_current = incoming.lastVerifiedAtMs >= existing.lastVerifiedAtMs
        if incoming_is_current or not existing.mediaKey:
            merged.mediaKey = incoming.mediaKey or existing.mediaKey
        if incoming_is_current or not existing.detailPath:
            merged.detailPath = incoming.detailPath or existing.detailPath
        if incoming_is_current or not existing.metadataVersion:
            merged.metadataVersion = incoming.metadataVersion or existing.metadataVersion
        if incoming.dubs and (incoming_is_current or not existing.dubs):
            merged.dubs = list(incoming.dubs)
        if incoming_is_current:
            merged.catalogAvailable = incoming.catalogAvailable
            merged.providerAvailable = incoming.providerAvailable
        merged.lastVerifiedAtMs = max(existing.lastVerifiedAtMs, incoming.lastVerifiedAtMs)
        recovery_ts = max(existing.resourceRecoveredAtMs, incoming.resourceRecoveredAtMs)
        # Propagate MovieBox hasResource transitions, including auto-recovery.
        if incoming.hasResourceFlag is False and incoming_is_current:
            fail_ts = incoming.streamVerifiedAtMs or incoming.lastVerifiedAtMs
            if recovery_ts == 0 or fail_ts > recovery_ts:
                merged.hasResourceFlag = False
                merged.streamStatus = "UNAVAILABLE"
                merged.streamVerifiedAtMs = max(existing.streamVerifiedAtMs, fail_ts)
                merged.lastFailureCategory = "no_resource"
                merged.availabilityVersion = max(existing.availabilityVersion, incoming.availabilityVersion)
        elif incoming.hasResourceFlag is True and incoming_is_current:
            merged.hasResourceFlag = True
            if existing.streamStatus == "UNAVAILABLE" and existing.lastFailureCategory == "no_resource":
                merged.streamStatus = "UNKNOWN"
                merged.lastFailureCategory = ""
                merged.consecutiveEmptyFailures = 0
                recovery_ts = max(recovery_ts, incoming.lastVerifiedAtMs, incoming.streamVerifiedAtMs)
                merged.streamVerifiedAtMs = max(merged.streamVerifiedAtMs, recovery_ts)
                merged.availabilityVersion = max(existing.availabilityVersion, incoming.availabilityVersion) + 1
        if incoming.streamStatus != "UNKNOWN":
            inc_status_ts = incoming.streamVerifiedAtMs or incoming.lastVerifiedAtMs
            stale_unavail_after_recovery = incoming.streamStatus == "UNAVAILABLE" and (
                (recovery_ts > 0 and inc_status_ts <= recovery_ts)
                or (
                    not incoming_is_current
                    and existing.hasResourceFlag is True
                    and existing.streamStatus == "UNKNOWN"
                    and incoming.lastFailureCategory == "no_resource"
                )
            )
            if not stale_unavail_after_recovery and (
                incoming.streamVerifiedAtMs >= existing.streamVerifiedAtMs or existing.streamStatus == "UNKNOWN"
            ):
                merged.streamStatus = incoming.streamStatus
                merged.streamVerifiedAtMs = max(existing.streamVerifiedAtMs, incoming.streamVerifiedAtMs)
                merged.availabilityVersion = max(existing.availabilityVersion, incoming.availabilityVersion)
                if incoming.streamStatus == "PLAYABLE" and existing.streamStatus == "UNAVAILABLE":
                    recovery_ts = max(
                        recovery_ts,
                        incoming.lastPlaybackSuccessAtMs,
                        incoming.streamVerifiedAtMs,
                        incoming.lastVerifiedAtMs,
                    )
        merged.resourceRecoveredAtMs = recovery_ts
        if (
            recovery_ts > 0
            and merged.streamStatus == "UNAVAILABLE"
            and (merged.streamVerifiedAtMs or merged.lastVerifiedAtMs) <= recovery_ts
        ):
            recovered_status = (
                incoming.streamStatus
                if (incoming.resourceRecoveredAtMs >= existing.resourceRecoveredAtMs and incoming.streamStatus != "UNAVAILABLE")
                else "UNKNOWN"
            )
            merged.streamStatus = recovered_status
            merged.lastFailureCategory = ""
            merged.consecutiveEmptyFailures = 0
            merged.streamVerifiedAtMs = max(merged.streamVerifiedAtMs, recovery_ts)
            if incoming.hasResourceFlag is True or existing.hasResourceFlag is True:
                merged.hasResourceFlag = True
            merged.availabilityVersion = max(existing.availabilityVersion, incoming.availabilityVersion) + 1
        if incoming.lastPlaybackSuccessAtMs > merged.lastPlaybackSuccessAtMs:
            merged.lastPlaybackSuccessAtMs = incoming.lastPlaybackSuccessAtMs
        if incoming.lastPlaybackFailureAtMs > merged.lastPlaybackFailureAtMs:
            merged.lastPlaybackFailureAtMs = incoming.lastPlaybackFailureAtMs
        if max(incoming.lastPlaybackSuccessAtMs, incoming.lastPlaybackFailureAtMs) > max(
            existing.lastPlaybackSuccessAtMs, existing.lastPlaybackFailureAtMs
        ):
            failure_predates_recovery = (
                recovery_ts > 0
                and incoming.lastPlaybackFailureAtMs <= recovery_ts
                and incoming.lastPlaybackSuccessAtMs <= existing.lastPlaybackSuccessAtMs
            )
            if not failure_predates_recovery:
                merged.lastFailureCategory = incoming.lastFailureCategory
                merged.consecutiveEmptyFailures = incoming.consecutiveEmptyFailures
                merged.streamVerifiedAtMs = max(merged.streamVerifiedAtMs, incoming.streamVerifiedAtMs)
                merged.availabilityVersion = max(merged.availabilityVersion, incoming.availabilityVersion)
        return merged

    @staticmethod
    def _providers_semantically_equal(
        a: Dict[str, ProviderPresenceV3],
        b: Dict[str, ProviderPresenceV3],
    ) -> bool:
        """Compares provider presence maps while ignoring volatile lastVerifiedAtMs timestamp ticks."""
        if a.keys() != b.keys():
            return False
        for pid, pa in a.items():
            pb = b[pid]
            if (
                pa.providerId != pb.providerId
                or pa.providerItemId != pb.providerItemId
                or pa.mediaKey != pb.mediaKey
                or pa.detailPath != pb.detailPath
                or pa.catalogAvailable != pb.catalogAvailable
                or pa.providerAvailable != pb.providerAvailable
                or pa.metadataVersion != pb.metadataVersion
                or pa.dubs != pb.dubs
                or pa.streamStatus != pb.streamStatus
                or pa.availabilityVersion != pb.availabilityVersion
                or pa.lastFailureCategory != pb.lastFailureCategory
                or pa.hasResourceFlag != pb.hasResourceFlag
                or pa.resourceRecoveredAtMs != pb.resourceRecoveredAtMs
            ):
                return False
        return True

    @classmethod
    def _merge_catalog_records(
        cls,
        existing: Optional[CatalogRecordV3],
        incoming: CatalogRecordV3,
        canonical_id: str,
        now_ms: int,
    ) -> CatalogRecordV3:
        if existing is None:
            merged = incoming.model_copy(deep=True)
            merged.canonicalId = canonical_id
            if not merged.providers and merged.providerId and merged.titleId:
                merged.providers[merged.providerId] = ProviderPresenceV3(
                    providerId=merged.providerId,
                    providerItemId=merged.titleId,
                    mediaKey=merged.mediaKey,
                    metadataVersion=merged.metadataVersion,
                    lastVerifiedAtMs=now_ms,
                )
            if merged.providers:
                merged.available = any(
                    p.catalogAvailable and p.providerAvailable and p.streamStatus != "UNAVAILABLE"
                    for p in merged.providers.values()
                )
            merged.lastIndexedAtMs = merged.lastIndexedAtMs or now_ms
            merged.updatedAtMs = merged.updatedAtMs or now_ms
            return merged

        merged = existing.model_copy(deep=True)
        merged.canonicalId = canonical_id
        merged.imdbId = existing.imdbId or incoming.imdbId
        merged.tmdbId = existing.tmdbId or incoming.tmdbId
        merged.title = incoming.title if len(incoming.title) >= len(existing.title) else existing.title
        ver_cmp = cls._compare_metadata_version(incoming.metadataVersion, existing.metadataVersion)
        incoming_is_older = (
            ver_cmp == -1
            or (
                ver_cmp is None
                and existing.updatedAtMs > 0
                and incoming.updatedAtMs > 0
                and incoming.updatedAtMs < existing.updatedAtMs
            )
        )
        merged.normalizedTitle = (
            existing.normalizedTitle
            if (incoming_is_older and existing.normalizedTitle)
            else (incoming.normalizedTitle or existing.normalizedTitle or _catalog_norm_title(merged.title))
        )
        merged.originalTitle = existing.originalTitle or incoming.originalTitle
        alt = list(dict.fromkeys([*existing.alternativeTitles, *incoming.alternativeTitles]))
        if incoming.title and incoming.title != merged.title and incoming.title not in alt:
            alt.append(incoming.title)
        merged.alternativeTitles = alt[:16]
        if len(incoming.synopsis) > len(existing.synopsis):
            merged.synopsis = incoming.synopsis
        merged.genres = list(dict.fromkeys([*existing.genres, *incoming.genres]))[:16]
        merged.themes = list(dict.fromkeys([*existing.themes, *incoming.themes]))[:16]
        merged.narrativeCharacteristics = list(
            dict.fromkeys([*existing.narrativeCharacteristics, *incoming.narrativeCharacteristics])
        )[:16]
        merged.keywords = list(dict.fromkeys([*existing.keywords, *incoming.keywords]))[:24]
        merged.cast = incoming.cast[:16] if len(incoming.cast) >= len(existing.cast) else existing.cast
        merged.directors = incoming.directors[:8] if len(incoming.directors) >= len(existing.directors) else existing.directors
        merged.creators = incoming.creators[:8] if len(incoming.creators) >= len(existing.creators) else existing.creators
        merged.writers = incoming.writers[:8] if len(incoming.writers) >= len(existing.writers) else existing.writers
        if len(incoming.seasons) >= len(existing.seasons) and incoming.seasons:
            merged.seasons = [s.model_copy(deep=True) for s in incoming.seasons]
        merged.episodeCount = (
            existing.episodeCount
            if (incoming_is_older and existing.episodeCount)
            else (incoming.episodeCount or existing.episodeCount)
        )
        merged.releaseDate = existing.releaseDate if (incoming_is_older and existing.releaseDate) else (incoming.releaseDate or existing.releaseDate)
        merged.releaseYear = existing.releaseYear if (incoming_is_older and existing.releaseYear) else (incoming.releaseYear or existing.releaseYear)
        merged.country = existing.country if (incoming_is_older and existing.country) else (incoming.country or existing.country)
        merged.language = existing.language if (incoming_is_older and existing.language) else (incoming.language or existing.language)
        # Merge separated original-language / regional / track fields with confidence preference
        if incoming.originalLanguageCode and (
            not existing.originalLanguageCode
            or incoming.regionalOriginConfidence >= existing.regionalOriginConfidence
        ):
            merged.originalLanguageCode = incoming.originalLanguageCode
            merged.originalLanguageName = incoming.originalLanguageName or existing.originalLanguageName
        elif not merged.originalLanguageName and incoming.originalLanguageName:
            merged.originalLanguageName = incoming.originalLanguageName

        merged.audioLanguages = list(dict.fromkeys([*existing.audioLanguages, *incoming.audioLanguages]))[:16]
        merged.subtitleLanguages = list(dict.fromkeys([*existing.subtitleLanguages, *incoming.subtitleLanguages]))[:16]
        from ei.v3_regional import normalize_countries

        merged.productionCountries = normalize_countries(
            [*existing.productionCountries, *incoming.productionCountries]
        )[:8]
        merged.cinemaIndustryClusters = list(
            dict.fromkeys([*existing.cinemaIndustryClusters, *incoming.cinemaIndustryClusters])
        )[:6]
        merged.regionalOriginConfidence = round(
            max(existing.regionalOriginConfidence, incoming.regionalOriginConfidence),
            3,
        )
        merged.regionalOriginSources = list(
            dict.fromkeys([*existing.regionalOriginSources, *incoming.regionalOriginSources])
        )[:8]
        merged.runtimeMinutes = (
            existing.runtimeMinutes
            if (incoming_is_older and existing.runtimeMinutes)
            else (incoming.runtimeMinutes or existing.runtimeMinutes)
        )
        merged.franchiseStem = (
            existing.franchiseStem
            if (incoming_is_older and existing.franchiseStem)
            else (incoming.franchiseStem or existing.franchiseStem)
        )
        merged.relatedKeys = list(dict.fromkeys([*existing.relatedKeys, *incoming.relatedKeys]))[:16]
        merged.relatedCanonicalIds = list(
            dict.fromkeys([*existing.relatedCanonicalIds, *incoming.relatedCanonicalIds])
        )[:16]
        merged.posterUrl = existing.posterUrl or incoming.posterUrl
        merged.backdropUrl = existing.backdropUrl or incoming.backdropUrl
        merged.artworkRefs = (
            {**incoming.artworkRefs, **existing.artworkRefs}
            if incoming_is_older
            else {**existing.artworkRefs, **incoming.artworkRefs}
        )
        if incoming.imdbRatingCount and incoming.imdbRatingCount >= (existing.imdbRatingCount or 0):
            merged.imdbRatingCount = incoming.imdbRatingCount
            merged.imdbRating = incoming.imdbRating if incoming.imdbRating is not None else existing.imdbRating
        else:
            merged.imdbRatingCount = existing.imdbRatingCount
            merged.imdbRating = existing.imdbRating
            if not existing.imdbRatingCount and incoming.imdbRating is not None:
                merged.imdbRating = incoming.imdbRating
        merged.popularityScore = max(existing.popularityScore, incoming.popularityScore)

        merged_providers: Dict[str, ProviderPresenceV3] = {
            k: v.model_copy(deep=True) for k, v in existing.providers.items()
        }
        inc_providers = dict(incoming.providers)
        if not inc_providers and incoming.providerId and incoming.titleId:
            inc_providers[incoming.providerId] = ProviderPresenceV3(
                providerId=incoming.providerId,
                providerItemId=incoming.titleId,
                mediaKey=incoming.mediaKey,
                metadataVersion=incoming.metadataVersion,
                lastVerifiedAtMs=now_ms,
            )
        for pid, pval in inc_providers.items():
            merged_providers[pid] = cls._merge_provider_presence(merged_providers.get(pid), pval)
        merged.providers = merged_providers
        if merged_providers:
            merged.available = any(
                p.catalogAvailable and p.providerAvailable and p.streamStatus != "UNAVAILABLE"
                for p in merged_providers.values()
            )
        else:
            merged.available = incoming.available

        hyd_rank = {"BASIC": 0, "PARTIAL": 1, "COMPLETE": 2}
        if hyd_rank.get(incoming.hydrationStatus, 0) >= hyd_rank.get(existing.hydrationStatus, 0):
            merged.hydrationStatus = incoming.hydrationStatus
        merged.hydratedAtMs = max(existing.hydratedAtMs, incoming.hydratedAtMs)
        merged.hydrationAttempts = max(existing.hydrationAttempts, incoming.hydrationAttempts)
        merged.lastHydrationAttemptAtMs = max(existing.lastHydrationAttemptAtMs, incoming.lastHydrationAttemptAtMs)
        merged.lastHydrationError = incoming.lastHydrationError or existing.lastHydrationError

        if incoming.enrichmentStatus == "COMPLETED" and incoming.enrichedAtMs >= existing.enrichedAtMs:
            merged.enrichmentStatus = "COMPLETED"
            merged.enrichedAtMs = incoming.enrichedAtMs
            merged.enrichmentModel = incoming.enrichmentModel or existing.enrichmentModel
            merged.enrichmentError = ""
            merged.enrichmentSources = list(dict.fromkeys([*existing.enrichmentSources, *incoming.enrichmentSources]))[:12]
        elif incoming.enrichmentStatus == "FAILED" and existing.enrichmentStatus != "COMPLETED":
            merged.enrichmentStatus = "FAILED"
            merged.enrichmentError = incoming.enrichmentError
        merged.enrichmentAttempts = max(existing.enrichmentAttempts, incoming.enrichmentAttempts)
        merged.metadataConfidence = max(existing.metadataConfidence, incoming.metadataConfidence)

        # Preserve higher durable metadataVersion when merging stale/hydration-only copies.
        metadata_changed = (
            merged.imdbId != existing.imdbId
            or merged.tmdbId != existing.tmdbId
            or merged.title != existing.title
            or merged.synopsis != existing.synopsis
            or merged.genres != existing.genres
            or merged.themes != existing.themes
            or merged.narrativeCharacteristics != existing.narrativeCharacteristics
            or merged.keywords != existing.keywords
            or merged.cast != existing.cast
            or merged.directors != existing.directors
            or merged.creators != existing.creators
            or merged.writers != existing.writers
            or merged.seasons != existing.seasons
            or merged.episodeCount != existing.episodeCount
            or merged.releaseDate != existing.releaseDate
            or merged.releaseYear != existing.releaseYear
            or merged.country != existing.country
            or merged.language != existing.language
            or merged.originalLanguageCode != existing.originalLanguageCode
            or merged.productionCountries != existing.productionCountries
            or merged.cinemaIndustryClusters != existing.cinemaIndustryClusters
            or merged.audioLanguages != existing.audioLanguages
            or merged.subtitleLanguages != existing.subtitleLanguages
            or merged.runtimeMinutes != existing.runtimeMinutes
            or merged.imdbRating != existing.imdbRating
            or merged.imdbRatingCount != existing.imdbRatingCount
        )
        if not incoming.metadataVersion:
            merged.metadataVersion = existing.metadataVersion
        elif not existing.metadataVersion:
            merged.metadataVersion = incoming.metadataVersion
        elif ver_cmp == -1:
            merged.metadataVersion = existing.metadataVersion
        elif ver_cmp == 1:
            merged.metadataVersion = incoming.metadataVersion
        elif incoming.metadataVersion != existing.metadataVersion:
            is_canonical_upgrade = existing.canonicalId != canonical_id and incoming.canonicalId == canonical_id
            if is_canonical_upgrade:
                merged.metadataVersion = incoming.metadataVersion
            elif incoming_is_older:
                merged.metadataVersion = existing.metadataVersion
            elif metadata_changed:
                merged.metadataVersion = incoming.metadataVersion
            else:
                merged.metadataVersion = existing.metadataVersion
        else:
            merged.metadataVersion = existing.metadataVersion

        # Preserve last valid embedding and reject stale/mismatched embeddings against durable metadataVersion.
        if incoming.embedding256 is not None:
            target_ver = (merged.metadataVersion or "").strip()
            inc_src_ver = (incoming.embeddingSourceMetadataVersion or incoming.metadataVersion or "").strip()
            cur_src_ver = (existing.embeddingSourceMetadataVersion or existing.metadataVersion or "").strip()
            target_cmp = cls._compare_metadata_version(inc_src_ver, target_ver)
            if target_cmp == -1:
                accept_embedding = False
            elif existing.embedding256 is None:
                accept_embedding = True
            else:
                src_cmp = cls._compare_metadata_version(inc_src_ver, cur_src_ver)
                if target_ver and cur_src_ver == target_ver and inc_src_ver != target_ver:
                    accept_embedding = False
                elif src_cmp == -1:
                    accept_embedding = False
                elif incoming.embeddingVersion < existing.embeddingVersion:
                    accept_embedding = False
                elif (
                    inc_src_ver == cur_src_ver
                    and incoming.embeddingVersion == existing.embeddingVersion
                    and existing.embeddingGeneratedAtMs > 0
                    and incoming.embeddingGeneratedAtMs <= existing.embeddingGeneratedAtMs
                ):
                    accept_embedding = False
                else:
                    accept_embedding = True
            if accept_embedding:
                merged.embedding256 = list(incoming.embedding256)
                merged.embeddingModel = incoming.embeddingModel or existing.embeddingModel
                merged.embeddingVersion = max(existing.embeddingVersion, incoming.embeddingVersion)
                merged.embeddingDimensionality = incoming.embeddingDimensionality
                merged.embeddingSourceMetadataVersion = incoming.embeddingSourceMetadataVersion or incoming.metadataVersion
                merged.embeddingGeneratedAtMs = incoming.embeddingGeneratedAtMs or now_ms

        merged.lastIndexedAtMs = now_ms
        merged.updatedAtMs = max(existing.updatedAtMs, now_ms) if incoming_is_older else now_ms
        return merged

    @staticmethod
    def _inline_entry_identities(ikey: str, ival: Any) -> Tuple[str, str, str]:
        """Returns (raw_key, canonical_id, media_key) normalized for an inline shard entry."""
        raw_key = str(ikey or "").strip()
        if isinstance(ival, dict):
            rec_cid = str(ival.get("canonicalId") or ival.get("mediaKey") or raw_key).strip()
            rec_mk = str(ival.get("mediaKey") or "").strip()
        elif isinstance(ival, CatalogRecordV3):
            rec_cid = str(ival.canonicalId or ival.mediaKey or raw_key).strip()
            rec_mk = str(ival.mediaKey or "").strip()
        else:
            rec_cid = raw_key
            rec_mk = ""
        return raw_key, rec_cid, rec_mk

    @classmethod
    def _collect_inline_redirect_keys(
        cls,
        inline_map: Any,
        *,
        exclude: Iterable[str] = (),
    ) -> Set[str]:
        """Collects raw keys, canonicalIds, and mediaKeys of inline entries to check for durable redirects."""
        if not isinstance(inline_map, dict) or not inline_map:
            return set()
        excluded = {str(x).strip() for x in exclude if x}
        keys: Set[str] = set()
        for ikey, ival in inline_map.items():
            raw_key, rec_cid, rec_mk = cls._inline_entry_identities(ikey, ival)
            for cand in (raw_key, rec_cid, rec_mk):
                if cand and cand not in excluded:
                    keys.add(cand)
        return keys

    @classmethod
    def _is_inline_entry_redirected(
        cls,
        ikey: str,
        ival: Any,
        redirected_map: Optional[Mapping[str, str]],
    ) -> bool:
        """Returns True if durable redirects route this inline entry away from its canonical identity."""
        if not redirected_map:
            return False
        raw_key, rec_cid, rec_mk = cls._inline_entry_identities(ikey, ival)
        for cand in (raw_key, rec_cid, rec_mk):
            if not cand:
                continue
            target = str(redirected_map.get(cand) or "").strip()
            if target and target != rec_cid:
                return True
        return False

    def _resolve_catalog_redirect_chains(
        self,
        db: Any,
        start_ids: Iterable[str],
        *,
        max_hops: int = 16,
    ) -> Tuple[Dict[str, str], Dict[str, str], Set[str], int]:
        """Boundedly resolves catalog redirect chains (cycle-safe, max_hops cap) using _lookup_catalog_redirects."""
        starts = list(dict.fromkeys(str(s).strip() for s in start_ids if s and str(s).strip()))
        if not starts:
            return {}, {}, set(), 0
        rmap: Dict[str, str] = {}
        queried: Set[str] = set()
        frontier = list(starts)
        total_reads = 0
        for _ in range(max_hops + 1):
            if not frontier:
                break
            queried.update(frontier)
            fetched, r_reads = self._lookup_catalog_redirects(db, frontier)
            total_reads += r_reads
            if not fetched:
                break
            rmap.update(fetched)
            next_frontier = [t for t in fetched.values() if t and t not in queried]
            frontier = list(dict.fromkeys(next_frontier))
        targets: Dict[str, str] = {}
        unresolved: Set[str] = set()
        for s in starts:
            cur = s
            visited: Set[str] = {cur}
            hit_problem = False
            reached_terminal = False
            for _ in range(max_hops):
                nxt = str(rmap.get(cur) or "").strip()
                if not nxt or nxt == cur:
                    if cur in queried:
                        reached_terminal = True
                    else:
                        hit_problem = True
                    break
                if nxt in visited:
                    hit_problem = True
                    break
                visited.add(nxt)
                cur = nxt
            if not reached_terminal and not hit_problem:
                nxt = str(rmap.get(cur) or "").strip()
                if cur in queried and (not nxt or nxt == cur):
                    reached_terminal = True
                else:
                    hit_problem = True
            targets[s] = cur
            if hit_problem or not reached_terminal:
                unresolved.add(s)
        return rmap, targets, unresolved, total_reads

    def _lookup_catalog_redirects(
        self,
        db: Any,
        candidate_keys: Iterable[str],
    ) -> Tuple[Dict[str, str], int]:
        """Batch-reads durable redirect docs for candidate catalog IDs/keys, matching strictly by doc ID."""
        unique_keys = list(dict.fromkeys(k.strip() for k in candidate_keys if k and k.strip()))
        if not unique_keys:
            return {}, 0
        doc_id_to_keys: Dict[str, List[str]] = {}
        refs: List[Any] = []
        for k in unique_keys:
            doc_id = _safe_doc_id(k)
            if doc_id not in doc_id_to_keys:
                doc_id_to_keys[doc_id] = []
                refs.append(self._catalog_redirect_doc(db, k))
            doc_id_to_keys[doc_id].append(k)
        snaps = self._batch_get(db, refs)
        redirect_map: Dict[str, str] = {}
        for snap in snaps:
            if not getattr(snap, "exists", False):
                continue
            ref = getattr(snap, "reference", None)
            snap_id = str(getattr(ref, "id", "") or getattr(snap, "id", "") or "").strip()
            data = snap.to_dict() if hasattr(snap, "to_dict") else None
            if not isinstance(data, dict):
                continue
            target = str(data.get("redirectTo") or data.get("canonicalId") or "").strip()
            if not target:
                continue
            from_cid = str(data.get("fromCanonicalId") or "").strip()
            if from_cid:
                redirect_map[from_cid] = target
            matched_keys = doc_id_to_keys.get(snap_id) or doc_id_to_keys.get(_safe_doc_id(snap_id)) or ()
            for k in matched_keys:
                redirect_map[k] = target
        return redirect_map, len(refs)

    @classmethod
    def _filter_remaining_inline_records(
        cls,
        live_inline: Any,
        *,
        migrated_cids: Set[str],
        removed_cids: Set[str],
        migrated_media_keys: Optional[Set[str]] = None,
        redirected_map: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        if not isinstance(live_inline, dict) or not live_inline:
            return {}
        excluded_identities = migrated_cids | removed_cids | (migrated_media_keys or set())
        kept: Dict[str, Dict[str, Any]] = {}
        for ikey, ival in live_inline.items():
            if not isinstance(ival, dict):
                continue
            raw_key, rec_cid, rec_mk = cls._inline_entry_identities(ikey, ival)
            if any(
                cand and (cand in excluded_identities or _safe_doc_id(cand) in excluded_identities)
                for cand in (raw_key, rec_cid, rec_mk)
            ):
                continue
            if cls._is_inline_entry_redirected(ikey, ival, redirected_map):
                continue
            kept[ikey] = ival
        return kept

    @staticmethod
    def _apply_remaining_inline_to_manifest(
        manifest_dict: Dict[str, Any],
        remaining_inline: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        md = dict(manifest_dict)
        md["records"] = remaining_inline
        md["migratedToPerRecordDocs"] = len(remaining_inline) == 0
        if not remaining_inline:
            return md
        cids: List[str] = list(md.get("canonicalIds") or [])
        cids_set = set(cids)
        lookup: Dict[str, str] = dict(md.get("lookupIndex") or {})
        rec_count = int(md.get("recordCount") or len(cids))
        for ikey, ival in remaining_inline.items():
            try:
                rec = CatalogRecordV3.model_validate(ival)
                cid = rec.canonicalId or rec.mediaKey or ikey
            except Exception:
                continue
            if cid not in cids_set:
                cids_set.add(cid)
                if len(cids) < 5000:
                    cids.append(cid)
                rec_count += 1
            if rec.mediaKey:
                lookup.setdefault(rec.mediaKey, cid)
            if rec.providerId and rec.titleId:
                lookup.setdefault(f"{rec.providerId}:{rec.titleId}", cid)
            for pkey, pval in rec.providers.items():
                lookup.setdefault(f"{pval.providerId}:{pval.providerItemId}", cid)
                if pval.mediaKey:
                    lookup.setdefault(pval.mediaKey, cid)
                if pkey and ":" in pkey:
                    lookup.setdefault(pkey, cid)
            if rec.imdbId:
                lookup.setdefault(f"imdb:{rec.imdbId.strip().lower()}", cid)
            if rec.tmdbId:
                lookup.setdefault(f"tmdb:{rec.tmdbId.strip().lower()}", cid)
        md["canonicalIds"] = cids
        md["recordCount"] = max(rec_count, len(cids_set))
        md["lookupIndex"] = lookup
        return md

    @staticmethod
    def _shard_manifest_dict(shard: CatalogShardV3) -> Dict[str, Any]:
        lookup: Dict[str, str] = {}
        for cid, rec in shard.records.items():
            if rec.mediaKey:
                lookup[rec.mediaKey] = cid
            if rec.providerId and rec.titleId:
                lookup[f"{rec.providerId}:{rec.titleId}"] = cid
            for pkey, pval in rec.providers.items():
                lookup[f"{pval.providerId}:{pval.providerItemId}"] = cid
                if pval.mediaKey:
                    lookup[pval.mediaKey] = cid
                if pkey and ":" in pkey:
                    lookup[pkey] = cid
            if rec.imdbId:
                lookup[f"imdb:{rec.imdbId.strip().lower()}"] = cid
            if rec.tmdbId:
                lookup[f"tmdb:{rec.tmdbId.strip().lower()}"] = cid
        return {
            "shardId": shard.shardId,
            "schemaVersion": shard.schemaVersion,
            "version": shard.version,
            "updatedAtMs": shard.updatedAtMs,
            "migratedToPerRecordDocs": True,
            "recordCount": len(shard.records),
            "canonicalIds": list(shard.records.keys())[:5000],
            "lookupIndex": lookup,
            "records": {},
        }

    def upsert_catalog_records(self, records: Sequence[CatalogRecordV3]) -> int:
        """Upserts deduplicated canonical catalog items using per-title docs and lightweight shard manifests without holding lock across DB I/O."""
        if not records:
            return 0
        with self._catalog_write_lock:
            return self._upsert_catalog_records_serialized(records)

    def _load_durable_catalog_shards_from_db(
        self,
        db: Any,
        shard_ids: Optional[Iterable[str]] = None,
        *,
        excluded_cids_by_shard: Optional[Dict[str, Set[str]]] = None,
        per_record_cids_out: Optional[Dict[str, Set[str]]] = None,
        per_record_media_keys_out: Optional[Dict[str, Set[str]]] = None,
        redirects_out: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> Tuple[Dict[str, CatalogShardV3], int]:
        """Reads durable shard manifests FIRST, then per-record subcollections SECOND, excluding redirected aliases."""
        target_sids = list(shard_ids) if shard_ids is not None else [f"shard_{i:02d}" for i in range(CATALOG_SHARD_COUNT)]
        loaded: Dict[str, CatalogShardV3] = {}
        reads = 0
        for sid in target_sids:
            shard_obj = CatalogShardV3(shardId=sid)
            excluded_cids = excluded_cids_by_shard.get(sid, set()) if excluded_cids_by_shard else set()

            # Read manifest FIRST so any concurrent inline -> per-record migration appears in BOTH reads.
            manifest_snap = self._catalog_col(db).document(sid).get()
            reads += 1
            mdata = manifest_snap.to_dict() if getattr(manifest_snap, "exists", False) and hasattr(manifest_snap, "to_dict") else None
            inline_map = mdata.get("records") if isinstance(mdata, dict) and isinstance(mdata.get("records"), dict) else {}

            # Stream per-record subcollection SECOND; per-record docs always take precedence over inline entries.
            sub_records: Dict[str, CatalogRecordV3] = {}
            sub_cids: Set[str] = set()
            sub_media_keys: Set[str] = set()
            sub_col = self._catalog_records_col(db, sid)
            if hasattr(sub_col, "stream"):
                rec_snaps = list(sub_col.stream())
                reads += len(rec_snaps)
                for rsnap in rec_snaps:
                    rref = getattr(rsnap, "reference", None)
                    rsnap_id = str(getattr(rref, "id", "") or getattr(rsnap, "id", "") or "").strip()
                    if rsnap_id:
                        sub_cids.add(rsnap_id)
                    rdata = rsnap.to_dict() if hasattr(rsnap, "to_dict") else None
                    if isinstance(rdata, dict):
                        try:
                            rec_obj = CatalogRecordV3.model_validate(rdata)
                        except Exception as rec_exc:
                            logger.warning("Skipping corrupt durable catalog record in %s: %s", sid, type(rec_exc).__name__)
                            continue
                        cid = (rec_obj.canonicalId or rec_obj.mediaKey or "").strip()
                        if cid:
                            sub_records[cid] = rec_obj
                            sub_cids.add(cid)
                            if rec_obj.canonicalId and rec_obj.canonicalId.strip():
                                sub_cids.add(rec_obj.canonicalId.strip())
                            if rec_obj.mediaKey and rec_obj.mediaKey.strip():
                                sub_media_keys.add(rec_obj.mediaKey.strip())
            if per_record_cids_out is not None:
                per_record_cids_out[sid] = set(sub_cids)
            if per_record_media_keys_out is not None:
                per_record_media_keys_out[sid] = set(sub_media_keys)

            sub_identities = sub_cids | sub_media_keys | excluded_cids
            candidate_inline: List[Tuple[str, Dict[str, Any], str, CatalogRecordV3]] = []
            if inline_map:
                for ikey, rdata in inline_map.items():
                    if not isinstance(rdata, dict):
                        continue
                    raw_key, rec_cid, rec_mk = self._inline_entry_identities(ikey, rdata)
                    if any(
                        cand and (cand in sub_identities or _safe_doc_id(cand) in sub_identities)
                        for cand in (raw_key, rec_cid, rec_mk)
                    ):
                        continue
                    try:
                        rec_obj = CatalogRecordV3.model_validate(rdata)
                    except Exception as rec_exc:
                        logger.warning("Skipping corrupt inline catalog record in %s: %s", sid, type(rec_exc).__name__)
                        continue
                    cid = (rec_obj.canonicalId or rec_obj.mediaKey or "").strip()
                    mk = (rec_obj.mediaKey or "").strip()
                    if (
                        not cid
                        or cid in sub_identities
                        or _safe_doc_id(cid) in sub_identities
                        or (mk and (mk in sub_identities or _safe_doc_id(mk) in sub_identities))
                    ):
                        continue
                    candidate_inline.append((ikey, rdata, cid, rec_obj))

            has_remaining_inline = False
            if candidate_inline:
                cand_keys = self._collect_inline_redirect_keys(
                    {ik: rd for ik, rd, _cid, _ro in candidate_inline}
                )
                redir_map, redir_reads = self._lookup_catalog_redirects(db, cand_keys)
                reads += redir_reads
                if redirects_out is not None:
                    redirects_out[sid] = dict(redir_map)
                for ikey, rdata, cid, rec_obj in candidate_inline:
                    if self._is_inline_entry_redirected(ikey, rdata, redir_map):
                        continue
                    shard_obj.records[cid] = rec_obj
                    has_remaining_inline = True

            # Per-record subcollection docs always take precedence over inline entries.
            shard_obj.records.update(sub_records)
            shard_obj.migratedToPerRecordDocs = not has_remaining_inline
            shard_obj.recordCount = len(shard_obj.records)
            shard_obj.canonicalIds = list(shard_obj.records.keys())
            loaded[sid] = shard_obj
        return loaded, reads

    def _bump_catalog_publish_generation(
        self,
        db: Any,
        fb_fs: Any,
        dirty_shards: Set[str],
    ) -> Tuple[int, int, Dict[str, int]]:
        """Atomically increments global and per-dirty-shard publish generations after record commits."""
        meta_ref = self._global_meta_doc(db, "catalog_publish_state")

        def _tx_bump(tx: Any) -> Tuple[int, int, Dict[str, int]]:
            snap = self._tx_get(db, tx, meta_ref)
            prev_gen, shard_gens, prev_pool_needed, prev_pending_dest = self._parse_publish_meta(snap)
            new_gen = prev_gen + 1
            shard_gens = dict(shard_gens)
            assigned_shards: Dict[str, int] = {}
            for sid in dirty_shards:
                nxt = int(shard_gens.get(sid) or 0) + 1
                shard_gens[sid] = nxt
                assigned_shards[sid] = nxt
            tx.set(
                meta_ref,
                {
                    "generation": new_gen,
                    "shardGenerations": shard_gens,
                    "servingPoolRebuildNeeded": bool(prev_pool_needed),
                    "pendingDestManifestShards": sorted(prev_pending_dest),
                    "updatedAtMs": _utc_now_ms(),
                },
                merge=False,
            )
            return prev_gen, new_gen, assigned_shards

        return self._run_db_tx(db, fb_fs, _tx_bump)

    def _upsert_catalog_records_serialized(self, records: Sequence[CatalogRecordV3]) -> int:
        shards = self._load_catalog_shards()
        changed_records: Dict[Tuple[str, str], CatalogRecordV3] = {}
        raw_records_by_target: Dict[Tuple[str, str], List[CatalogRecordV3]] = {}
        removed_records: Dict[Tuple[str, str], Tuple[str, str]] = {}
        dirty_shards: Set[str] = set()
        now_ms = _utc_now_ms()
        upserted = 0

        with self._lock:
            shards = dict(self._catalog_shards or shards)
            local_ext = dict(self._ext_id_to_canonical)
            local_prov = dict(self._provider_to_canonical)
            local_ty = dict(self._title_year_to_canonical)
            cloned_shards: Set[str] = set()

            def _cow_shard(target_sid: str) -> CatalogShardV3:
                cur = shards.get(target_sid)
                if cur is None:
                    fresh = CatalogShardV3(shardId=target_sid)
                    shards[target_sid] = fresh
                    cloned_shards.add(target_sid)
                    return fresh
                if target_sid in cloned_shards:
                    return cur
                cloned = cur.model_copy(update={"records": dict(cur.records)})
                shards[target_sid] = cloned
                cloned_shards.add(target_sid)
                return cloned

            for rec in records:
                # Resolve existing canonical identity deterministically
                target_cid: Optional[str] = None
                if rec.canonicalId:
                    for s in shards.values():
                        if rec.canonicalId in s.records:
                            target_cid = rec.canonicalId
                            break
                if target_cid is None and rec.imdbId:
                    target_cid = local_ext.get(f"imdb:{rec.imdbId.strip().lower()}")
                if target_cid is None and rec.tmdbId:
                    target_cid = local_ext.get(f"tmdb:{rec.tmdbId.strip().lower()}")
                if target_cid is None and rec.mediaKey:
                    target_cid = local_prov.get(rec.mediaKey)
                if target_cid is None:
                    for pval in rec.providers.values():
                        cand = local_prov.get(f"{pval.providerId}:{pval.providerItemId}")
                        if cand:
                            target_cid = cand
                            break
                if target_cid is None and rec.releaseYear:
                    norm = rec.normalizedTitle or _catalog_norm_title(rec.title)
                    ctype = (rec.contentType or rec.format or "movie").lower()
                    if norm:
                        target_cid = local_ty.get(f"{ctype}:{norm}:{rec.releaseYear}")

                preferred_cid = (rec.canonicalId or "").strip()
                # Canonical ID upgrade when imdb:/tmdb: arrives later for a weaker moviebox:/title: key
                canonical_id = (target_cid or preferred_cid or rec.mediaKey).strip()
                if (
                    target_cid
                    and preferred_cid
                    and preferred_cid != target_cid
                    and (
                        preferred_cid.startswith("imdb:")
                        or (preferred_cid.startswith("tmdb:") and not target_cid.startswith("imdb:"))
                    )
                    and not target_cid.startswith("imdb:")
                ):
                    canonical_id = preferred_cid

                if not canonical_id:
                    continue

                sid = _shard_id_for_media_key(canonical_id)
                cur_shard = shards.get(sid)
                existing = cur_shard.records.get(canonical_id) if cur_shard is not None else None

                removed_alias = False
                # Clean up upgraded weak ID or legacy non-canonical duplicate keyed by raw mediaKey
                for weak_key in {k for k in (target_cid, rec.mediaKey) if k and k != canonical_id}:
                    for old_sid in list(shards.keys()):
                        old_shard_ro = shards[old_sid]
                        if weak_key in old_shard_ro.records:
                            old_shard = _cow_shard(old_sid)
                            legacy = old_shard.records.pop(weak_key)
                            if existing is None:
                                existing = legacy
                            else:
                                existing = self._merge_catalog_records(existing, legacy, canonical_id, now_ms)
                            old_shard.version += 1
                            old_shard.updatedAtMs = now_ms
                            old_shard.recordCount = len(old_shard.records)
                            dirty_shards.add(old_sid)
                            removed_records[(old_sid, weak_key)] = (sid, canonical_id)
                            removed_alias = True
                            changed_records.pop((old_sid, weak_key), None)

                merged = self._merge_catalog_records(existing, rec, canonical_id, now_ms)
                if (
                    not removed_alias
                    and existing is not None
                    and existing.synopsis == merged.synopsis
                    and existing.metadataVersion == merged.metadataVersion
                    and existing.imdbRating == merged.imdbRating
                    and existing.imdbRatingCount == merged.imdbRatingCount
                    and existing.originalLanguageCode == merged.originalLanguageCode
                    and existing.productionCountries == merged.productionCountries
                    and existing.cinemaIndustryClusters == merged.cinemaIndustryClusters
                    and existing.embedding256 == merged.embedding256
                    and self._providers_semantically_equal(existing.providers, merged.providers)
                    and existing.hydrationStatus == merged.hydrationStatus
                    and existing.enrichmentStatus == merged.enrichmentStatus
                    and existing.available == merged.available
                    and cur_shard is not None
                    and canonical_id in cur_shard.records
                ):
                    continue

                shard = _cow_shard(sid)
                shard.records[canonical_id] = merged
                shard.version += 1
                shard.updatedAtMs = now_ms
                shard.migratedToPerRecordDocs = True
                shard.recordCount = len(shard.records)
                dirty_shards.add(sid)
                changed_records[(sid, canonical_id)] = merged
                target_raw_list: List[CatalogRecordV3] = []
                for weak_key_tup, mapped_target in list(removed_records.items()):
                    if mapped_target == (sid, canonical_id) and weak_key_tup in raw_records_by_target:
                        target_raw_list.extend(raw_records_by_target.pop(weak_key_tup))
                target_raw_list.extend(raw_records_by_target.get((sid, canonical_id), []))
                target_raw_list.append(rec.model_copy(deep=True))
                raw_records_by_target[(sid, canonical_id)] = target_raw_list
                removed_records.pop((sid, canonical_id), None)
                upserted += 1
                self._index_catalog_record(canonical_id, merged, local_ext, local_prov, local_ty)

            if not dirty_shards:
                return 0
            shards_snapshot = shards

        # Perform Firestore network I/O OUTSIDE self._lock
        db = self._require_db()
        writes_done = 0
        reads_done = 0
        did_publish_pool = True
        pool_records: List[CatalogRecordV3] = []
        published_gen: Optional[int] = None
        if db is not None:
            try:
                sample_doc = self._catalog_col(db).document("shard_00")
                supports_subcol = hasattr(sample_doc, "collection")
                fb_fs = _get_fb_firestore()
                supports_tx = (
                    hasattr(db, "transaction")
                    and (hasattr(db, "sql_transaction") or (fb_fs is not None and hasattr(fb_fs, "transactional")))
                )
                writes: List[Tuple[Any, Dict[str, Any], bool]] = []
                deletes: List[Any] = []
                redirected_targets: Dict[Tuple[str, str], Tuple[str, str]] = {}
                if supports_subcol:
                    if supports_tx and changed_records:
                        aliases_by_target: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
                        for old_key, target in removed_records.items():
                            # A single batch can upgrade the same record more than once.
                            while target in removed_records:
                                target = removed_records[target]
                            aliases_by_target.setdefault(target, []).append(old_key)

                        # Budget per transaction: _redirect_meta ~ 2 ops (read + optional write),
                        # target ~ 10 ops (redirect hops + get/set + possible redirect),
                        # alias ~ 3 ops (get rec + delete rec + set redirect). Stay well under 450 ops/tx.
                        chunk_op_limit = 400
                        chunks: List[List[Tuple[Tuple[str, str], List[Tuple[str, str]]]]] = []
                        chunk: List[Tuple[Tuple[str, str], List[Tuple[str, str]]]] = []
                        chunk_keys: Set[Tuple[str, str]] = set()
                        chunk_ops = 2
                        max_aliases_per_group = 90
                        orig_changed_records = dict(changed_records)
                        for key in changed_records:
                            aliases = aliases_by_target.get(key, [])
                            for start in range(0, max(1, len(aliases)), max_aliases_per_group):
                                group = aliases[start : start + max_aliases_per_group]
                                group_ops = 10 + 3 * len(group)
                                if chunk and (chunk_ops + group_ops > chunk_op_limit or key in chunk_keys):
                                    chunks.append(chunk)
                                    chunk = []
                                    chunk_keys = set()
                                    chunk_ops = 2
                                chunk.append((key, group))
                                chunk_keys.add(key)
                                chunk_ops += group_ops
                        if chunk:
                            chunks.append(chunk)

                        def _apply_catalog_tx(
                            tx: Any, targets: List[Tuple[Tuple[str, str], List[Tuple[str, str]]]],
                        ) -> Tuple[Dict[Tuple[str, str], CatalogRecordV3], Dict[Tuple[str, str], Tuple[str, str]], Set[Tuple[str, str]], int, int]:
                            # Firestore requires all reads to precede writes.
                            refs: Dict[Tuple[str, str], Any] = {}
                            durable: Dict[Tuple[str, str], CatalogRecordV3] = {}
                            resolved_map: Dict[Tuple[str, str], Tuple[str, str]] = {}
                            unresolved_keys: Set[Tuple[str, str]] = set()
                            tx_reads = 0

                            redir_meta_ref = self._catalog_redirect_meta_doc(db)
                            redir_meta_snap = self._tx_get(db, tx, redir_meta_ref)
                            tx_reads += 1
                            prev_redir_gen = self._parse_redirect_generation(redir_meta_snap)

                            for key, _aliases in targets:
                                sid_k, cid_k = key
                                resolved_cid, redir_reads, resolved_ok = self._follow_catalog_redirect_in_tx(db, tx, cid_k)
                                tx_reads += redir_reads
                                if not resolved_ok:
                                    logger.warning(
                                        "Skipping catalog upsert for %s: unresolved redirect chain at %s",
                                        cid_k,
                                        resolved_cid,
                                    )
                                    unresolved_keys.add(key)
                                    continue
                                if resolved_cid and resolved_cid != cid_k:
                                    resolved_sid = _shard_id_for_media_key(resolved_cid)
                                    resolved_map[key] = (resolved_sid, resolved_cid)
                                else:
                                    resolved_map[key] = key

                            active_targets = [(key, aliases) for key, aliases in targets if key not in unresolved_keys]
                            if not active_targets:
                                return {}, {}, unresolved_keys, tx_reads, 0

                            read_keys: Set[Tuple[str, str]] = set()
                            for key, aliases in active_targets:
                                read_keys.add(resolved_map[key])
                                read_keys.add(key)
                                read_keys.update(aliases)

                            for doc_key in read_keys:
                                ref = self._catalog_record_doc(db, *doc_key)
                                refs[doc_key] = ref
                                snap = self._tx_get(db, tx, ref)
                                tx_reads += 1
                                if getattr(snap, "exists", False):
                                    try:
                                        durable[doc_key] = CatalogRecordV3.model_validate(snap.to_dict())
                                    except (TypeError, ValueError):
                                        pass

                            # Fall back to legacy inline shard records for any keys missing from per-record subcollections.
                            missing_by_shard: Dict[str, List[Tuple[str, str]]] = {}
                            for doc_key in read_keys:
                                if doc_key not in durable:
                                    missing_by_shard.setdefault(doc_key[0], []).append(doc_key)
                            for msid, missing_keys in missing_by_shard.items():
                                msnap = self._tx_get(db, tx, self._catalog_col(db).document(msid))
                                tx_reads += 1
                                mdata = msnap.to_dict() if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict") else None
                                inline_map = mdata.get("records") if isinstance(mdata, dict) and isinstance(mdata.get("records"), dict) else {}
                                if not inline_map:
                                    continue
                                for doc_key in missing_keys:
                                    _, doc_cid = doc_key
                                    raw_inline = inline_map.get(doc_cid)
                                    if raw_inline is None:
                                        for ival in inline_map.values():
                                            if isinstance(ival, dict) and (ival.get("canonicalId") or ival.get("mediaKey")) == doc_cid:
                                                raw_inline = ival
                                                break
                                    if isinstance(raw_inline, dict):
                                        try:
                                            durable[doc_key] = CatalogRecordV3.model_validate(raw_inline)
                                        except (TypeError, ValueError):
                                            pass

                            merged_out: Dict[Tuple[str, str], CatalogRecordV3] = {}
                            tx_writes = 0
                            redirects_written = 0
                            for key, aliases in active_targets:
                                final_key = resolved_map[key]
                                final_sid, final_cid = final_key
                                base = durable.get(final_key)
                                all_aliases = list(aliases)
                                if key != final_key:
                                    if key in durable:
                                        base = self._merge_catalog_records(base, durable[key], final_cid, now_ms)
                                    all_aliases.append(key)
                                for old_key in aliases:
                                    if old_key != final_key and old_key in durable:
                                        base = self._merge_catalog_records(base, durable[old_key], final_cid, now_ms)
                                # Apply ONLY raw caller records inside the tx (never stale pre-merged cache copies).
                                raw_list = raw_records_by_target.get(key) or [orig_changed_records[key]]
                                final_rec = base
                                for raw_rec in raw_list:
                                    final_rec = self._merge_catalog_records(final_rec, raw_rec, final_cid, now_ms)
                                assert final_rec is not None
                                tx.set(refs[final_key], final_rec.model_dump(mode="json"), merge=False)
                                durable[final_key] = final_rec
                                tx_writes += 1
                                for old_key in dict.fromkeys(all_aliases):
                                    if old_key == final_key:
                                        continue
                                    _, old_cid = old_key
                                    if old_key in aliases or old_key in durable:
                                        tx.delete(refs[old_key])
                                        tx_writes += 1
                                    redir_ref = self._catalog_redirect_doc(db, old_cid)
                                    tx.set(
                                        redir_ref,
                                        {
                                            "fromCanonicalId": old_cid,
                                            "redirectTo": final_cid,
                                            "canonicalId": final_cid,
                                            "updatedAtMs": now_ms,
                                        },
                                        merge=False,
                                    )
                                    tx_writes += 1
                                    redirects_written += 1
                                merged_out[final_key] = final_rec
                            if redirects_written > 0:
                                tx.set(
                                    redir_meta_ref,
                                    {
                                        "redirectGeneration": prev_redir_gen + 1,
                                        "updatedAtMs": now_ms,
                                    },
                                    merge=False,
                                )
                                tx_writes += 1
                            return merged_out, resolved_map, unresolved_keys, tx_reads, tx_writes

                        unresolved_all: Set[Tuple[str, str]] = set()
                        for targets in chunks:
                            merged_chunk, resolved_map, unresolved_chunk, tx_r, tx_w = self._run_db_tx(
                                db, fb_fs, lambda tx, _t=targets: _apply_catalog_tx(tx, _t)
                            )
                            reads_done += tx_r
                            writes_done += tx_w
                            unresolved_all.update(unresolved_chunk)
                            for orig_key, final_key in resolved_map.items():
                                if orig_key != final_key:
                                    redirected_targets[orig_key] = final_key
                                    dirty_shards.add(final_key[0])
                                    removed_records[orig_key] = final_key
                                    orig_sid, orig_cid = orig_key
                                    if orig_sid in shards_snapshot and orig_cid in shards_snapshot[orig_sid].records:
                                        shards_snapshot[orig_sid].records.pop(orig_cid, None)
                                        dirty_shards.add(orig_sid)
                                    changed_records.pop(orig_key, None)
                            for (sid, cid), final_rec in merged_chunk.items():
                                changed_records[(sid, cid)] = final_rec
                                if sid not in shards_snapshot:
                                    shards_snapshot[sid] = CatalogShardV3(shardId=sid)
                                shards_snapshot[sid].records[cid] = final_rec
                                shards_snapshot[sid].recordCount = len(shards_snapshot[sid].records)
                                dirty_shards.add(sid)

                        if unresolved_all:
                            for ukey in unresolved_all:
                                orig_sid, orig_cid = ukey
                                changed_records.pop(ukey, None)
                                if orig_sid in shards_snapshot:
                                    shards_snapshot[orig_sid].records.pop(orig_cid, None)
                                    shards_snapshot[orig_sid].recordCount = len(shards_snapshot[orig_sid].records)
                                if ukey in orig_changed_records:
                                    upserted = max(0, upserted - 1)
                            for old_key, target_key in list(removed_records.items()):
                                cur_t = target_key
                                seen_t: Set[Tuple[str, str]] = set()
                                while cur_t in removed_records and cur_t not in seen_t:
                                    seen_t.add(cur_t)
                                    cur_t = removed_records[cur_t]
                                if cur_t in unresolved_all:
                                    removed_records.pop(old_key, None)
                            dirty_shards = (
                                {s for s, _ in changed_records}
                                | {s for s, _ in removed_records}
                                | {s for s, _ in redirected_targets.values()}
                            )
                            if not changed_records and not removed_records and not redirected_targets:
                                with self._lock:
                                    self._fs_reads += reads_done
                                    self._fs_writes += writes_done
                                return 0

                        removed_cids_by_shard: Dict[str, Set[str]] = {}
                        for old_sid, old_cid in removed_records:
                            removed_cids_by_shard.setdefault(old_sid, set()).add(old_cid)

                        # Publish manifests and serving_pool from durable records (never stale shard cache)
                        # with monotonic generation + redirectGeneration guards so older/unchecked snapshots
                        # never overwrite newer publications or republish concurrently redirected aliases.
                        redir_meta_ref = self._catalog_redirect_meta_doc(db)
                        publish_ok = False
                        did_publish_pool = False
                        published_gen = None
                        pub_shards: Dict[str, CatalogShardV3] = {}
                        pool_records: List[CatalogRecordV3] = []
                        max_redirect_retries = 3
                        sorted_dirty_shards = sorted(dirty_shards)

                        for _redir_attempt in range(max_redirect_retries):
                            # Allocate a fresh monotonic publishGeneration on every attempt so retries
                            # rewrite already-published manifests (e.g. shard A) instead of skipping them.
                            _prev_gen, new_gen, new_shard_gens = self._bump_catalog_publish_generation(
                                db, fb_fs, dirty_shards
                            )
                            reads_done += 1
                            writes_done += 1
                            published_gen = new_gen

                            start_redir_snap = redir_meta_ref.get()
                            reads_done += 1
                            start_redirect_gen = self._parse_redirect_generation(start_redir_snap)

                            per_record_cids_by_shard: Dict[str, Set[str]] = {}
                            per_record_media_keys_by_shard: Dict[str, Set[str]] = {}
                            redirects_by_shard: Dict[str, Dict[str, str]] = {}
                            pub_shards, dur_reads = self._load_durable_catalog_shards_from_db(
                                db,
                                excluded_cids_by_shard=removed_cids_by_shard,
                                per_record_cids_out=per_record_cids_by_shard,
                                per_record_media_keys_out=per_record_media_keys_by_shard,
                                redirects_out=redirects_by_shard,
                            )
                            reads_done += dur_reads

                            redirect_gen_mismatch = False
                            for sid in sorted_dirty_shards:
                                target_shard = pub_shards.get(sid) or CatalogShardV3(shardId=sid)
                                manifest_dict = self._shard_manifest_dict(target_shard)
                                sid_gen = new_shard_gens.get(sid, new_gen)
                                manifest_dict["publishGeneration"] = sid_gen
                                manifest_ref = self._catalog_col(db).document(sid)
                                changed_for_sid = [rec for (s_k, _cid), rec in changed_records.items() if s_k == sid]
                                migrated_cids = per_record_cids_by_shard.get(sid, set()) | {
                                    cid for (s_k, cid) in changed_records if s_k == sid
                                }
                                migrated_media_keys = per_record_media_keys_by_shard.get(sid, set()) | {
                                    rec.mediaKey.strip() for rec in changed_for_sid if rec.mediaKey and rec.mediaKey.strip()
                                }
                                removed_cids = removed_cids_by_shard.get(sid, set())
                                known_redirects_for_sid = redirects_by_shard.get(sid, {})

                                def _tx_pub_manifest(
                                    tx: Any,
                                    _ref: Any = manifest_ref,
                                    _md: Dict[str, Any] = manifest_dict,
                                    _g: int = sid_gen,
                                    _migrated: Set[str] = migrated_cids,
                                    _migrated_mks: Set[str] = migrated_media_keys,
                                    _removed: Set[str] = removed_cids,
                                    _known_redirects: Dict[str, str] = known_redirects_for_sid,
                                    _start_redir_gen: int = start_redirect_gen,
                                ) -> Tuple[str, int, Set[str]]:
                                    # Verify redirectGeneration FIRST before reading/publishing manifest.
                                    tx_rm_snap = self._tx_get(db, tx, redir_meta_ref)
                                    tx_reads = 1
                                    tx_redirect_gen = self._parse_redirect_generation(tx_rm_snap)
                                    if tx_redirect_gen != _start_redir_gen:
                                        return "redirect_gen_mismatch", tx_reads, set()

                                    snap = self._tx_get(db, tx, _ref)
                                    tx_reads += 1
                                    cur_g = 0
                                    live_inline: Any = None
                                    if getattr(snap, "exists", False):
                                        sdata = snap.to_dict() if hasattr(snap, "to_dict") else None
                                        if isinstance(sdata, dict):
                                            cur_g = int(sdata.get("publishGeneration") or 0)
                                            live_inline = sdata.get("records")
                                    if _g <= cur_g:
                                        return "stale_gen", tx_reads, set()

                                    # Filter only by migrated/removed identities so ALL surviving inline keys
                                    # (including previously observed _known_redirects) are revalidated.
                                    surviving_inline = self._filter_remaining_inline_records(
                                        live_inline,
                                        migrated_cids=_migrated,
                                        removed_cids=_removed,
                                        migrated_media_keys=_migrated_mks,
                                    )
                                    late_stripped_cids: Set[str] = set()
                                    if surviving_inline:
                                        all_cand_keys = sorted(self._collect_inline_redirect_keys(surviving_inline))
                                        doc_id_to_cands: Dict[str, List[str]] = {}
                                        unique_doc_keys: List[str] = []
                                        for ck in all_cand_keys:
                                            did = _safe_doc_id(ck)
                                            if did not in doc_id_to_cands:
                                                doc_id_to_cands[did] = []
                                                unique_doc_keys.append(ck)
                                            doc_id_to_cands[did].append(ck)

                                        if len(all_cand_keys) <= 350:
                                            # Revalidate ALL surviving inline keys transactionally (never skip _known_redirects).
                                            tx_redirects: Dict[str, str] = {}
                                            for ck in unique_doc_keys:
                                                rsnap = self._tx_get(db, tx, self._catalog_redirect_doc(db, ck))
                                                tx_reads += 1
                                                if not getattr(rsnap, "exists", False):
                                                    continue
                                                rdata = rsnap.to_dict() if hasattr(rsnap, "to_dict") else None
                                                if not isinstance(rdata, dict):
                                                    continue
                                                target = str(rdata.get("redirectTo") or rdata.get("canonicalId") or "").strip()
                                                if not target:
                                                    continue
                                                rref = getattr(rsnap, "reference", None)
                                                rsnap_id = str(getattr(rref, "id", "") or getattr(rsnap, "id", "") or "").strip()
                                                from_cid = str(rdata.get("fromCanonicalId") or "").strip()
                                                if from_cid:
                                                    tx_redirects[from_cid] = target
                                                matched = (
                                                    doc_id_to_cands.get(rsnap_id)
                                                    or doc_id_to_cands.get(_safe_doc_id(rsnap_id))
                                                    or ()
                                                )
                                                for mk in matched:
                                                    tx_redirects[mk] = target
                                        else:
                                            tx_redirects = dict(_known_redirects)

                                        new_remaining = self._filter_remaining_inline_records(
                                            surviving_inline,
                                            migrated_cids=_migrated,
                                            removed_cids=_removed,
                                            migrated_media_keys=_migrated_mks,
                                            redirected_map=tx_redirects,
                                        )
                                        if len(new_remaining) < len(surviving_inline):
                                            for ikey, ival in surviving_inline.items():
                                                if ikey not in new_remaining:
                                                    raw_k, rec_cid, _rec_mk = self._inline_entry_identities(ikey, ival)
                                                    for dropped_id in (raw_k, rec_cid):
                                                        if dropped_id and dropped_id not in _migrated:
                                                            late_stripped_cids.add(dropped_id)
                                        remaining_inline = new_remaining
                                    else:
                                        remaining_inline = {}

                                    base_md = _md
                                    if late_stripped_cids:
                                        base_md = dict(_md)
                                        orig_cids = list(_md.get("canonicalIds") or [])
                                        filtered_cids = [c for c in orig_cids if c not in late_stripped_cids]
                                        base_md["canonicalIds"] = filtered_cids
                                        base_md["lookupIndex"] = {
                                            k: v for k, v in (_md.get("lookupIndex") or {}).items()
                                            if v not in late_stripped_cids
                                        }
                                        removed_count = len(orig_cids) - len(filtered_cids)
                                        base_md["recordCount"] = max(
                                            len(filtered_cids),
                                            int(_md.get("recordCount") or len(orig_cids)) - removed_count,
                                        )
                                    final_md = self._apply_remaining_inline_to_manifest(base_md, remaining_inline)
                                    tx.set(_ref, final_md, merge=False)
                                    return "written", tx_reads, late_stripped_cids

                                pub_status, pub_m_reads, late_stripped = self._run_db_tx(db, fb_fs, _tx_pub_manifest)
                                reads_done += pub_m_reads
                                if pub_status == "redirect_gen_mismatch":
                                    redirect_gen_mismatch = True
                                    break
                                if pub_status == "written":
                                    writes_done += 1
                                if late_stripped and sid in pub_shards:
                                    for dcid in late_stripped:
                                        pub_shards[sid].records.pop(dcid, None)
                                    pub_shards[sid].recordCount = len(pub_shards[sid].records)
                                    pub_shards[sid].canonicalIds = list(pub_shards[sid].records.keys())

                            if redirect_gen_mismatch:
                                continue

                            pool_records, pool_payload = self._build_serving_pool_payload(pub_shards)
                            pool_payload["publishGeneration"] = new_gen
                            pool_ref = self._catalog_col(db).document("serving_pool")

                            def _tx_pub_pool(
                                tx: Any,
                                _pool_ref: Any = pool_ref,
                                _pool_payload: Dict[str, Any] = pool_payload,
                                _g: int = new_gen,
                                _start_redir_gen: int = start_redirect_gen,
                            ) -> Tuple[str, int]:
                                # Verify redirectGeneration FIRST before reading/writing serving_pool.
                                tx_rm_snap = self._tx_get(db, tx, redir_meta_ref)
                                tx_reads = 1
                                tx_redirect_gen = self._parse_redirect_generation(tx_rm_snap)
                                if tx_redirect_gen != _start_redir_gen:
                                    return "redirect_stale", tx_reads

                                snap = self._tx_get(db, tx, _pool_ref)
                                tx_reads += 1
                                cur_g = 0
                                if getattr(snap, "exists", False):
                                    sdata = snap.to_dict() if hasattr(snap, "to_dict") else None
                                    if isinstance(sdata, dict):
                                        cur_g = int(sdata.get("publishGeneration") or 0)
                                if _g <= cur_g:
                                    return "stale_gen", tx_reads
                                tx.set(_pool_ref, _pool_payload, merge=False)
                                return "written", tx_reads

                            pool_status, pool_tx_reads = self._run_db_tx(db, fb_fs, _tx_pub_pool)
                            reads_done += pool_tx_reads
                            if pool_status == "redirect_stale":
                                continue
                            did_publish_pool = pool_status == "written"
                            if did_publish_pool:
                                writes_done += 1
                                shards_snapshot = pub_shards
                            publish_ok = True
                            break

                        if not publish_ok:
                            did_publish_pool = False
                            published_gen = None
                    else:
                        for (sid, cid), mrec in changed_records.items():
                            writes.append((self._catalog_record_doc(db, sid, cid), mrec.model_dump(mode="json"), False))
                        for old_key, target_key in removed_records.items():
                            old_sid, old_cid = old_key
                            _, target_cid = target_key
                            deletes.append(self._catalog_record_doc(db, old_sid, old_cid))
                            writes.append((
                                self._catalog_redirect_doc(db, old_cid),
                                {
                                    "fromCanonicalId": old_cid,
                                    "redirectTo": target_cid,
                                    "canonicalId": target_cid,
                                    "updatedAtMs": now_ms,
                                },
                                False,
                            ))
                        removed_cids_by_shard_ntx: Dict[str, Set[str]] = {}
                        for old_sid, old_cid in removed_records:
                            removed_cids_by_shard_ntx.setdefault(old_sid, set()).add(old_cid)
                        for sid in dirty_shards:
                            manifest_ref = self._catalog_col(db).document(sid)
                            manifest_dict = self._shard_manifest_dict(shards_snapshot[sid])
                            msnap = manifest_ref.get()
                            reads_done += 1
                            live_inline = (
                                msnap.to_dict().get("records")
                                if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict") and isinstance(msnap.to_dict(), dict)
                                else None
                            )
                            changed_for_sid = [rec for (s_k, _cid), rec in changed_records.items() if s_k == sid]
                            migrated_cids = {cid for (s_k, cid) in changed_records if s_k == sid}
                            migrated_media_keys = {
                                rec.mediaKey.strip() for rec in changed_for_sid if rec.mediaKey and rec.mediaKey.strip()
                            }
                            removed_cids_ntx = removed_cids_by_shard_ntx.get(sid, set())
                            pre_filtered = self._filter_remaining_inline_records(
                                live_inline,
                                migrated_cids=migrated_cids,
                                removed_cids=removed_cids_ntx,
                                migrated_media_keys=migrated_media_keys,
                            )
                            cand_keys = self._collect_inline_redirect_keys(pre_filtered)
                            redir_map, redir_reads = self._lookup_catalog_redirects(db, cand_keys)
                            reads_done += redir_reads
                            remaining_inline = self._filter_remaining_inline_records(
                                pre_filtered,
                                migrated_cids=migrated_cids,
                                removed_cids=removed_cids_ntx,
                                migrated_media_keys=migrated_media_keys,
                                redirected_map=redir_map,
                            )
                            writes.append((manifest_ref, self._apply_remaining_inline_to_manifest(manifest_dict, remaining_inline), False))
                        pool_records, pool_payload = self._build_serving_pool_payload(shards_snapshot)
                        writes.append((self._catalog_col(db).document("serving_pool"), pool_payload, False))
                else:
                    for sid in dirty_shards:
                        writes.append((self._catalog_col(db).document(sid), shards_snapshot[sid].model_dump(mode="json"), False))
                    pool_records, pool_payload = self._build_serving_pool_payload(shards_snapshot)
                    writes.append((self._catalog_col(db).document("serving_pool"), pool_payload, False))

                if deletes:
                    writes_done += self._batch_delete(db, deletes)
                if writes:
                    writes_done += self._batch_set(db, writes)
            except Exception as exc:
                if _is_quota_or_rate_error(exc):
                    with self._lock:
                        self._fs_quota_errors += 1
                raise EiPersistenceError(f"Firestore upsert_catalog_records failed ({type(exc).__name__})") from exc
        else:
            pool_records, _ = self._build_serving_pool_payload(shards_snapshot)

        with self._lock:
            if did_publish_pool:
                self._catalog_shards = shards_snapshot
                if published_gen is not None:
                    self._last_published_gen = published_gen
            else:
                self._last_published_gen = 0
                if not self._catalog_shards:
                    self._catalog_shards = shards_snapshot
                else:
                    for (sid, cid), final_rec in changed_records.items():
                        if sid in self._catalog_shards:
                            self._catalog_shards[sid].records[cid] = final_rec
            if removed_records:
                self._rebuild_catalog_indexes_locked()
            else:
                for (_, cid), final_rec in changed_records.items():
                    self._canonical_ids_set.add(cid)
                    self._index_catalog_record(
                        cid, final_rec, self._ext_id_to_canonical, self._provider_to_canonical, self._title_year_to_canonical,
                    )
            for _, cid in changed_records:
                self._point_record_cache.pop(cid, None)
            for _, old_cid in removed_records:
                self._point_record_cache.pop(old_cid, None)
            self._fs_reads += reads_done
            self._fs_writes += writes_done
            now_after = time.monotonic()
            if did_publish_pool:
                self._catalog_cache_exp = now_after + CATALOG_CACHE_TTL_SEC
                self._serving_pool_records = list(pool_records)
                self._serving_pool_cache_exp = now_after + CATALOG_CACHE_TTL_SEC
                if self._scoring_index is not None:
                    self._patch_scoring_index_locked(
                        list(changed_records.values()),
                        removed_cids=[cid for _, cid in removed_records],
                    )
                    self._scoring_index_exp = now_after + CATALOG_CACHE_TTL_SEC
            else:
                self._catalog_cache_exp = 0.0
                self._serving_pool_cache_exp = 0.0
                self._scoring_index = None
                self._scoring_index_pos.clear()
                self._scoring_index_exp = 0.0
            self._point_record_miss_exp.clear()
        if upserted > 0 or removed_records:
            try:
                from ei.routes import invalidate_admin_ei_overview_cache

                invalidate_admin_ei_overview_cache()
            except Exception:
                pass
        return upserted

    def migrate_legacy_catalog_shards(
        self,
        *,
        max_shards: int = CATALOG_SHARD_COUNT,
        start_after_shard: Optional[str] = None,
        rebuild_serving_pool: bool = False,
    ) -> Dict[str, Any]:
        """Idempotently migrates legacy monolithic shard docs with inline records into per-title Firestore docs."""
        with self._catalog_write_lock:
            return self._migrate_legacy_catalog_shards_serialized(
                max_shards=max_shards,
                start_after_shard=start_after_shard,
                rebuild_serving_pool=rebuild_serving_pool,
            )

    @staticmethod
    def _canon_json(val: Any) -> str:
        return json.dumps(val, sort_keys=True, separators=(",", ":"), default=str)

    @staticmethod
    def _doc_ref_key(ref: Any) -> str:
        return str(getattr(ref, "path", "") or getattr(ref, "id", "") or "").strip()

    @staticmethod
    def _legacy_migration_meta_matches(existing_data: Any, sid: str, src_key: str) -> Optional[Dict[str, Any]]:
        if not isinstance(existing_data, dict):
            return None
        meta = existing_data.get("_legacyMigrationMeta")
        if not isinstance(meta, dict):
            return None
        if str(meta.get("sourceShard") or "").strip() != sid:
            return None
        if str(meta.get("sourceKey") or "").strip() != src_key:
            return None
        stored_payload_canon = meta.get("payloadCanon")
        if not isinstance(stored_payload_canon, str) or not stored_payload_canon:
            return None
        body_without_meta = {k: v for k, v in existing_data.items() if k != "_legacyMigrationMeta"}
        if EiV3Repository._canon_json(body_without_meta) != stored_payload_canon:
            return None
        return meta

    @staticmethod
    def _parse_publish_meta(snap: Any) -> Tuple[int, Dict[str, int], bool, Set[str]]:
        if not getattr(snap, "exists", False):
            return 0, {}, False, set()
        data = snap.to_dict() if hasattr(snap, "to_dict") else None
        if not isinstance(data, dict):
            return 0, {}, False, set()
        gen = int(data.get("generation") or 0)
        raw_sg = data.get("shardGenerations")
        shard_gens: Dict[str, int] = {}
        if isinstance(raw_sg, dict):
            for k, v in raw_sg.items():
                ks = str(k).strip()
                if ks:
                    shard_gens[ks] = int(v or 0)
        pool_rebuild_needed = bool(data.get("servingPoolRebuildNeeded"))
        valid_sids = {f"shard_{i:02d}" for i in range(CATALOG_SHARD_COUNT)}
        raw_pending = data.get("pendingDestManifestShards")
        pending_dest: Set[str] = set()
        if isinstance(raw_pending, (list, tuple, set)):
            for item in raw_pending:
                s = str(item or "").strip()
                if s in valid_sids:
                    pending_dest.add(s)
        return gen, shard_gens, pool_rebuild_needed, pending_dest

    @staticmethod
    def _parse_publish_state(snap: Any) -> Tuple[int, Dict[str, int]]:
        gen, shard_gens, _pool_needed, _pending_dest = EiV3Repository._parse_publish_meta(snap)
        return gen, shard_gens

    @staticmethod
    def _is_sk_redirected_from_snaps(
        sk: str,
        dc_val: str,
        redir_snaps: Dict[str, Any],
        *,
        max_hops: int = 16,
    ) -> bool:
        if not sk:
            return False
        cur = sk
        visited: Set[str] = {cur}
        hit_problem = False
        reached_terminal = False
        for _ in range(max_hops):
            nxt = EiV3Repository._redirect_snap_target(redir_snaps.get(_safe_doc_id(cur)))
            if not nxt or nxt == cur:
                reached_terminal = True
                break
            if nxt in visited:
                hit_problem = True
                break
            visited.add(nxt)
            cur = nxt
        if not reached_terminal and not hit_problem:
            nxt = EiV3Repository._redirect_snap_target(redir_snaps.get(_safe_doc_id(cur)))
            if not nxt or nxt == cur:
                reached_terminal = True
            else:
                hit_problem = True
        if hit_problem or not reached_terminal:
            return True
        return cur != dc_val

    def _read_catalog_publish_state(self, db: Any) -> Tuple[int, Dict[str, int]]:
        pub_snap = self._global_meta_doc(db, "catalog_publish_state").get()
        with self._lock:
            self._fs_reads += 1
        return self._parse_publish_state(pub_snap)

    @staticmethod
    def _parse_migration_journal(snap: Any) -> Dict[str, List[Tuple[str, str]]]:
        if not getattr(snap, "exists", False):
            return {}
        data = snap.to_dict() if hasattr(snap, "to_dict") else None
        if not isinstance(data, dict):
            return {}
        raw_map = data.get("targetsBySrcKey")
        if not isinstance(raw_map, dict):
            return {}
        out: Dict[str, List[Tuple[str, str]]] = {}
        for sk, raw_tgts in raw_map.items():
            sk_s = str(sk or "").strip()
            if not sk_s or not isinstance(raw_tgts, (list, tuple)):
                continue
            bucket: List[Tuple[str, str]] = []
            seen: Set[Tuple[str, str]] = set()
            for item in raw_tgts:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    continue
                ds = str(item[0] or "").strip()
                dc = str(item[1] or "").strip()
                if ds and dc:
                    t = (ds, dc)
                    if t not in seen:
                        seen.add(t)
                        bucket.append(t)
            if bucket:
                out[sk_s] = bucket
        return out

    @staticmethod
    def _merge_journal_targets(
        base: Dict[str, List[Tuple[str, str]]],
        updates: Dict[str, List[Tuple[str, str]]],
    ) -> Dict[str, List[Tuple[str, str]]]:
        merged: Dict[str, List[Tuple[str, str]]] = {k: list(v) for k, v in base.items()}
        for sk, tgts in updates.items():
            bucket = merged.setdefault(sk, [])
            seen = set(bucket)
            for t in tgts:
                if t not in seen:
                    bucket.append(t)
                    seen.add(t)
        return merged

    @staticmethod
    def _parse_committed_migration_targets(raw: Any) -> Set[Tuple[str, str]]:
        if not isinstance(raw, dict):
            return set()
        items = raw.get("committedMigrationTargets")
        if not isinstance(items, list):
            return set()
        out: Set[Tuple[str, str]] = set()
        for pair in items:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                ds = str(pair[0] or "").strip()
                dc = str(pair[1] or "").strip()
                if ds and dc:
                    out.add((ds, dc))
        return out

    @staticmethod
    def _serialize_migration_journal(
        targets: Dict[str, List[Tuple[str, str]]],
        now_ms: int,
    ) -> Dict[str, Any]:
        return {
            "targetsBySrcKey": {
                sk: [[ds, dc] for ds, dc in tgts]
                for sk, tgts in sorted(targets.items())
                if tgts
            },
            "updatedAtMs": now_ms,
        }

    def _read_migration_journal(self, db: Any, sid: str) -> Dict[str, List[Tuple[str, str]]]:
        j_snap = self._global_meta_doc(db, f"catalog_migration_journal_{sid}").get()
        with self._lock:
            self._fs_reads += 1
        return self._parse_migration_journal(j_snap)

    def _prune_migration_journal(
        self,
        db: Any,
        fb_fs: Any,
        supports_tx: bool,
        sid: str,
        removed_targets: Set[Tuple[str, str]],
        now_ms: int,
    ) -> None:
        if not removed_targets:
            return
        journal_ref = self._global_meta_doc(db, f"catalog_migration_journal_{sid}")
        try:
            if supports_tx:
                def _tx_prune_journal(
                    tx: Any,
                    _jref: Any = journal_ref,
                    _removed: Set[Tuple[str, str]] = removed_targets,
                ) -> Tuple[int, int]:
                    j_snap = self._tx_get(db, tx, _jref)
                    if not getattr(j_snap, "exists", False):
                        return 1, 0
                    cur_map = self._parse_migration_journal(j_snap)
                    if not cur_map:
                        tx.delete(_jref)
                        return 1, 1
                    pruned: Dict[str, List[Tuple[str, str]]] = {}
                    changed = False
                    for sk, tgts in cur_map.items():
                        kept = [t for t in tgts if t not in _removed]
                        if len(kept) != len(tgts):
                            changed = True
                        if kept:
                            pruned[sk] = kept
                    if not changed:
                        return 1, 0
                    if pruned:
                        tx.set(_jref, self._serialize_migration_journal(pruned, now_ms), merge=False)
                    else:
                        tx.delete(_jref)
                    return 1, 1

                _jr, _jw = self._run_db_tx(db, fb_fs, _tx_prune_journal)
                with self._lock:
                    self._fs_reads += _jr
                    self._fs_writes += _jw
            else:
                j_snap = journal_ref.get()
                with self._lock:
                    self._fs_reads += 1
                if not getattr(j_snap, "exists", False):
                    return
                cur_map = self._parse_migration_journal(j_snap)
                if not cur_map:
                    journal_ref.delete()
                    with self._lock:
                        self._fs_writes += 1
                    return
                pruned = {}
                changed = False
                for sk, tgts in cur_map.items():
                    kept = [t for t in tgts if t not in removed_targets]
                    if len(kept) != len(tgts):
                        changed = True
                    if kept:
                        pruned[sk] = kept
                if changed:
                    if pruned:
                        journal_ref.set(self._serialize_migration_journal(pruned, now_ms), merge=False)
                    else:
                        journal_ref.delete()
                    with self._lock:
                        self._fs_writes += 1
        except Exception as j_exc:
            logger.warning(
                "Failed to prune migration journal for %s: %s",
                sid,
                type(j_exc).__name__,
            )

    def _rollback_orphaned_migration_docs(
        self,
        db: Any,
        fb_fs: Any,
        supports_tx: bool,
        sid: str,
        targets_by_src_key: Dict[str, List[Tuple[str, str]]],
        missing_src_keys: Iterable[str],
        expected_shard_pub_gen: int,
        *,
        changed_src_keys: Optional[Iterable[str]] = None,
        rollback_redirected: bool = False,
        mark_same_shard_pending: bool = False,
        now_ms: Optional[int] = None,
        chunk_size: int = 50,
    ) -> Tuple[int, Set[Tuple[str, str]]]:
        """Safely deletes untouched legacy-migration docs whose source inline entries disappeared, changed, or redirected."""
        total_deleted, deleted_targets, _aborted = self._rollback_orphaned_migration_docs_with_status(
            db,
            fb_fs,
            supports_tx,
            sid,
            targets_by_src_key,
            missing_src_keys,
            expected_shard_pub_gen,
            changed_src_keys=changed_src_keys,
            rollback_redirected=rollback_redirected,
            mark_same_shard_pending=mark_same_shard_pending,
            now_ms=now_ms,
            chunk_size=chunk_size,
        )
        return total_deleted, deleted_targets

    def _rollback_orphaned_migration_docs_with_status(
        self,
        db: Any,
        fb_fs: Any,
        supports_tx: bool,
        sid: str,
        targets_by_src_key: Dict[str, List[Tuple[str, str]]],
        missing_src_keys: Iterable[str],
        expected_shard_pub_gen: int,
        *,
        changed_src_keys: Optional[Iterable[str]] = None,
        rollback_redirected: bool = False,
        mark_same_shard_pending: bool = False,
        now_ms: Optional[int] = None,
        chunk_size: int = 50,
    ) -> Tuple[int, Set[Tuple[str, str]], bool]:
        """Safely deletes untouched legacy-migration docs and reports whether a shard-gen mismatch aborted rollback."""
        missing_set = {str(k) for k in missing_src_keys if k}
        changed_set = {str(k) for k in (changed_src_keys or ()) if k}
        candidates: List[Tuple[str, str, str]] = []
        seen: Set[Tuple[str, str, str]] = set()
        for sk in missing_set | changed_set:
            for ds, dc in targets_by_src_key.get(sk, ()):
                entry = (sk, ds, dc)
                if entry not in seen:
                    seen.add(entry)
                    candidates.append(entry)
        if not candidates:
            return 0, set(), False

        eff_now_ms = _utc_now_ms() if now_ms is None else now_ms
        max_redir_hops = 16

        def _is_redirected(
            sk_val: str,
            dc_val: str,
            rec_cid: str,
            rec_mk: str,
            redir_snaps: Dict[str, Any],
        ) -> bool:
            if sk_val and self._is_sk_redirected_from_snaps(
                sk_val, dc_val, redir_snaps, max_hops=max_redir_hops
            ):
                return True
            dc_tgt = self._redirect_snap_target(redir_snaps.get(_safe_doc_id(dc_val))) if dc_val else ""
            if dc_tgt and dc_tgt != dc_val:
                return True
            rec_cid_tgt = self._redirect_snap_target(redir_snaps.get(_safe_doc_id(rec_cid))) if rec_cid else ""
            if rec_cid_tgt and rec_cid_tgt != rec_cid:
                return True
            rec_mk_tgt = self._redirect_snap_target(redir_snaps.get(_safe_doc_id(rec_mk))) if rec_mk else ""
            if rec_mk and rec_mk_tgt and rec_mk_tgt not in (rec_mk, rec_cid):
                return True
            return False

        pub_meta_ref = self._global_meta_doc(db, "catalog_publish_state")
        manifest_ref = self._catalog_col(db).document(sid)
        total_deleted = 0
        deleted_targets: Set[Tuple[str, str]] = set()
        aborted_due_to_shard_gen = False

        for start in range(0, len(candidates), chunk_size):
            chunk = candidates[start : start + chunk_size]
            if supports_tx:
                def _tx_rollback(
                    tx: Any,
                    _chunk: List[Tuple[str, str, str]] = chunk,
                    _missing: Set[str] = missing_set,
                    _changed: Set[str] = changed_set,
                    _rollback_redir: bool = rollback_redirected,
                    _expected_gen: int = expected_shard_pub_gen,
                    _mark_same: bool = mark_same_shard_pending,
                    _now_ms: int = eff_now_ms,
                ) -> Tuple[int, int, Set[Tuple[str, str]], int, bool]:
                    # ALL _tx_get reads strictly precede ANY tx.delete / tx.set.
                    tx_pm_snap = self._tx_get(db, tx, pub_meta_ref)
                    tx_msnap = self._tx_get(db, tx, manifest_ref)
                    tx_items = [
                        (sk, ds, dc, self._catalog_record_doc(db, ds, dc))
                        for sk, ds, dc in _chunk
                    ]
                    tx_snaps = [self._tx_get(db, tx, dref) for _sk, _ds, _dc, dref in tx_items]
                    tx_reads = 2 + len(tx_items)

                    live_global_gen, live_shard_gens, _live_pool, live_pending_dest = (
                        self._parse_publish_meta(tx_pm_snap)
                    )
                    if live_shard_gens.get(sid, 0) != _expected_gen:
                        return 0, tx_reads, set(), 0, True

                    mdata = (
                        tx_msnap.to_dict()
                        if getattr(tx_msnap, "exists", False) and hasattr(tx_msnap, "to_dict")
                        else None
                    )
                    live_inline = (
                        mdata.get("records")
                        if isinstance(mdata, dict) and isinstance(mdata.get("records"), dict)
                        else {}
                    )

                    redir_snaps: Dict[str, Any] = {}
                    item_identities: Dict[Tuple[str, str, str], Tuple[str, str, str]] = {}
                    if _rollback_redir:
                        redir_check_keys: List[str] = []
                        seen_redir_dids: Set[str] = set()
                        sk_check_keys: List[str] = []
                        for (sk, ds, dc, _dref), dsnap in zip(tx_items, tx_snaps):
                            if not getattr(dsnap, "exists", False):
                                continue
                            existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                            meta = self._legacy_migration_meta_matches(existing_data, sid, sk)
                            if meta is None or not isinstance(existing_data, dict):
                                continue
                            in_live = sk in live_inline and isinstance(live_inline.get(sk), dict)
                            if sk in _missing and not in_live:
                                continue
                            if (
                                sk in _changed
                                and in_live
                                and self._canon_json(live_inline[sk]) != str(meta.get("sourceCanon") or "")
                            ):
                                continue
                            rec_cid = str(existing_data.get("canonicalId") or existing_data.get("mediaKey") or dc).strip()
                            rec_mk = str(existing_data.get("mediaKey") or "").strip()
                            item_identities[(sk, ds, dc)] = (dc, rec_cid, rec_mk)
                            if sk:
                                sk_check_keys.append(sk)
                            for ck in (sk, dc, rec_cid, rec_mk):
                                if ck:
                                    did = _safe_doc_id(ck)
                                    if did not in seen_redir_dids:
                                        seen_redir_dids.add(did)
                                        redir_check_keys.append(ck)
                        for ck in redir_check_keys:
                            rsnap = self._tx_get(db, tx, self._catalog_redirect_doc(db, ck))
                            tx_reads += 1
                            redir_snaps[_safe_doc_id(ck)] = rsnap
                        # Follow each sk's live redirect chain bounded to max_hops=16, strictly before any tx.delete.
                        for sk_start in dict.fromkeys(sk_check_keys):
                            cur = sk_start
                            visited_sk: Set[str] = {cur}
                            for _ in range(max_redir_hops):
                                did = _safe_doc_id(cur)
                                if did not in redir_snaps:
                                    rsnap = self._tx_get(db, tx, self._catalog_redirect_doc(db, cur))
                                    tx_reads += 1
                                    redir_snaps[did] = rsnap
                                nxt = self._redirect_snap_target(redir_snaps.get(did))
                                if not nxt or nxt == cur or nxt in visited_sk:
                                    break
                                visited_sk.add(nxt)
                                cur = nxt
                            else:
                                did = _safe_doc_id(cur)
                                if did not in redir_snaps:
                                    rsnap = self._tx_get(db, tx, self._catalog_redirect_doc(db, cur))
                                    tx_reads += 1
                                    redir_snaps[did] = rsnap

                    deleted = 0
                    del_tgts: Set[Tuple[str, str]] = set()
                    for (sk, ds, dc, dref), dsnap in zip(tx_items, tx_snaps):
                        if not getattr(dsnap, "exists", False):
                            continue
                        existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                        meta = self._legacy_migration_meta_matches(existing_data, sid, sk)
                        if meta is None:
                            continue
                        in_live = sk in live_inline and isinstance(live_inline.get(sk), dict)
                        should_delete = False
                        if sk in _missing and not in_live:
                            should_delete = True
                        elif sk in _changed and in_live:
                            if self._canon_json(live_inline[sk]) != str(meta.get("sourceCanon") or ""):
                                should_delete = True
                        if not should_delete and _rollback_redir:
                            dc_val, rec_cid, rec_mk = item_identities.get((sk, ds, dc), (dc, dc, ""))
                            if _is_redirected(sk, dc_val, rec_cid, rec_mk, redir_snaps):
                                should_delete = True
                        if should_delete:
                            tx.delete(dref)
                            deleted += 1
                            del_tgts.add((ds, dc))
                    pm_writes = 0
                    if del_tgts:
                        affected_sids = {ds for ds, _dc in del_tgts if ds != sid or _mark_same}
                        if affected_sids:
                            # Atomically mark affected shards pending in the same tx as tx.delete,
                            # preserving live_shard_gens[sid] so multi-chunk rollbacks don't abort themselves.
                            tx.set(
                                pub_meta_ref,
                                {
                                    "generation": live_global_gen + 1,
                                    "shardGenerations": dict(live_shard_gens),
                                    "servingPoolRebuildNeeded": True,
                                    "pendingDestManifestShards": sorted(live_pending_dest | affected_sids),
                                    "updatedAtMs": _now_ms,
                                },
                                merge=False,
                            )
                            pm_writes = 1
                    return deleted, tx_reads, del_tgts, pm_writes, False

                d_count, tx_r, d_tgts, pm_w, tx_aborted = self._run_db_tx(db, fb_fs, _tx_rollback)
                with self._lock:
                    self._fs_reads += tx_r
                    self._fs_writes += d_count + pm_w
                if tx_aborted:
                    aborted_due_to_shard_gen = True
                    break
                total_deleted += d_count
                deleted_targets.update(d_tgts)
            else:
                pm_snap = pub_meta_ref.get()
                msnap = manifest_ref.get()
                live_global_gen_ntx, live_shard_gens_ntx, _live_pool_ntx, live_pending_dest_ntx = (
                    self._parse_publish_meta(pm_snap)
                )
                if live_shard_gens_ntx.get(sid, 0) != expected_shard_pub_gen:
                    with self._lock:
                        self._fs_reads += 2
                    aborted_due_to_shard_gen = True
                    break
                mdata = (
                    msnap.to_dict()
                    if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict")
                    else None
                )
                live_inline = (
                    mdata.get("records")
                    if isinstance(mdata, dict) and isinstance(mdata.get("records"), dict)
                    else {}
                )
                tx_items = [
                    (sk, ds, dc, self._catalog_record_doc(db, ds, dc))
                    for sk, ds, dc in chunk
                ]
                cand_refs = [dref for _sk, _ds, _dc, dref in tx_items]
                cand_snaps = self._batch_get(db, cand_refs)
                snap_by_key: Dict[str, Any] = {}
                for cs in cand_snaps:
                    ckey = self._doc_ref_key(getattr(cs, "reference", None))
                    if ckey:
                        snap_by_key[ckey] = cs
                    elif getattr(cs, "id", None):
                        snap_by_key[str(cs.id).strip()] = cs
                redir_snaps_ntx: Dict[str, Any] = {}
                item_identities_ntx: Dict[Tuple[str, str, str], Tuple[str, str, str]] = {}
                redir_read_count = 0
                if rollback_redirected:
                    redir_check_keys_ntx: List[str] = []
                    seen_redir_dids_ntx: Set[str] = set()
                    sk_check_keys_ntx: List[str] = []
                    for sk, ds, dc, dref in tx_items:
                        dsnap = snap_by_key.get(self._doc_ref_key(dref))
                        if dsnap is None or not getattr(dsnap, "exists", False):
                            continue
                        existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                        meta = self._legacy_migration_meta_matches(existing_data, sid, sk)
                        if meta is None or not isinstance(existing_data, dict):
                            continue
                        in_live = sk in live_inline and isinstance(live_inline.get(sk), dict)
                        if sk in missing_set and not in_live:
                            continue
                        if (
                            sk in changed_set
                            and in_live
                            and self._canon_json(live_inline[sk]) != str(meta.get("sourceCanon") or "")
                        ):
                            continue
                        rec_cid = str(existing_data.get("canonicalId") or existing_data.get("mediaKey") or dc).strip()
                        rec_mk = str(existing_data.get("mediaKey") or "").strip()
                        item_identities_ntx[(sk, ds, dc)] = (dc, rec_cid, rec_mk)
                        if sk:
                            sk_check_keys_ntx.append(sk)
                        for ck in (sk, dc, rec_cid, rec_mk):
                            if ck:
                                did = _safe_doc_id(ck)
                                if did not in seen_redir_dids_ntx:
                                    seen_redir_dids_ntx.add(did)
                                    redir_check_keys_ntx.append(ck)
                    if redir_check_keys_ntx:
                        redir_refs_ntx: List[Any] = []
                        did_by_ref_key: Dict[str, str] = {}
                        for ck in redir_check_keys_ntx:
                            rref = self._catalog_redirect_doc(db, ck)
                            redir_refs_ntx.append(rref)
                            did_by_ref_key[self._doc_ref_key(rref)] = _safe_doc_id(ck)
                        raw_rsnaps = self._batch_get(db, redir_refs_ntx)
                        redir_read_count = len(redir_refs_ntx)
                        for rs in raw_rsnaps:
                            rkey = self._doc_ref_key(getattr(rs, "reference", None))
                            did = did_by_ref_key.get(rkey) or str(getattr(rs, "id", "") or "").strip()
                            if did:
                                redir_snaps_ntx[did] = rs
                    # Expand sk multi-hop chains bounded to max_hops=16 via doc-path-keyed _batch_get.
                    frontier_ntx: List[str] = list(dict.fromkeys(sk_check_keys_ntx))
                    seen_frontier_ntx: Set[str] = set()
                    for _ in range(max_redir_hops + 1):
                        next_batch: List[str] = []
                        seen_batch_dids: Set[str] = set()
                        for cur in frontier_ntx:
                            if not cur or cur in seen_frontier_ntx:
                                continue
                            seen_frontier_ntx.add(cur)
                            did = _safe_doc_id(cur)
                            if did not in redir_snaps_ntx and did not in seen_batch_dids:
                                seen_batch_dids.add(did)
                                next_batch.append(cur)
                        if next_batch:
                            r_refs_hop: List[Any] = []
                            r_did_by_key_hop: Dict[str, str] = {}
                            for ck in next_batch:
                                rref = self._catalog_redirect_doc(db, ck)
                                r_refs_hop.append(rref)
                                r_did_by_key_hop[self._doc_ref_key(rref)] = _safe_doc_id(ck)
                            raw_rs_hop = self._batch_get(db, r_refs_hop)
                            redir_read_count += len(r_refs_hop)
                            for rs in raw_rs_hop:
                                rkey = self._doc_ref_key(getattr(rs, "reference", None))
                                did = r_did_by_key_hop.get(rkey) or str(getattr(rs, "id", "") or "").strip()
                                if did:
                                    redir_snaps_ntx[did] = rs
                        next_frontier: List[str] = []
                        for cur in frontier_ntx:
                            nxt = self._redirect_snap_target(redir_snaps_ntx.get(_safe_doc_id(cur)))
                            if nxt and nxt != cur and nxt not in seen_frontier_ntx:
                                next_frontier.append(nxt)
                        if not next_frontier:
                            break
                        frontier_ntx = list(dict.fromkeys(next_frontier))
                del_refs: List[Any] = []
                chunk_del_tgts: Set[Tuple[str, str]] = set()
                for sk, ds, dc, dref in tx_items:
                    dkey = self._doc_ref_key(dref)
                    dsnap = snap_by_key.get(dkey)
                    if dsnap is None or not getattr(dsnap, "exists", False):
                        continue
                    existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                    meta = self._legacy_migration_meta_matches(existing_data, sid, sk)
                    if meta is None:
                        continue
                    in_live = sk in live_inline and isinstance(live_inline.get(sk), dict)
                    should_delete = False
                    if sk in missing_set and not in_live:
                        should_delete = True
                    elif sk in changed_set and in_live:
                        if self._canon_json(live_inline[sk]) != str(meta.get("sourceCanon") or ""):
                            should_delete = True
                    if not should_delete and rollback_redirected:
                        dc_val, rec_cid, rec_mk = item_identities_ntx.get((sk, ds, dc), (dc, dc, ""))
                        if _is_redirected(sk, dc_val, rec_cid, rec_mk, redir_snaps_ntx):
                            should_delete = True
                    if should_delete:
                        del_refs.append(dref)
                        chunk_del_tgts.add((ds, dc))
                with self._lock:
                    self._fs_reads += 2 + len(cand_refs) + redir_read_count
                affected_sids_ntx = {ds for ds, _dc in chunk_del_tgts if ds != sid or mark_same_shard_pending}
                if del_refs and affected_sids_ntx:
                    # Write-ahead: durably record affected destination shards strictly BEFORE deleting docs.
                    pub_meta_ref.set(
                        {
                            "generation": live_global_gen_ntx + 1,
                            "shardGenerations": dict(live_shard_gens_ntx),
                            "servingPoolRebuildNeeded": True,
                            "pendingDestManifestShards": sorted(live_pending_dest_ntx | affected_sids_ntx),
                            "updatedAtMs": eff_now_ms,
                        },
                        merge=False,
                    )
                    with self._lock:
                        self._fs_writes += 1
                d_count = self._batch_delete(db, del_refs)
                with self._lock:
                    self._fs_writes += d_count
                total_deleted += d_count
                deleted_targets.update(chunk_del_tgts)

        return total_deleted, deleted_targets, aborted_due_to_shard_gen

    @staticmethod
    def _redirect_snap_target(rsnap: Any) -> str:
        if not getattr(rsnap, "exists", False):
            return ""
        rdata = rsnap.to_dict() if hasattr(rsnap, "to_dict") else None
        if not isinstance(rdata, dict):
            return ""
        return str(rdata.get("redirectTo") or rdata.get("canonicalId") or "").strip()

    def _migrate_legacy_catalog_shards_serialized(
        self,
        *,
        max_shards: int = CATALOG_SHARD_COUNT,
        start_after_shard: Optional[str] = None,
        rebuild_serving_pool: bool = False,
    ) -> Dict[str, Any]:
        db = self._require_db()
        if db is None:
            return {
                "migratedShards": 0,
                "migratedRecords": 0,
                "perRecordStorageActive": True,
                "unresolvedShards": [],
                "servingPoolUpdated": False,
                "servingPoolRebuildFailed": False,
                "nextCursor": None,
                "hasMore": False,
                "retryable": False,
            }

        sample_doc = self._catalog_col(db).document("shard_00")
        if not hasattr(sample_doc, "collection"):
            return {
                "migratedShards": 0,
                "migratedRecords": 0,
                "perRecordStorageActive": False,
                "unresolvedShards": [],
                "servingPoolUpdated": False,
                "servingPoolRebuildFailed": False,
                "nextCursor": None,
                "hasMore": False,
                "retryable": False,
            }

        fb_fs = _get_fb_firestore()
        supports_tx = (
            hasattr(db, "transaction")
            and (hasattr(db, "sql_transaction") or (fb_fs is not None and hasattr(fb_fs, "transactional")))
        )

        valid_sids = [f"shard_{i:02d}" for i in range(CATALOG_SHARD_COUNT)]
        valid_sids_set = set(valid_sids)
        start_idx = 0
        if start_after_shard is not None:
            clean_cursor = str(start_after_shard).strip()
            if clean_cursor in valid_sids:
                start_idx = valid_sids.index(clean_cursor) + 1

        requested_sids = valid_sids[start_idx:]
        refs = [self._catalog_col(db).document(s) for s in requested_sids]
        snap_by_sid: Dict[str, Any] = {}
        ordered_snaps: List[Tuple[str, Any]] = []
        if refs:
            snaps = self._batch_get(db, refs)
            with self._lock:
                self._fs_reads += len(refs)

            for s in snaps:
                sref = getattr(s, "reference", None)
                sraw = s.to_dict() if getattr(s, "exists", False) and hasattr(s, "to_dict") else None
                ssid = str(
                    getattr(sref, "id", "")
                    or getattr(s, "id", "")
                    or (sraw.get("shardId") if isinstance(sraw, dict) else "")
                    or ""
                ).strip()
                if ssid:
                    snap_by_sid[ssid] = s
            ordered_snaps = [
                (s_id, snap_by_sid[s_id]) for s_id in requested_sids if s_id in snap_by_sid
            ]

        redir_meta_ref = self._catalog_redirect_meta_doc(db)
        pub_meta_ref = self._global_meta_doc(db, "catalog_publish_state")
        max_shard_attempts = 5
        max_manifest_attempts = 3
        tx_chunk_size = 50
        max_inline_exhaust_rollback = 100

        migrated_shards = 0
        processed_shards = 0
        migrated_records = 0
        unresolved_shards: Set[str] = set()
        unresolved_dest_shards: Set[str] = set()
        unresolved_journal_shards: Set[str] = set()
        finalized_src_shards: Set[str] = set()
        dest_only_shards: Set[str] = set()
        any_manifest_written = False
        last_examined_sid: Optional[str] = None
        more_remaining = False
        now_ms = _utc_now_ms()

        def _snap_needs_migration(s: Any) -> bool:
            if not getattr(s, "exists", False):
                return False
            sraw = s.to_dict() if hasattr(s, "to_dict") else None
            if not isinstance(sraw, dict):
                return False
            sinline = sraw.get("records") if isinstance(sraw.get("records"), dict) else {}
            return bool(sinline) or not bool(sraw.get("migratedToPerRecordDocs"))

        # Batch-read all migration journal docs in a single _batch_get call.
        journal_refs = [self._global_meta_doc(db, f"catalog_migration_journal_{s}") for s in valid_sids]
        journal_snaps = self._batch_get(db, journal_refs)
        with self._lock:
            self._fs_reads += len(journal_refs)
        journals_by_sid: Dict[str, Dict[str, List[Tuple[str, str]]]] = {}
        j_sid_by_ref_key: Dict[str, str] = {}
        for s, jref in zip(valid_sids, journal_refs):
            j_sid_by_ref_key[self._doc_ref_key(jref)] = s
            j_sid_by_ref_key[str(getattr(jref, "id", "") or "")] = s
        for jsnap in journal_snaps:
            jref = getattr(jsnap, "reference", None)
            jkey = self._doc_ref_key(jref)
            jid = str(getattr(jref, "id", "") or getattr(jsnap, "id", "") or "").strip()
            jsid = j_sid_by_ref_key.get(jkey) or j_sid_by_ref_key.get(jid) or ""
            if not jsid and jid.startswith("catalog_migration_journal_"):
                jsid = jid[len("catalog_migration_journal_") :]
            if jsid in valid_sids_set:
                parsed_j = self._parse_migration_journal(jsnap)
                if parsed_j:
                    journals_by_sid[jsid] = parsed_j

        # Recover orphaned migration journals even when source manifest is deleted or already
        # migrated, outside max_shards and start_after_shard pagination.
        for jsid in valid_sids:
            j_targets = journals_by_sid.get(jsid)
            if not j_targets:
                continue
            jsnap = snap_by_sid.get(jsid)
            j_manifest_ref = self._catalog_col(db).document(jsid)
            if jsnap is None:
                jsnap = j_manifest_ref.get()
                with self._lock:
                    self._fs_reads += 1
                snap_by_sid[jsid] = jsnap
            if _snap_needs_migration(jsnap):
                continue
            j_journal_ref = self._global_meta_doc(db, f"catalog_migration_journal_{jsid}")
            j_committed_set = self._parse_committed_migration_targets(
                jsnap.to_dict() if getattr(jsnap, "exists", False) and hasattr(jsnap, "to_dict") else None
            )
            j_working_targets: Dict[str, List[Tuple[str, str]]] = {}
            for sk, tgts in j_targets.items():
                uncommitted = [t for t in tgts if t not in j_committed_set]
                if uncommitted:
                    j_working_targets[sk] = uncommitted
            j_recovered = False
            for _j_attempt in range(max_manifest_attempts):
                if j_working_targets:
                    tracked_keys = list(j_working_targets.keys())
                    _j_pg, _j_psgs = self._read_catalog_publish_state(db)
                    _j_del_n, j_del_tgts, j_aborted = self._rollback_orphaned_migration_docs_with_status(
                        db,
                        fb_fs,
                        supports_tx,
                        jsid,
                        j_working_targets,
                        tracked_keys,
                        _j_psgs.get(jsid, 0),
                        changed_src_keys=tracked_keys,
                        rollback_redirected=True,
                        mark_same_shard_pending=bool(getattr(jsnap, "exists", False)),
                        now_ms=now_ms,
                        chunk_size=tx_chunk_size,
                    )
                else:
                    j_del_tgts = set()
                    j_aborted = False
                for ds_rb, _dc_rb in j_del_tgts:
                    if ds_rb != jsid or getattr(jsnap, "exists", False):
                        dest_only_shards.add(ds_rb)
                if j_del_tgts:
                    for sk_w in list(j_working_targets.keys()):
                        kept_w = [t for t in j_working_targets[sk_w] if t not in j_del_tgts]
                        if kept_w:
                            j_working_targets[sk_w] = kept_w
                        else:
                            j_working_targets.pop(sk_w, None)
                if j_aborted:
                    if j_del_tgts:
                        self._prune_migration_journal(db, fb_fs, supports_tx, jsid, j_del_tgts, now_ms)
                    j_live_snap = j_manifest_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    jsnap = j_live_snap
                    if _snap_needs_migration(jsnap):
                        journals_by_sid[jsid] = j_working_targets
                        snap_by_sid[jsid] = jsnap
                        j_recovered = True
                        break
                    continue
                if supports_tx:
                    def _tx_finalize_orphan_journal(
                        tx: Any,
                        _mref: Any = j_manifest_ref,
                        _jref: Any = j_journal_ref,
                        _removed: Set[Tuple[str, str]] = j_del_tgts,
                    ) -> Tuple[str, int, int]:
                        tx_ms = self._tx_get(db, tx, _mref)
                        tx_js = self._tx_get(db, tx, _jref)
                        tx_r = 2
                        if not getattr(tx_js, "exists", False):
                            return "done", tx_r, 0
                        if _snap_needs_migration(tx_ms):
                            if not _removed:
                                return "repopulated", tx_r, 0
                            cur_jm = self._parse_migration_journal(tx_js)
                            pruned_jm: Dict[str, List[Tuple[str, str]]] = {}
                            changed_jm = False
                            for sk_j, tgts_j in cur_jm.items():
                                kept_j = [t for t in tgts_j if t not in _removed]
                                if len(kept_j) != len(tgts_j):
                                    changed_jm = True
                                if kept_j:
                                    pruned_jm[sk_j] = kept_j
                            if not changed_jm:
                                return "repopulated", tx_r, 0
                            if pruned_jm:
                                tx.set(_jref, self._serialize_migration_journal(pruned_jm, now_ms), merge=False)
                            else:
                                tx.delete(_jref)
                            return "repopulated", tx_r, 1
                        tx.delete(_jref)
                        return "deleted", tx_r, 1

                    j_fin_status, j_tx_r, j_tx_w = self._run_db_tx(db, fb_fs, _tx_finalize_orphan_journal)
                    with self._lock:
                        self._fs_reads += j_tx_r
                        self._fs_writes += j_tx_w
                    if j_fin_status == "repopulated":
                        journals_by_sid[jsid] = j_working_targets
                    else:
                        journals_by_sid.pop(jsid, None)
                    j_recovered = True
                    break
                else:
                    j_live_snap_ntx = j_manifest_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    if _snap_needs_migration(j_live_snap_ntx):
                        if j_del_tgts:
                            self._prune_migration_journal(db, fb_fs, False, jsid, j_del_tgts, now_ms)
                        journals_by_sid[jsid] = j_working_targets
                        j_recovered = True
                        break
                    j_j_snap_ntx = j_journal_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    if getattr(j_j_snap_ntx, "exists", False):
                        j_journal_ref.delete()
                        with self._lock:
                            self._fs_writes += 1
                    journals_by_sid.pop(jsid, None)
                    j_recovered = True
                    break
            if not j_recovered:
                unresolved_shards.add(jsid)
                unresolved_journal_shards.add(jsid)

        def _record_targets(
            store: Dict[str, List[Tuple[str, str]]],
            updates: Dict[str, List[Tuple[str, str]]],
        ) -> None:
            for sk, tgts in updates.items():
                bucket = store.setdefault(sk, [])
                seen_b = set(bucket)
                for t in tgts:
                    if t not in seen_b:
                        bucket.append(t)
                        seen_b.add(t)

        def _stream_shard_durable_state(
            tsid: str,
        ) -> Tuple[Dict[str, CatalogRecordV3], Set[str], Set[str], Dict[str, str]]:
            sub_records: Dict[str, CatalogRecordV3] = {}
            sub_cids: Set[str] = set()
            sub_media_keys: Set[str] = set()
            sub_cid_by_doc_id: Dict[str, str] = {}
            sub_col = self._catalog_records_col(db, tsid)
            if hasattr(sub_col, "stream"):
                rec_snaps = list(sub_col.stream())
                with self._lock:
                    self._fs_reads += len(rec_snaps)
                for rsnap in rec_snaps:
                    rref = getattr(rsnap, "reference", None)
                    rsnap_id = str(getattr(rref, "id", "") or getattr(rsnap, "id", "") or "").strip()
                    if rsnap_id:
                        sub_cids.add(rsnap_id)
                    rdata = rsnap.to_dict() if hasattr(rsnap, "to_dict") else None
                    if isinstance(rdata, dict):
                        try:
                            rec_obj = CatalogRecordV3.model_validate(rdata)
                        except Exception as rec_exc:
                            logger.warning(
                                "Skipping corrupt durable catalog record in %s: %s",
                                tsid,
                                type(rec_exc).__name__,
                            )
                            continue
                        cid_val = (rec_obj.canonicalId or rec_obj.mediaKey or rsnap_id).strip()
                        if cid_val:
                            sub_records[cid_val] = rec_obj
                            sub_cids.add(cid_val)
                            if rsnap_id:
                                sub_cid_by_doc_id[rsnap_id] = cid_val
                            sub_cid_by_doc_id[_safe_doc_id(cid_val)] = cid_val
                            if rec_obj.canonicalId and rec_obj.canonicalId.strip():
                                sub_cids.add(rec_obj.canonicalId.strip())
                            if rec_obj.mediaKey and rec_obj.mediaKey.strip():
                                sub_media_keys.add(rec_obj.mediaKey.strip())
            return sub_records, sub_cids, sub_media_keys, sub_cid_by_doc_id

        for snap_idx, (sid, snap) in enumerate(ordered_snaps):
            if processed_shards >= max_shards:
                more_remaining = any(_snap_needs_migration(rem_s) for _rem_sid, rem_s in ordered_snaps[snap_idx:])
                break
            if not _snap_needs_migration(snap):
                continue
            raw_initial = snap.to_dict() if hasattr(snap, "to_dict") else None
            if not isinstance(raw_initial, dict):
                continue
            last_examined_sid = sid
            manifest_ref = self._catalog_col(db).document(sid)
            journal_ref = self._global_meta_doc(db, f"catalog_migration_journal_{sid}")
            persisted_journal = journals_by_sid.get(sid, {})
            committed_on_manifest = self._parse_committed_migration_targets(raw_initial)
            if persisted_journal and committed_on_manifest:
                filtered_journal: Dict[str, List[Tuple[str, str]]] = {}
                pruned_committed: Set[Tuple[str, str]] = set()
                for sk_j, tgts_j in persisted_journal.items():
                    kept_j = [t for t in tgts_j if t not in committed_on_manifest]
                    for t in tgts_j:
                        if t in committed_on_manifest:
                            pruned_committed.add(t)
                    if kept_j:
                        filtered_journal[sk_j] = kept_j
                persisted_journal = filtered_journal
                if pruned_committed:
                    self._prune_migration_journal(db, fb_fs, supports_tx, sid, pruned_committed, now_ms)
            hydrated_from_journal = bool(persisted_journal)

            # Track all created/touched migration targets across chunks & attempts of sid so
            # concurrent updates/deletions can safely upgrade or roll back untouched migration docs.
            shard_created_targets_by_src_key: Dict[str, List[Tuple[str, str]]] = (
                self._merge_journal_targets({}, persisted_journal) if hydrated_from_journal else {}
            )
            shard_newly_created_targets: Set[Tuple[str, str]] = set()
            shard_created_total = 0
            shard_finalized = False
            shard_made_progress = False
            shard_exhausted_unresolved = False

            def _account_rolled_back(
                rolled_back: Set[Tuple[str, str]],
                _newly: Set[Tuple[str, str]] = shard_newly_created_targets,
                _by_src: Dict[str, List[Tuple[str, str]]] = shard_created_targets_by_src_key,
                _sid: str = sid,
            ) -> None:
                nonlocal migrated_records, shard_created_total
                for t in rolled_back:
                    ds_rb, _dc_rb = t
                    if ds_rb != _sid:
                        dest_only_shards.add(ds_rb)
                    if t in _newly:
                        _newly.discard(t)
                        if shard_created_total > 0:
                            shard_created_total -= 1
                        if migrated_records > 0:
                            migrated_records -= 1
                if rolled_back:
                    for sk in list(_by_src.keys()):
                        kept = [t for t in _by_src[sk] if t not in rolled_back]
                        if kept:
                            _by_src[sk] = kept
                        else:
                            _by_src.pop(sk, None)

            for attempt in range(max_shard_attempts):
                if attempt == 0:
                    raw = raw_initial
                else:
                    fresh_snap = manifest_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    if not getattr(fresh_snap, "exists", False):
                        if shard_created_targets_by_src_key:
                            _pg, _psgs = self._read_catalog_publish_state(db)
                            _del_n, _del_tgts = self._rollback_orphaned_migration_docs(
                                db,
                                fb_fs,
                                supports_tx,
                                sid,
                                shard_created_targets_by_src_key,
                                list(shard_created_targets_by_src_key.keys()),
                                _psgs.get(sid, 0),
                                chunk_size=tx_chunk_size,
                            )
                            _account_rolled_back(_del_tgts)
                            if _del_tgts:
                                self._prune_migration_journal(db, fb_fs, supports_tx, sid, _del_tgts, now_ms)
                        shard_finalized = True
                        break
                    raw_fresh = fresh_snap.to_dict() if hasattr(fresh_snap, "to_dict") else None
                    if not isinstance(raw_fresh, dict):
                        shard_finalized = True
                        break
                    raw = raw_fresh

                inline_records = raw.get("records") if isinstance(raw.get("records"), dict) else {}

                # On retry attempts OR after hydrating targets from a crashed/exhausted run's durable
                # journal, reconcile ALL tracked targets against live inline entries (missing/changed)
                # and live redirects BEFORE resolving redirects or finalizing.
                if (attempt > 0 or hydrated_from_journal) and shard_created_targets_by_src_key:
                    tracked_keys = list(shard_created_targets_by_src_key.keys())
                    _pg, _psgs = self._read_catalog_publish_state(db)
                    _del_n, _del_tgts = self._rollback_orphaned_migration_docs(
                        db,
                        fb_fs,
                        supports_tx,
                        sid,
                        shard_created_targets_by_src_key,
                        tracked_keys,
                        _psgs.get(sid, 0),
                        changed_src_keys=tracked_keys,
                        rollback_redirected=True,
                        chunk_size=tx_chunk_size,
                    )
                    _account_rolled_back(_del_tgts)
                    if _del_tgts:
                        self._prune_migration_journal(db, fb_fs, supports_tx, sid, _del_tgts, now_ms)
                    if attempt == 0:
                        hydrated_from_journal = False

                if not inline_records and raw.get("migratedToPerRecordDocs"):
                    shard_finalized = True
                    break

                snapshot_inline_canon: Dict[str, str] = {
                    ik: self._canon_json(iv) for ik, iv in inline_records.items()
                }
                attempt_targets_by_src_key: Dict[str, List[Tuple[str, str]]] = {}

                # Capture redirectGeneration BEFORE resolving redirect chains for this shard.
                rm_snap = redir_meta_ref.get()
                with self._lock:
                    self._fs_reads += 1
                start_redirect_gen = self._parse_redirect_generation(rm_snap)

                shard_obj = CatalogShardV3.model_validate(raw)
                cand_keys = self._collect_inline_redirect_keys(shard_obj.records)
                _redir_map, resolved_targets, unresolved_keys, redir_reads = self._resolve_catalog_redirect_chains(
                    db, cand_keys, max_hops=16
                )
                with self._lock:
                    self._fs_reads += redir_reads

                direct_candidates: List[Tuple[str, str, str, CatalogRecordV3]] = []
                alias_rescues: List[Tuple[str, str, str, CatalogRecordV3]] = []
                direct_write_targets: Set[Tuple[str, str]] = set()
                retained_inline: Dict[str, Dict[str, Any]] = {}

                for cid, rec in shard_obj.records.items():
                    rec_cid = (rec.canonicalId or rec.mediaKey or cid).strip()
                    rec_mk = (rec.mediaKey or "").strip()
                    idents = [x for x in (cid, rec_cid, rec_mk) if x]
                    if any(x in unresolved_keys for x in idents):
                        raw_entry = inline_records.get(cid)
                        retained_inline[cid] = (
                            dict(raw_entry) if isinstance(raw_entry, dict) else rec.model_dump(mode="json")
                        )
                        continue
                    rec_cid_tgt = resolved_targets.get(rec_cid, rec_cid)
                    rec_mk_tgt = resolved_targets.get(rec_mk, rec_mk) if rec_mk else ""
                    if rec_cid_tgt and rec_cid_tgt != rec_cid:
                        continue
                    if rec_mk and rec_mk_tgt and rec_mk_tgt != rec_mk and rec_mk_tgt != rec_cid:
                        continue
                    key_target = resolved_targets.get(cid, cid)
                    if key_target and key_target != cid:
                        if key_target != rec_cid:
                            continue
                        dest_sid = _shard_id_for_media_key(key_target)
                        alias_rescues.append((cid, dest_sid, key_target, rec))
                        continue
                    direct_candidates.append((cid, sid, cid, rec))
                    direct_write_targets.add((sid, cid))

                write_candidates: List[Tuple[str, str, str, CatalogRecordV3]] = []
                seen_targets: Set[Tuple[str, str]] = set()
                for src_key, dest_sid, dest_cid, rec in direct_candidates:
                    tkey = (dest_sid, dest_cid)
                    if tkey in seen_targets:
                        continue
                    seen_targets.add(tkey)
                    write_candidates.append((src_key, dest_sid, dest_cid, rec))
                for src_key, dest_sid, dest_cid, rec in alias_rescues:
                    tkey = (dest_sid, dest_cid)
                    if tkey in direct_write_targets or tkey in seen_targets:
                        continue
                    seen_targets.add(tkey)
                    write_candidates.append((src_key, dest_sid, dest_cid, rec))

                # Transactional create-if-absent: never overwrite a pre-existing or authoritatively
                # updated durable document, never resurrect deleted inline entries, and abort with
                # zero writes on concurrent redirectGeneration bump, live redirect, or inline change.
                redirect_aborted = False
                inline_aborted = False
                if write_candidates:
                    if supports_tx:
                        for start in range(0, len(write_candidates), tx_chunk_size):
                            chunk = write_candidates[start : start + tx_chunk_size]

                            def _tx_create_if_absent(
                                tx: Any,
                                _chunk: List[Tuple[str, str, str, CatalogRecordV3]] = chunk,
                                _start_redir_gen: int = start_redirect_gen,
                                _snap_canon: Dict[str, str] = snapshot_inline_canon,
                                _sid: str = sid,
                                _jref: Any = journal_ref,
                            ) -> Tuple[str, int, int, int, Set[Tuple[str, str]], Dict[str, List[Tuple[str, str]]]]:
                                # ALL _tx_get reads strictly precede ANY tx.set.
                                tx_rm_snap = self._tx_get(db, tx, redir_meta_ref)
                                tx_reads = 1
                                if self._parse_redirect_generation(tx_rm_snap) != _start_redir_gen:
                                    return "redirect_gen_mismatch", 0, tx_reads, 0, set(), {}

                                tx_msnap = self._tx_get(db, tx, manifest_ref)
                                tx_reads += 1
                                tx_mdata = (
                                    tx_msnap.to_dict()
                                    if getattr(tx_msnap, "exists", False) and hasattr(tx_msnap, "to_dict")
                                    else None
                                )
                                live_inline = (
                                    tx_mdata.get("records")
                                    if isinstance(tx_mdata, dict) and isinstance(tx_mdata.get("records"), dict)
                                    else {}
                                )
                                for src_key, _ds, _dc, _r in _chunk:
                                    live_val = live_inline.get(src_key)
                                    if (
                                        src_key not in live_inline
                                        or not isinstance(live_val, dict)
                                        or self._canon_json(live_val) != _snap_canon.get(src_key)
                                    ):
                                        return "inline_changed", 0, tx_reads, 0, set(), {}

                                tx_items = [
                                    (sk, ds, dc, r, self._catalog_record_doc(db, ds, dc))
                                    for sk, ds, dc, r in _chunk
                                ]
                                redir_check_keys: List[str] = []
                                seen_redir_doc_ids: Set[str] = set()
                                item_identities: List[Tuple[str, str, str]] = []
                                for _sk, _ds, dc, rec, _dref in tx_items:
                                    rec_cid = (rec.canonicalId or rec.mediaKey or dc).strip()
                                    rec_mk = (rec.mediaKey or "").strip()
                                    item_identities.append((dc, rec_cid, rec_mk))
                                    for ck in (dc, rec_cid, rec_mk):
                                        if ck:
                                            did = _safe_doc_id(ck)
                                            if did not in seen_redir_doc_ids:
                                                seen_redir_doc_ids.add(did)
                                                redir_check_keys.append(ck)

                                redir_snaps: Dict[str, Any] = {}
                                for ck in redir_check_keys:
                                    rsnap = self._tx_get(db, tx, self._catalog_redirect_doc(db, ck))
                                    tx_reads += 1
                                    redir_snaps[_safe_doc_id(ck)] = rsnap

                                tx_snaps = [self._tx_get(db, tx, dref) for _sk, _ds, _dc, _r, dref in tx_items]
                                tx_reads += len(tx_items)
                                tx_journal_snap = self._tx_get(db, tx, _jref)
                                tx_reads += 1

                                for dc, rec_cid, rec_mk in item_identities:
                                    dc_tgt = self._redirect_snap_target(redir_snaps.get(_safe_doc_id(dc))) if dc else ""
                                    if dc_tgt and dc_tgt != dc:
                                        return "redirect_gen_mismatch", 0, tx_reads, 0, set(), {}
                                    rec_cid_tgt = (
                                        self._redirect_snap_target(redir_snaps.get(_safe_doc_id(rec_cid)))
                                        if rec_cid
                                        else ""
                                    )
                                    if rec_cid_tgt and rec_cid_tgt != rec_cid:
                                        return "redirect_gen_mismatch", 0, tx_reads, 0, set(), {}
                                    rec_mk_tgt = (
                                        self._redirect_snap_target(redir_snaps.get(_safe_doc_id(rec_mk)))
                                        if rec_mk
                                        else ""
                                    )
                                    if rec_mk and rec_mk_tgt and rec_mk_tgt not in (rec_mk, rec_cid):
                                        return "redirect_gen_mismatch", 0, tx_reads, 0, set(), {}

                                tx_writes = 0
                                created = 0
                                created_targets: Set[Tuple[str, str]] = set()
                                touched_by_src: Dict[str, List[Tuple[str, str]]] = {}
                                for (src_key, ds, dc, rec, dref), dsnap in zip(tx_items, tx_snaps):
                                    src_canon = _snap_canon[src_key]
                                    payload = rec.model_dump(mode="json")
                                    payload_canon = self._canon_json(payload)
                                    payload["_legacyMigrationMeta"] = {
                                        "sourceShard": _sid,
                                        "sourceKey": src_key,
                                        "sourceCanon": src_canon,
                                        "payloadCanon": payload_canon,
                                    }
                                    if getattr(dsnap, "exists", False):
                                        existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                                        meta = self._legacy_migration_meta_matches(existing_data, _sid, src_key)
                                        if meta is not None:
                                            touched_by_src.setdefault(src_key, []).append((ds, dc))
                                            if str(meta.get("sourceCanon") or "") != src_canon:
                                                tx.set(dref, payload, merge=False)
                                                tx_writes += 1
                                        continue
                                    tx.set(dref, payload, merge=False)
                                    tx_writes += 1
                                    created += 1
                                    created_targets.add((ds, dc))
                                    touched_by_src.setdefault(src_key, []).append((ds, dc))
                                if touched_by_src:
                                    existing_journal = self._parse_migration_journal(tx_journal_snap)
                                    merged_journal = self._merge_journal_targets(existing_journal, touched_by_src)
                                    if merged_journal != existing_journal:
                                        tx.set(
                                            _jref,
                                            self._serialize_migration_journal(merged_journal, now_ms),
                                            merge=False,
                                        )
                                        tx_writes += 1
                                return "ok", created, tx_reads, tx_writes, created_targets, touched_by_src

                            status, c_count, tx_r, tx_w, c_tgts, touched_map = self._run_db_tx(
                                db, fb_fs, _tx_create_if_absent
                            )
                            with self._lock:
                                self._fs_reads += tx_r
                                self._fs_writes += tx_w
                            if status == "redirect_gen_mismatch":
                                redirect_aborted = True
                                break
                            if status == "inline_changed":
                                inline_aborted = True
                                break
                            if touched_map:
                                _record_targets(attempt_targets_by_src_key, touched_map)
                                _record_targets(shard_created_targets_by_src_key, touched_map)
                                for tgts in touched_map.values():
                                    for ds_rec, _dc_rec in tgts:
                                        if ds_rec != sid:
                                            dest_only_shards.add(ds_rec)
                            shard_newly_created_targets.update(c_tgts)
                            shard_created_total += c_count
                            migrated_records += c_count
                    else:
                        msnap_ntx = manifest_ref.get()
                        with self._lock:
                            self._fs_reads += 1
                        mdata_ntx = (
                            msnap_ntx.to_dict()
                            if getattr(msnap_ntx, "exists", False) and hasattr(msnap_ntx, "to_dict")
                            else None
                        )
                        live_inline_ntx = (
                            mdata_ntx.get("records")
                            if isinstance(mdata_ntx, dict) and isinstance(mdata_ntx.get("records"), dict)
                            else {}
                        )
                        for src_key, _ds, _dc, _r in write_candidates:
                            live_val = live_inline_ntx.get(src_key)
                            if (
                                src_key not in live_inline_ntx
                                or not isinstance(live_val, dict)
                                or self._canon_json(live_val) != snapshot_inline_canon.get(src_key)
                            ):
                                inline_aborted = True
                                break
                        if not inline_aborted:
                            cand_items_ntx = [
                                (sk, ds, dc, rec, self._catalog_record_doc(db, ds, dc))
                                for sk, ds, dc, rec in write_candidates
                            ]
                            cand_refs = [dref for _sk, _ds, _dc, _r, dref in cand_items_ntx]
                            cand_snaps = self._batch_get(db, cand_refs)
                            cand_snap_by_key: Dict[str, Any] = {}
                            for cs in cand_snaps:
                                ckey = self._doc_ref_key(getattr(cs, "reference", None))
                                if ckey:
                                    cand_snap_by_key[ckey] = cs
                                elif getattr(cs, "id", None):
                                    cand_snap_by_key[str(cs.id).strip()] = cs
                            writes_ntx: List[Tuple[Any, Dict[str, Any], bool]] = []
                            touched_ntx: Dict[str, List[Tuple[str, str]]] = {}
                            created_ntx: Set[Tuple[str, str]] = set()
                            for src_key, ds, dc, rec, dref in cand_items_ntx:
                                dsnap = cand_snap_by_key.get(self._doc_ref_key(dref))
                                src_canon = snapshot_inline_canon[src_key]
                                payload = rec.model_dump(mode="json")
                                payload_canon = self._canon_json(payload)
                                payload["_legacyMigrationMeta"] = {
                                    "sourceShard": sid,
                                    "sourceKey": src_key,
                                    "sourceCanon": src_canon,
                                    "payloadCanon": payload_canon,
                                }
                                if dsnap is not None and getattr(dsnap, "exists", False):
                                    existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                                    meta = self._legacy_migration_meta_matches(existing_data, sid, src_key)
                                    if meta is not None:
                                        touched_ntx.setdefault(src_key, []).append((ds, dc))
                                        if str(meta.get("sourceCanon") or "") != src_canon:
                                            writes_ntx.append((dref, payload, False))
                                    continue
                                writes_ntx.append((dref, payload, False))
                                created_ntx.add((ds, dc))
                                touched_ntx.setdefault(src_key, []).append((ds, dc))
                                shard_created_total += 1
                                migrated_records += 1
                                if ds != sid:
                                    dest_only_shards.add(ds)
                            if touched_ntx:
                                existing_j_ntx = self._read_migration_journal(db, sid)
                                merged_j_ntx = self._merge_journal_targets(existing_j_ntx, touched_ntx)
                                if merged_j_ntx != existing_j_ntx:
                                    journal_ref.set(
                                        self._serialize_migration_journal(merged_j_ntx, now_ms),
                                        merge=False,
                                    )
                                    with self._lock:
                                        self._fs_writes += 1
                            wcount = self._batch_set(db, writes_ntx)
                            if touched_ntx:
                                _record_targets(attempt_targets_by_src_key, touched_ntx)
                                _record_targets(shard_created_targets_by_src_key, touched_ntx)
                                for tgts in touched_ntx.values():
                                    for ds_rec, _dc_rec in tgts:
                                        if ds_rec != sid:
                                            dest_only_shards.add(ds_rec)
                            shard_newly_created_targets.update(created_ntx)
                            with self._lock:
                                self._fs_reads += len(cand_refs)
                                self._fs_writes += wcount

                if redirect_aborted or inline_aborted:
                    if attempt == max_shard_attempts - 1:
                        if shard_created_targets_by_src_key:
                            tracked_keys = list(shard_created_targets_by_src_key.keys())
                            _pg, _psgs = self._read_catalog_publish_state(db)
                            _del_n, _del_tgts = self._rollback_orphaned_migration_docs(
                                db,
                                fb_fs,
                                supports_tx,
                                sid,
                                shard_created_targets_by_src_key,
                                tracked_keys,
                                _psgs.get(sid, 0),
                                changed_src_keys=tracked_keys,
                                rollback_redirected=redirect_aborted,
                                chunk_size=tx_chunk_size,
                            )
                            _account_rolled_back(_del_tgts)
                            if _del_tgts:
                                self._prune_migration_journal(db, fb_fs, supports_tx, sid, _del_tgts, now_ms)
                        shard_exhausted_unresolved = True
                    continue

                removed_inline_count = len(set(inline_records.keys()) - set(retained_inline.keys()))
                needs_flag_flip = bool(raw.get("migratedToPerRecordDocs")) != (len(retained_inline) == 0)
                has_progress = (
                    shard_created_total > 0
                    or removed_inline_count > 0
                    or needs_flag_flip
                )
                if not has_progress:
                    # Zero progress: every remaining inline entry is unresolved/blocked.
                    # Do NOT consume a max_shards slot or write an unchanged manifest.
                    unresolved_shards.add(sid)
                    break

                # Capture BOTH redirectGeneration AND publish state BEFORE streaming durable records.
                manifest_rm_snap = redir_meta_ref.get()
                with self._lock:
                    self._fs_reads += 1
                manifest_start_redirect_gen = self._parse_redirect_generation(manifest_rm_snap)
                manifest_start_global_pub_gen, manifest_start_shard_pub_gens = self._read_catalog_publish_state(db)
                manifest_start_shard_gen = manifest_start_shard_pub_gens.get(sid, 0)
                manifest_start_doc_pub_gen = int(raw.get("publishGeneration") or 0) if isinstance(raw, dict) else 0
                manifest_baseline_gen = max(manifest_start_shard_gen, manifest_start_doc_pub_gen)

                sub_records, sub_cids, sub_media_keys, sub_cid_by_doc_id = _stream_shard_durable_state(sid)
                base_shard = CatalogShardV3(
                    shardId=sid,
                    records=sub_records,
                    recordCount=len(sub_records),
                    canonicalIds=list(sub_records.keys()),
                    updatedAtMs=now_ms,
                )
                manifest_dict = self._shard_manifest_dict(base_shard)
                can_retry_inline = attempt < max_shard_attempts - 1

                def _assemble_src_manifest(
                    sdata: Any,
                    rolled_back_local_cids: Set[str],
                    *,
                    new_shard_gen: Optional[int],
                    _retained: Dict[str, Dict[str, Any]] = retained_inline,
                    _snap_canon: Dict[str, str] = snapshot_inline_canon,
                    _md_base: Dict[str, Any] = manifest_dict,
                    _sub_records: Dict[str, CatalogRecordV3] = sub_records,
                    _sub_cid_by_doc_id: Dict[str, str] = sub_cid_by_doc_id,
                ) -> Dict[str, Any]:
                    cur_version = int(sdata.get("version") or 0) if isinstance(sdata, dict) else 0
                    live_inline = (
                        sdata.get("records")
                        if isinstance(sdata, dict) and isinstance(sdata.get("records"), dict)
                        else {}
                    )
                    changed_or_new_inline: Dict[str, Dict[str, Any]] = {}
                    for ik, iv in live_inline.items():
                        if not isinstance(iv, dict):
                            continue
                        if ik not in _snap_canon or self._canon_json(iv) != _snap_canon[ik]:
                            changed_or_new_inline[ik] = iv

                    remaining_inline: Dict[str, Dict[str, Any]] = {}
                    for ik, rv in _retained.items():
                        # Do not resurrect concurrently deleted inline entries.
                        if ik in live_inline and isinstance(live_inline.get(ik), dict):
                            remaining_inline[ik] = rv
                    # On final retry exhaustion, preserve every changed/new live entry verbatim.
                    for ik, iv in changed_or_new_inline.items():
                        remaining_inline[ik] = iv

                    md_to_use = _md_base
                    if rolled_back_local_cids:
                        excluded_sub_keys: Set[str] = set()
                        for rc in rolled_back_local_cids:
                            excluded_sub_keys.add(rc)
                            mapped_cid = _sub_cid_by_doc_id.get(rc)
                            if mapped_cid:
                                excluded_sub_keys.add(mapped_cid)
                            mapped_safe = _sub_cid_by_doc_id.get(_safe_doc_id(rc))
                            if mapped_safe:
                                excluded_sub_keys.add(mapped_safe)
                        filtered_sub = {k: v for k, v in _sub_records.items() if k not in excluded_sub_keys}
                        rebuilt = CatalogShardV3(
                            shardId=sid,
                            records=filtered_sub,
                            recordCount=len(filtered_sub),
                            canonicalIds=list(filtered_sub.keys()),
                            updatedAtMs=now_ms,
                        )
                        md_to_use = self._shard_manifest_dict(rebuilt)

                    final_md = self._apply_remaining_inline_to_manifest(md_to_use, remaining_inline)
                    final_md["version"] = cur_version + 1
                    final_md["updatedAtMs"] = now_ms
                    if new_shard_gen is not None:
                        final_md["publishGeneration"] = new_shard_gen
                    return final_md

                def _collect_rollback_candidates(
                    keys: Set[str],
                    _by_src: Dict[str, List[Tuple[str, str]]] = shard_created_targets_by_src_key,
                ) -> List[Tuple[str, str, str]]:
                    cands: List[Tuple[str, str, str]] = []
                    seen_c: Set[Tuple[str, str, str]] = set()
                    for sk in keys:
                        for ds, dc in _by_src.get(sk, ()):
                            ent = (sk, ds, dc)
                            if ent not in seen_c:
                                seen_c.add(ent)
                                cands.append(ent)
                    return cands

                if supports_tx:
                    def _tx_update_manifest(
                        tx: Any,
                        _mref: Any = manifest_ref,
                        _jref: Any = journal_ref,
                        _start_redir_gen: int = manifest_start_redirect_gen,
                        _start_global_gen: int = manifest_start_global_pub_gen,
                        _start_shard_gen: int = manifest_start_shard_gen,
                        _baseline_gen: int = manifest_baseline_gen,
                        _snap_canon: Dict[str, str] = snapshot_inline_canon,
                        _can_retry: bool = can_retry_inline,
                    ) -> Tuple[str, int, int, bool, Set[Tuple[str, str]], int, List[str], List[str]]:
                        # ALL _tx_get reads strictly precede ANY tx.set / tx.delete.
                        tx_rm_snap = self._tx_get(db, tx, redir_meta_ref)
                        tx_reads = 1
                        if self._parse_redirect_generation(tx_rm_snap) != _start_redir_gen:
                            return "redirect_gen_mismatch", tx_reads, 0, False, set(), 0, [], []

                        tx_pm_snap = self._tx_get(db, tx, pub_meta_ref)
                        tx_reads += 1
                        live_global_gen, live_shard_gens, _live_pool_needed, live_pending_dest = (
                            self._parse_publish_meta(tx_pm_snap)
                        )
                        live_shard_gen = live_shard_gens.get(sid, 0)
                        if live_global_gen != _start_global_gen or live_shard_gen != _start_shard_gen:
                            return "publish_gen_mismatch", tx_reads, 0, False, set(), 0, [], []

                        msnap = self._tx_get(db, tx, _mref)
                        tx_reads += 1
                        tx_journal_snap = self._tx_get(db, tx, _jref)
                        tx_reads += 1
                        sdata = (
                            msnap.to_dict()
                            if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict")
                            else None
                        )
                        cur_pub_gen = int(sdata.get("publishGeneration") or 0) if isinstance(sdata, dict) else 0
                        if cur_pub_gen > _baseline_gen:
                            return "publish_gen_mismatch", tx_reads, 0, False, set(), 0, [], []

                        live_inline = (
                            sdata.get("records")
                            if isinstance(sdata, dict) and isinstance(sdata.get("records"), dict)
                            else {}
                        )
                        deleted_keys = [ik for ik in _snap_canon if ik not in live_inline]
                        changed_or_new_inline = {
                            ik: iv
                            for ik, iv in live_inline.items()
                            if isinstance(iv, dict)
                            and (ik not in _snap_canon or self._canon_json(iv) != _snap_canon[ik])
                        }

                        if deleted_keys and _can_retry:
                            return "inline_deleted", tx_reads, 0, False, set(), 0, deleted_keys, []
                        if changed_or_new_inline and _can_retry:
                            return "inline_changed", tx_reads, 0, False, set(), 0, [], []

                        docs_to_delete: List[Any] = []
                        rolled_back_targets: Set[Tuple[str, str]] = set()
                        rolled_back_local_cids: Set[str] = set()
                        if not _can_retry and (deleted_keys or changed_or_new_inline):
                            rb_keys = set(deleted_keys) | set(changed_or_new_inline.keys())
                            rb_cands = _collect_rollback_candidates(rb_keys)
                            if len(rb_cands) > max_inline_exhaust_rollback:
                                return (
                                    "rollback_overflow",
                                    tx_reads,
                                    0,
                                    False,
                                    set(),
                                    0,
                                    deleted_keys,
                                    list(changed_or_new_inline.keys()),
                                )
                            rb_items = [
                                (sk, ds, dc, self._catalog_record_doc(db, ds, dc))
                                for sk, ds, dc in rb_cands
                            ]
                            rb_snaps = [self._tx_get(db, tx, dref) for _sk, _ds, _dc, dref in rb_items]
                            tx_reads += len(rb_items)
                            deleted_set = set(deleted_keys)
                            for (sk, ds, dc, dref), dsnap in zip(rb_items, rb_snaps):
                                if not getattr(dsnap, "exists", False):
                                    continue
                                existing_data = dsnap.to_dict() if hasattr(dsnap, "to_dict") else None
                                meta = self._legacy_migration_meta_matches(existing_data, sid, sk)
                                if meta is None:
                                    continue
                                should_delete = False
                                if sk in deleted_set:
                                    should_delete = True
                                elif sk in changed_or_new_inline:
                                    if self._canon_json(changed_or_new_inline[sk]) != str(meta.get("sourceCanon") or ""):
                                        should_delete = True
                                if should_delete:
                                    docs_to_delete.append(dref)
                                    rolled_back_targets.add((ds, dc))
                                    if ds == sid:
                                        rolled_back_local_cids.add(dc)
                                        rolled_back_local_cids.add(_safe_doc_id(dc))

                        new_shard_gen = max(live_shard_gen, cur_pub_gen) + 1
                        new_global_gen = max(live_global_gen + 1, new_shard_gen)
                        new_shard_gens = dict(live_shard_gens)
                        new_shard_gens[sid] = new_shard_gen
                        src_dest_sids = {
                            ds
                            for tgts in shard_created_targets_by_src_key.values()
                            for ds, _dc in tgts
                            if ds != sid
                        }
                        rb_dest_sids = {ds for ds, _dc in rolled_back_targets if ds != sid}
                        next_pending_dest = (live_pending_dest - {sid}) | src_dest_sids | rb_dest_sids

                        final_md = _assemble_src_manifest(
                            sdata,
                            rolled_back_local_cids,
                            new_shard_gen=new_shard_gen,
                        )
                        remaining_inline_final = (
                            final_md.get("records")
                            if isinstance(final_md.get("records"), dict)
                            else {}
                        )
                        journal_writes = 0
                        for dref in docs_to_delete:
                            tx.delete(dref)
                        if getattr(tx_journal_snap, "exists", False):
                            if not remaining_inline_final:
                                tx.delete(_jref)
                                journal_writes = 1
                            else:
                                cur_journal = self._parse_migration_journal(tx_journal_snap)
                                kept_journal: Dict[str, List[Tuple[str, str]]] = {}
                                for sk_j, tgts_j in cur_journal.items():
                                    if sk_j not in remaining_inline_final:
                                        continue
                                    kept_tgts = [t for t in tgts_j if t not in rolled_back_targets]
                                    if kept_tgts:
                                        kept_journal[sk_j] = kept_tgts
                                if kept_journal:
                                    if kept_journal != cur_journal:
                                        tx.set(
                                            _jref,
                                            self._serialize_migration_journal(kept_journal, now_ms),
                                            merge=False,
                                        )
                                        journal_writes = 1
                                else:
                                    tx.delete(_jref)
                                    journal_writes = 1
                        tx.set(
                            pub_meta_ref,
                            {
                                "generation": new_global_gen,
                                "shardGenerations": new_shard_gens,
                                "servingPoolRebuildNeeded": True,
                                "pendingDestManifestShards": sorted(next_pending_dest),
                                "updatedAtMs": now_ms,
                            },
                            merge=False,
                        )
                        tx.set(_mref, final_md, merge=False)
                        return (
                            "written",
                            tx_reads,
                            journal_writes,
                            bool(final_md.get("migratedToPerRecordDocs")),
                            rolled_back_targets,
                            len(docs_to_delete),
                            [],
                            [],
                        )

                    (
                        m_status,
                        tx_r,
                        j_writes,
                        did_mark_migrated,
                        rb_tgts,
                        del_doc_cnt,
                        del_keys_out,
                        chg_keys_out,
                    ) = self._run_db_tx(db, fb_fs, _tx_update_manifest)
                    with self._lock:
                        self._fs_reads += tx_r
                        if m_status == "written":
                            self._fs_writes += 2 + del_doc_cnt + j_writes
                    if m_status == "inline_deleted":
                        _dn, _dt = self._rollback_orphaned_migration_docs(
                            db,
                            fb_fs,
                            supports_tx,
                            sid,
                            shard_created_targets_by_src_key,
                            del_keys_out,
                            manifest_start_shard_gen,
                            chunk_size=tx_chunk_size,
                        )
                        _account_rolled_back(_dt)
                        if _dt:
                            self._prune_migration_journal(db, fb_fs, supports_tx, sid, _dt, now_ms)
                        continue
                    if m_status == "rollback_overflow":
                        _dn, _dt = self._rollback_orphaned_migration_docs(
                            db,
                            fb_fs,
                            supports_tx,
                            sid,
                            shard_created_targets_by_src_key,
                            del_keys_out,
                            manifest_start_shard_gen,
                            changed_src_keys=chg_keys_out,
                            chunk_size=tx_chunk_size,
                        )
                        _account_rolled_back(_dt)
                        if _dt:
                            self._prune_migration_journal(db, fb_fs, supports_tx, sid, _dt, now_ms)
                        shard_exhausted_unresolved = True
                        break
                    if m_status in ("redirect_gen_mismatch", "publish_gen_mismatch", "inline_changed"):
                        if attempt == max_shard_attempts - 1:
                            if (
                                m_status in ("redirect_gen_mismatch", "publish_gen_mismatch")
                                and shard_created_targets_by_src_key
                            ):
                                tracked_keys = list(shard_created_targets_by_src_key.keys())
                                _pg, _psgs = self._read_catalog_publish_state(db)
                                _dn, _dt = self._rollback_orphaned_migration_docs(
                                    db,
                                    fb_fs,
                                    supports_tx,
                                    sid,
                                    shard_created_targets_by_src_key,
                                    tracked_keys,
                                    _psgs.get(sid, 0),
                                    changed_src_keys=tracked_keys,
                                    rollback_redirected=(m_status == "redirect_gen_mismatch"),
                                    chunk_size=tx_chunk_size,
                                )
                                _account_rolled_back(_dt)
                                if _dt:
                                    self._prune_migration_journal(db, fb_fs, supports_tx, sid, _dt, now_ms)
                            shard_exhausted_unresolved = True
                        continue
                    if m_status == "written":
                        _account_rolled_back(rb_tgts)
                        any_manifest_written = True
                        finalized_src_shards.add(sid)
                        dest_only_shards.discard(sid)
                        shard_made_progress = True
                        if did_mark_migrated:
                            migrated_shards += 1
                        shard_finalized = True
                        break
                else:
                    pm_snap_ntx = pub_meta_ref.get()
                    live_global_gen_ntx, live_shard_gens_ntx, _live_pool_ntx, live_pending_dest_ntx = (
                        self._parse_publish_meta(pm_snap_ntx)
                    )
                    msnap = manifest_ref.get()
                    sdata = (
                        msnap.to_dict()
                        if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict")
                        else None
                    )
                    with self._lock:
                        self._fs_reads += 2
                    cur_pub_gen_ntx = int(sdata.get("publishGeneration") or 0) if isinstance(sdata, dict) else 0
                    if (
                        live_global_gen_ntx != manifest_start_global_pub_gen
                        or live_shard_gens_ntx.get(sid, 0) != manifest_start_shard_gen
                        or cur_pub_gen_ntx > manifest_baseline_gen
                    ):
                        if attempt == max_shard_attempts - 1:
                            if shard_created_targets_by_src_key:
                                tracked_keys = list(shard_created_targets_by_src_key.keys())
                                _pg, _psgs = self._read_catalog_publish_state(db)
                                _dn, _dt = self._rollback_orphaned_migration_docs(
                                    db,
                                    fb_fs,
                                    False,
                                    sid,
                                    shard_created_targets_by_src_key,
                                    tracked_keys,
                                    _psgs.get(sid, 0),
                                    changed_src_keys=tracked_keys,
                                    rollback_redirected=False,
                                    chunk_size=tx_chunk_size,
                                )
                                _account_rolled_back(_dt)
                                if _dt:
                                    self._prune_migration_journal(db, fb_fs, False, sid, _dt, now_ms)
                            shard_exhausted_unresolved = True
                        continue
                    live_inline_ntx = (
                        sdata.get("records")
                        if isinstance(sdata, dict) and isinstance(sdata.get("records"), dict)
                        else {}
                    )
                    deleted_keys_ntx = [ik for ik in snapshot_inline_canon if ik not in live_inline_ntx]
                    changed_or_new_ntx = {
                        ik: iv
                        for ik, iv in live_inline_ntx.items()
                        if isinstance(iv, dict)
                        and (ik not in snapshot_inline_canon or self._canon_json(iv) != snapshot_inline_canon[ik])
                    }
                    if deleted_keys_ntx and can_retry_inline:
                        _dn, _dt = self._rollback_orphaned_migration_docs(
                            db,
                            fb_fs,
                            False,
                            sid,
                            shard_created_targets_by_src_key,
                            deleted_keys_ntx,
                            manifest_start_shard_gen,
                            chunk_size=tx_chunk_size,
                        )
                        _account_rolled_back(_dt)
                        if _dt:
                            self._prune_migration_journal(db, fb_fs, False, sid, _dt, now_ms)
                        continue
                    if changed_or_new_ntx and can_retry_inline:
                        continue
                    rb_local_ntx: Set[str] = set()
                    rolled_back_ntx_set: Set[Tuple[str, str]] = set()
                    if not can_retry_inline and (deleted_keys_ntx or changed_or_new_ntx):
                        _dn, _dt = self._rollback_orphaned_migration_docs(
                            db,
                            fb_fs,
                            False,
                            sid,
                            shard_created_targets_by_src_key,
                            deleted_keys_ntx,
                            manifest_start_shard_gen,
                            changed_src_keys=list(changed_or_new_ntx.keys()),
                            chunk_size=tx_chunk_size,
                        )
                        _account_rolled_back(_dt)
                        rolled_back_ntx_set = set(_dt)
                        if _dt:
                            self._prune_migration_journal(db, fb_fs, False, sid, _dt, now_ms)
                        for ds_rb, dc_rb in _dt:
                            if ds_rb == sid:
                                rb_local_ntx.add(dc_rb)
                                rb_local_ntx.add(_safe_doc_id(dc_rb))
                    new_shard_gen_ntx = max(live_shard_gens_ntx.get(sid, 0), cur_pub_gen_ntx) + 1
                    new_global_gen_ntx = max(live_global_gen_ntx + 1, new_shard_gen_ntx)
                    new_shard_gens_ntx = dict(live_shard_gens_ntx)
                    new_shard_gens_ntx[sid] = new_shard_gen_ntx
                    src_dest_sids_ntx = {
                        ds
                        for tgts in shard_created_targets_by_src_key.values()
                        for ds, _dc in tgts
                        if ds != sid
                    }
                    rb_dest_sids_ntx = {ds for ds, _dc in rolled_back_ntx_set if ds != sid}
                    # Write-ahead: persist added pendingDestManifestShards / servingPoolRebuildNeeded=True
                    # BEFORE writing the finalized manifest, while keeping sid pending (if it already was)
                    # until AFTER manifest_ref.set succeeds.
                    pre_pending_dest_ntx = live_pending_dest_ntx | src_dest_sids_ntx | rb_dest_sids_ntx
                    final_md = _assemble_src_manifest(
                        sdata,
                        rb_local_ntx,
                        new_shard_gen=new_shard_gen_ntx,
                    )
                    remaining_inline_ntx = (
                        final_md.get("records")
                        if isinstance(final_md.get("records"), dict)
                        else {}
                    )
                    committed_ntx = self._parse_committed_migration_targets(sdata) | {
                        (ds, dc)
                        for sk, tgts in shard_created_targets_by_src_key.items()
                        if sk not in remaining_inline_ntx
                        for ds, dc in tgts
                        if (ds, dc) not in rolled_back_ntx_set
                    }
                    if committed_ntx:
                        final_md["committedMigrationTargets"] = [
                            [ds, dc] for ds, dc in sorted(committed_ntx)
                        ]
                    pub_meta_ref.set(
                        {
                            "generation": new_global_gen_ntx,
                            "shardGenerations": new_shard_gens_ntx,
                            "servingPoolRebuildNeeded": True,
                            "pendingDestManifestShards": sorted(pre_pending_dest_ntx),
                            "updatedAtMs": now_ms,
                        },
                        merge=False,
                    )
                    with self._lock:
                        self._fs_writes += 1
                    manifest_ref.set(final_md, merge=False)
                    with self._lock:
                        self._fs_writes += 1
                    if sid in live_pending_dest_ntx:
                        try:
                            pm_post_snap = pub_meta_ref.get()
                            with self._lock:
                                self._fs_reads += 1
                            lg_post, lsg_post, lpool_post, lpend_post = self._parse_publish_meta(pm_post_snap)
                            if (
                                lg_post == new_global_gen_ntx
                                and lsg_post == new_shard_gens_ntx
                                and sid in lpend_post
                            ):
                                pub_meta_ref.set(
                                    {
                                        "generation": lg_post + 1,
                                        "shardGenerations": dict(lsg_post),
                                        "servingPoolRebuildNeeded": bool(lpool_post),
                                        "pendingDestManifestShards": sorted(lpend_post - {sid}),
                                        "updatedAtMs": now_ms,
                                    },
                                    merge=False,
                                )
                                with self._lock:
                                    self._fs_writes += 1
                        except Exception as pm_clr_exc:
                            logger.warning(
                                "Failed to clear %s from pendingDestManifestShards after finalize: %s",
                                sid,
                                type(pm_clr_exc).__name__,
                            )
                    try:
                        j_snap_ntx = journal_ref.get()
                        with self._lock:
                            self._fs_reads += 1
                        if getattr(j_snap_ntx, "exists", False):
                            if not remaining_inline_ntx:
                                journal_ref.delete()
                                with self._lock:
                                    self._fs_writes += 1
                            else:
                                cur_j_ntx = self._parse_migration_journal(j_snap_ntx)
                                kept_j_ntx: Dict[str, List[Tuple[str, str]]] = {}
                                for sk_j, tgts_j in cur_j_ntx.items():
                                    if sk_j not in remaining_inline_ntx:
                                        continue
                                    kept_tgts = [t for t in tgts_j if t not in rolled_back_ntx_set]
                                    if kept_tgts:
                                        kept_j_ntx[sk_j] = kept_tgts
                                if kept_j_ntx:
                                    if kept_j_ntx != cur_j_ntx:
                                        journal_ref.set(
                                            self._serialize_migration_journal(kept_j_ntx, now_ms),
                                            merge=False,
                                        )
                                        with self._lock:
                                            self._fs_writes += 1
                                else:
                                    journal_ref.delete()
                                    with self._lock:
                                        self._fs_writes += 1
                    except Exception as j_exc:
                        logger.warning(
                            "Failed to finalize migration journal for %s: %s",
                            sid,
                            type(j_exc).__name__,
                        )
                    any_manifest_written = True
                    finalized_src_shards.add(sid)
                    dest_only_shards.discard(sid)
                    shard_made_progress = True
                    if final_md.get("migratedToPerRecordDocs"):
                        migrated_shards += 1
                    shard_finalized = True
                    break

            if shard_exhausted_unresolved and not shard_finalized:
                unresolved_shards.add(sid)
            if shard_made_progress or shard_created_total > 0:
                processed_shards += 1

        # Merge persisted pendingDestManifestShards even when 0 source shards needed migration.
        pm_pending_snap = pub_meta_ref.get()
        with self._lock:
            self._fs_reads += 1
        _pg_p, _psgs_p, _pool_needed_p, persisted_pending_dest = self._parse_publish_meta(pm_pending_snap)
        valid_sids_set = set(valid_sids)
        dest_only_shards.update(
            s for s in persisted_pending_dest if s in valid_sids_set and s not in finalized_src_shards
        )

        # Rebuild destination-only shards touched by cross-shard rescues (preserving ALL live inline entries).
        if dest_only_shards:
            for tsid in sorted(dest_only_shards):
                dest_ref = self._catalog_col(db).document(tsid)
                dest_written_or_done = False
                for _m_attempt in range(max_manifest_attempts):
                    dest_rm_snap = redir_meta_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    dest_start_redirect_gen = self._parse_redirect_generation(dest_rm_snap)
                    dest_start_global_pub_gen, dest_start_shard_pub_gens = self._read_catalog_publish_state(db)
                    dest_start_shard_gen = dest_start_shard_pub_gens.get(tsid, 0)
                    pre_dest_snap = dest_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    pre_sdata = (
                        pre_dest_snap.to_dict()
                        if getattr(pre_dest_snap, "exists", False) and hasattr(pre_dest_snap, "to_dict")
                        else None
                    )
                    dest_start_doc_pub_gen = (
                        int(pre_sdata.get("publishGeneration") or 0) if isinstance(pre_sdata, dict) else 0
                    )
                    dest_baseline_gen = max(dest_start_shard_gen, dest_start_doc_pub_gen)

                    sub_records, _sub_cids, _sub_media_keys, _sub_cid_map = _stream_shard_durable_state(tsid)
                    base_shard = CatalogShardV3(
                        shardId=tsid,
                        records=sub_records,
                        recordCount=len(sub_records),
                        canonicalIds=list(sub_records.keys()),
                        updatedAtMs=now_ms,
                    )
                    manifest_dict = self._shard_manifest_dict(base_shard)

                    def _build_dest_manifest_payload(
                        sdata: Any,
                        *,
                        new_dest_gen: Optional[int],
                        _md_base: Dict[str, Any] = manifest_dict,
                    ) -> Dict[str, Any]:
                        cur_version = int(sdata.get("version") or 0) if isinstance(sdata, dict) else 0
                        live_inline = (
                            sdata.get("records")
                            if isinstance(sdata, dict) and isinstance(sdata.get("records"), dict)
                            else {}
                        )
                        # Preserve unverified destination-only inline entries verbatim.
                        remaining_inline = {
                            ik: dict(iv)
                            for ik, iv in live_inline.items()
                            if isinstance(iv, dict)
                        }
                        final_md = self._apply_remaining_inline_to_manifest(_md_base, remaining_inline)
                        final_md["version"] = cur_version + 1
                        final_md["updatedAtMs"] = now_ms
                        if new_dest_gen is not None:
                            final_md["publishGeneration"] = new_dest_gen
                        return final_md

                    if supports_tx:
                        def _tx_update_dest_manifest(
                            tx: Any,
                            _mref: Any = dest_ref,
                            _tsid: str = tsid,
                            _start_redir_gen: int = dest_start_redirect_gen,
                            _start_global_gen: int = dest_start_global_pub_gen,
                            _start_shard_gen: int = dest_start_shard_gen,
                            _baseline_gen: int = dest_baseline_gen,
                            _builder: Callable[..., Dict[str, Any]] = _build_dest_manifest_payload,
                        ) -> Tuple[str, int]:
                            # ALL _tx_get reads strictly precede ANY tx.set.
                            tx_rm_snap = self._tx_get(db, tx, redir_meta_ref)
                            tx_reads = 1
                            if self._parse_redirect_generation(tx_rm_snap) != _start_redir_gen:
                                return "redirect_gen_mismatch", tx_reads
                            tx_pm_snap = self._tx_get(db, tx, pub_meta_ref)
                            tx_reads += 1
                            live_global_gen, live_shard_gens, _live_pool_needed, live_pending_dest = (
                                self._parse_publish_meta(tx_pm_snap)
                            )
                            live_shard_gen = live_shard_gens.get(_tsid, 0)
                            if live_global_gen != _start_global_gen or live_shard_gen != _start_shard_gen:
                                return "publish_gen_mismatch", tx_reads
                            msnap = self._tx_get(db, tx, _mref)
                            tx_reads += 1
                            sdata = (
                                msnap.to_dict()
                                if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict")
                                else None
                            )
                            cur_pub_gen = int(sdata.get("publishGeneration") or 0) if isinstance(sdata, dict) else 0
                            if cur_pub_gen > _baseline_gen:
                                return "publish_gen_mismatch", tx_reads
                            new_dest_gen = max(live_shard_gen, cur_pub_gen) + 1
                            new_global_gen = max(live_global_gen + 1, new_dest_gen)
                            new_shard_gens = dict(live_shard_gens)
                            new_shard_gens[_tsid] = new_dest_gen
                            next_pending_dest = live_pending_dest - {_tsid}
                            final_md = _builder(sdata, new_dest_gen=new_dest_gen)
                            tx.set(
                                pub_meta_ref,
                                {
                                    "generation": new_global_gen,
                                    "shardGenerations": new_shard_gens,
                                    "servingPoolRebuildNeeded": True,
                                    "pendingDestManifestShards": sorted(next_pending_dest),
                                    "updatedAtMs": now_ms,
                                },
                                merge=False,
                            )
                            tx.set(_mref, final_md, merge=False)
                            return "written", tx_reads

                        dm_status, tx_r = self._run_db_tx(db, fb_fs, _tx_update_dest_manifest)
                        with self._lock:
                            self._fs_reads += tx_r
                            if dm_status == "written":
                                self._fs_writes += 2
                        if dm_status in ("redirect_gen_mismatch", "publish_gen_mismatch"):
                            continue
                        if dm_status == "written":
                            any_manifest_written = True
                            dest_written_or_done = True
                        break
                    else:
                        pm_snap_ntx = pub_meta_ref.get()
                        live_global_gen_ntx, live_shard_gens_ntx, _live_pool_ntx, live_pending_dest_ntx = (
                            self._parse_publish_meta(pm_snap_ntx)
                        )
                        msnap = dest_ref.get()
                        sdata = (
                            msnap.to_dict()
                            if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict")
                            else None
                        )
                        with self._lock:
                            self._fs_reads += 2
                        cur_pub_gen_ntx = int(sdata.get("publishGeneration") or 0) if isinstance(sdata, dict) else 0
                        if (
                            live_global_gen_ntx != dest_start_global_pub_gen
                            or live_shard_gens_ntx.get(tsid, 0) != dest_start_shard_gen
                            or cur_pub_gen_ntx > dest_baseline_gen
                        ):
                            continue
                        new_dest_gen_ntx = max(live_shard_gens_ntx.get(tsid, 0), cur_pub_gen_ntx) + 1
                        new_global_gen_ntx = max(live_global_gen_ntx + 1, new_dest_gen_ntx)
                        new_shard_gens_ntx = dict(live_shard_gens_ntx)
                        new_shard_gens_ntx[tsid] = new_dest_gen_ntx
                        next_pending_dest_ntx = live_pending_dest_ntx - {tsid}
                        final_md = _build_dest_manifest_payload(sdata, new_dest_gen=new_dest_gen_ntx)
                        # Crash-safe ordering: write dest manifest FIRST; only clear tsid from
                        # pendingDestManifestShards AFTER dest_ref.set succeeds.
                        dest_ref.set(final_md, merge=False)
                        with self._lock:
                            self._fs_writes += 1
                        pub_meta_ref.set(
                            {
                                "generation": new_global_gen_ntx,
                                "shardGenerations": new_shard_gens_ntx,
                                "servingPoolRebuildNeeded": True,
                                "pendingDestManifestShards": sorted(next_pending_dest_ntx),
                                "updatedAtMs": now_ms,
                            },
                            merge=False,
                        )
                        with self._lock:
                            self._fs_writes += 1
                        any_manifest_written = True
                        dest_written_or_done = True
                        break
                if not dest_written_or_done:
                    unresolved_shards.add(tsid)
                    unresolved_dest_shards.add(tsid)
                    try:
                        if supports_tx:
                            def _tx_ensure_pending_dest(tx: Any, _tsid: str = tsid) -> Tuple[int, int]:
                                pm_s = self._tx_get(db, tx, pub_meta_ref)
                                lg, lsg, lpool, lpend = self._parse_publish_meta(pm_s)
                                if _tsid in lpend and lpool:
                                    return 1, 0
                                next_gen = lg + 1 if _tsid not in lpend else lg
                                next_pend = set(lpend) | {_tsid}
                                tx.set(
                                    pub_meta_ref,
                                    {
                                        "generation": next_gen,
                                        "shardGenerations": dict(lsg),
                                        "servingPoolRebuildNeeded": True,
                                        "pendingDestManifestShards": sorted(next_pend),
                                        "updatedAtMs": now_ms,
                                    },
                                    merge=False,
                                )
                                return 1, 1

                            _er, _ew = self._run_db_tx(db, fb_fs, _tx_ensure_pending_dest)
                            with self._lock:
                                self._fs_reads += _er
                                self._fs_writes += _ew
                        else:
                            pm_s = pub_meta_ref.get()
                            lg, lsg, lpool, lpend = self._parse_publish_meta(pm_s)
                            with self._lock:
                                self._fs_reads += 1
                            if tsid not in lpend or not lpool:
                                next_gen = lg + 1 if tsid not in lpend else lg
                                next_pend = set(lpend) | {tsid}
                                pub_meta_ref.set(
                                    {
                                        "generation": next_gen,
                                        "shardGenerations": dict(lsg),
                                        "servingPoolRebuildNeeded": True,
                                        "pendingDestManifestShards": sorted(next_pend),
                                        "updatedAtMs": now_ms,
                                    },
                                    merge=False,
                                )
                                with self._lock:
                                    self._fs_writes += 1
                    except Exception as pend_exc:
                        logger.warning(
                            "Failed to persist pendingDestManifestShards for %s: %s",
                            tsid,
                            type(pend_exc).__name__,
                        )

        # Rebuild serving_pool when present and needed so rescued records are discoverable and repairable on rerun.
        pool_ref = self._catalog_col(db).document("serving_pool")
        pool_snap = pool_ref.get()
        with self._lock:
            self._fs_reads += 1
        serving_pool_written = False
        serving_pool_rebuild_failed = False
        if getattr(pool_snap, "exists", False):
            pdata_init = pool_snap.to_dict() if hasattr(pool_snap, "to_dict") else None
            cur_pool_pub_gen = int(pdata_init.get("publishGeneration") or 0) if isinstance(pdata_init, dict) else 0
            should_rebuild_pool = any_manifest_written or rebuild_serving_pool
            if not should_rebuild_pool:
                pm_check_snap = pub_meta_ref.get()
                with self._lock:
                    self._fs_reads += 1
                pm_check_data = (
                    pm_check_snap.to_dict()
                    if getattr(pm_check_snap, "exists", False) and hasattr(pm_check_snap, "to_dict")
                    else None
                )
                pub_state_dict = pm_check_data if isinstance(pm_check_data, dict) else {}
                live_global_pub_gen, _ = self._parse_publish_state(pm_check_snap)
                should_rebuild_pool = bool(pub_state_dict.get("servingPoolRebuildNeeded")) or (
                    cur_pool_pub_gen != live_global_pub_gen
                )
            if should_rebuild_pool:
                for _p_attempt in range(max_manifest_attempts):
                    pool_rm_snap = redir_meta_ref.get()
                    with self._lock:
                        self._fs_reads += 1
                    pool_start_redirect_gen = self._parse_redirect_generation(pool_rm_snap)
                    pool_start_global_pub_gen, pool_start_shard_pub_gens = self._read_catalog_publish_state(db)
                    if _p_attempt == 0:
                        pool_snap_pre = pool_snap
                    else:
                        pool_snap_pre = pool_ref.get()
                        with self._lock:
                            self._fs_reads += 1
                    pdata_pre = (
                        pool_snap_pre.to_dict()
                        if getattr(pool_snap_pre, "exists", False) and hasattr(pool_snap_pre, "to_dict")
                        else None
                    )
                    pool_start_doc_pub_gen = (
                        int(pdata_pre.get("publishGeneration") or 0) if isinstance(pdata_pre, dict) else 0
                    )
                    pool_baseline_gen = max(pool_start_global_pub_gen, pool_start_doc_pub_gen)

                    pub_shards, dur_reads = self._load_durable_catalog_shards_from_db(db)
                    with self._lock:
                        self._fs_reads += dur_reads
                    _pool_recs, pool_payload = self._build_serving_pool_payload(pub_shards)
                    if supports_tx:
                        def _tx_pub_pool(
                            tx: Any,
                            _pref: Any = pool_ref,
                            _payload: Dict[str, Any] = pool_payload,
                            _start_redir_gen: int = pool_start_redirect_gen,
                            _start_global_gen: int = pool_start_global_pub_gen,
                            _start_shard_gens: Dict[str, int] = pool_start_shard_pub_gens,
                            _baseline_gen: int = pool_baseline_gen,
                        ) -> Tuple[str, int]:
                            # ALL _tx_get reads strictly precede ANY tx.set.
                            tx_rm_snap = self._tx_get(db, tx, redir_meta_ref)
                            tx_reads = 1
                            if self._parse_redirect_generation(tx_rm_snap) != _start_redir_gen:
                                return "redirect_gen_mismatch", tx_reads
                            tx_pm_snap = self._tx_get(db, tx, pub_meta_ref)
                            tx_reads += 1
                            live_global_gen, live_shard_gens, _live_pool_needed, live_pending_dest = (
                                self._parse_publish_meta(tx_pm_snap)
                            )
                            if (
                                live_global_gen != _start_global_gen
                                or live_shard_gens != _start_shard_gens
                            ):
                                return "publish_gen_mismatch", tx_reads
                            psnap = self._tx_get(db, tx, _pref)
                            tx_reads += 1
                            cur_g = 0
                            if getattr(psnap, "exists", False):
                                pdata = psnap.to_dict() if hasattr(psnap, "to_dict") else None
                                if isinstance(pdata, dict):
                                    cur_g = int(pdata.get("publishGeneration") or 0)
                            if cur_g > _baseline_gen:
                                return "publish_gen_mismatch", tx_reads
                            new_global_gen = max(live_global_gen, cur_g) + 1
                            new_payload = dict(_payload)
                            new_payload["publishGeneration"] = new_global_gen
                            tx.set(
                                pub_meta_ref,
                                {
                                    "generation": new_global_gen,
                                    "shardGenerations": dict(live_shard_gens),
                                    "servingPoolRebuildNeeded": bool(live_pending_dest),
                                    "pendingDestManifestShards": sorted(live_pending_dest),
                                    "updatedAtMs": now_ms,
                                },
                                merge=False,
                            )
                            tx.set(_pref, new_payload, merge=False)
                            return "written", tx_reads

                        p_status, p_reads = self._run_db_tx(db, fb_fs, _tx_pub_pool)
                        with self._lock:
                            self._fs_reads += p_reads
                            if p_status == "written":
                                self._fs_writes += 2
                        if p_status in ("redirect_gen_mismatch", "publish_gen_mismatch"):
                            continue
                        if p_status == "written":
                            serving_pool_written = True
                        break
                    else:
                        pm_snap_ntx = pub_meta_ref.get()
                        live_global_gen_ntx, live_shard_gens_ntx, _live_pool_ntx, live_pending_dest_ntx = (
                            self._parse_publish_meta(pm_snap_ntx)
                        )
                        psnap_ntx = pool_ref.get()
                        cur_g_ntx = 0
                        if getattr(psnap_ntx, "exists", False):
                            pdata_ntx = psnap_ntx.to_dict() if hasattr(psnap_ntx, "to_dict") else None
                            if isinstance(pdata_ntx, dict):
                                cur_g_ntx = int(pdata_ntx.get("publishGeneration") or 0)
                        with self._lock:
                            self._fs_reads += 2
                        if (
                            live_global_gen_ntx != pool_start_global_pub_gen
                            or live_shard_gens_ntx != pool_start_shard_pub_gens
                            or cur_g_ntx > pool_baseline_gen
                        ):
                            continue
                        new_global_gen_ntx = max(live_global_gen_ntx, cur_g_ntx) + 1
                        new_payload_ntx = dict(pool_payload)
                        new_payload_ntx["publishGeneration"] = new_global_gen_ntx
                        # Crash-safe ordering: write serving_pool FIRST; only clear
                        # servingPoolRebuildNeeded AFTER pool_ref.set succeeds.
                        pool_ref.set(new_payload_ntx, merge=False)
                        with self._lock:
                            self._fs_writes += 1
                        pub_meta_ref.set(
                            {
                                "generation": new_global_gen_ntx,
                                "shardGenerations": dict(live_shard_gens_ntx),
                                "servingPoolRebuildNeeded": bool(live_pending_dest_ntx),
                                "pendingDestManifestShards": sorted(live_pending_dest_ntx),
                                "updatedAtMs": now_ms,
                            },
                            merge=False,
                        )
                        with self._lock:
                            self._fs_writes += 1
                        serving_pool_written = True
                        break
                if not serving_pool_written:
                    serving_pool_rebuild_failed = True

        if any_manifest_written or serving_pool_written:
            self.invalidate_catalog_cache()

        return {
            "migratedShards": migrated_shards,
            "migratedRecords": migrated_records,
            "perRecordStorageActive": True,
            "unresolvedShards": sorted(unresolved_shards),
            "servingPoolUpdated": bool(serving_pool_written),
            "servingPoolRebuildFailed": bool(serving_pool_rebuild_failed),
            "nextCursor": last_examined_sid if more_remaining else None,
            "hasMore": bool(
                more_remaining
                or serving_pool_rebuild_failed
                or unresolved_dest_shards
                or unresolved_journal_shards
            ),
            "retryable": bool(
                more_remaining
                or unresolved_shards
                or serving_pool_rebuild_failed
                or unresolved_journal_shards
            ),
        }

    def record_provider_stream_outcome(
        self,
        provider_id: str,
        provider_item_id: str,
        *,
        playable: Optional[bool],
        failure_category: str = "",
        transient: bool = False,
    ) -> Optional[CatalogRecordV3]:
        """Records playback/stream verification outcome on a single record without full catalog scans."""
        with self._catalog_write_lock:
            return self._record_provider_stream_outcome_serialized(
                provider_id,
                provider_item_id,
                playable=playable,
                failure_category=failure_category,
                transient=transient,
            )

    def _record_provider_stream_outcome_serialized(
        self,
        provider_id: str,
        provider_item_id: str,
        *,
        playable: Optional[bool],
        failure_category: str = "",
        transient: bool = False,
    ) -> Optional[CatalogRecordV3]:
        now_ms = _utc_now_ms()
        pkey = f"{provider_id}:{provider_item_id}"
        rec = self.resolve_catalog_record(pkey)
        if rec is None:
            return None
        cid = rec.canonicalId or rec.mediaKey
        sid = _shard_id_for_media_key(cid)

        def _apply_outcome(target_rec: CatalogRecordV3) -> Tuple[CatalogRecordV3, bool]:
            existing_pres = target_rec.providers.get(provider_id)
            pres = existing_pres or ProviderPresenceV3(
                providerId=provider_id,
                providerItemId=provider_item_id,
                mediaKey=pkey,
            )
            pres = pres.model_copy(deep=True)
            prev_status = pres.streamStatus
            prev_avail = pres.providerAvailable
            prev_failure = pres.lastFailureCategory
            prev_verified_at = pres.streamVerifiedAtMs or pres.lastVerifiedAtMs
            prev_empty_failures = int(getattr(pres, "consecutiveEmptyFailures", 0) or 0)

            pres.lastVerifiedAtMs = now_ms
            pres.availabilityVersion += 1
            clean_fcat = (failure_category or "").strip().lower()
            if playable is True:
                pres.streamStatus = "PLAYABLE"
                pres.providerAvailable = True
                pres.hasResourceFlag = True
                pres.resourceRecoveredAtMs = max(pres.resourceRecoveredAtMs, now_ms)
                pres.streamVerifiedAtMs = now_ms
                pres.lastPlaybackSuccessAtMs = now_ms
                pres.lastFailureCategory = ""
                pres.consecutiveEmptyFailures = 0
            elif playable is False and not transient:
                if clean_fcat in ("empty_streams", "empty_probe"):
                    pres.consecutiveEmptyFailures = prev_empty_failures + 1
                    pres.lastPlaybackFailureAtMs = now_ms
                    pres.lastFailureCategory = clean_fcat[:64]
                    if pres.consecutiveEmptyFailures >= 2:
                        pres.streamStatus = "UNAVAILABLE"
                        pres.streamVerifiedAtMs = now_ms
                    else:
                        # 1st clean empty_streams failure: keep UNKNOWN so one upstream blip doesn't ban the title
                        pres.streamVerifiedAtMs = now_ms
                else:
                    pres.consecutiveEmptyFailures = prev_empty_failures + 1
                    pres.streamStatus = "UNAVAILABLE"
                    pres.streamVerifiedAtMs = now_ms
                    pres.lastPlaybackFailureAtMs = now_ms
                    pres.lastFailureCategory = (failure_category or "unavailable")[:64]
            else:
                # Transient failure (429/5xx/network/auth): do NOT mark UNAVAILABLE
                pres.lastPlaybackFailureAtMs = now_ms
                pres.lastFailureCategory = (failure_category or "transient")[:64]

            # Avoid rewriting Firestore on every playback when stream status is unchanged within 6h.
            if (
                existing_pres is not None
                and pres.streamStatus == prev_status
                and pres.providerAvailable == prev_avail
                and pres.lastFailureCategory == prev_failure
                and pres.consecutiveEmptyFailures == prev_empty_failures
                and prev_verified_at > 0
                and (now_ms - prev_verified_at) < 21_600_000
            ):
                return target_rec.model_copy(deep=True), False

            updated = target_rec.model_copy(deep=True)
            updated.providers[provider_id] = pres
            updated.available = any(
                p.catalogAvailable and p.providerAvailable and p.streamStatus != "UNAVAILABLE"
                for p in updated.providers.values()
            )
            updated.updatedAtMs = now_ms
            return updated, True

        db = self._require_db()
        writes_done = 0
        reads_done = 0
        resolved_cid = cid
        resolved_sid = sid
        resolved_ok = True
        rec_copy: Optional[CatalogRecordV3]
        if db is not None:
            fb_fs = _get_fb_firestore()
            supports_tx = (
                hasattr(db, "transaction")
                and (hasattr(db, "sql_transaction") or (fb_fs is not None and hasattr(fb_fs, "transactional")))
            )
            try:
                shard_doc = self._catalog_col(db).document(sid)
                if hasattr(shard_doc, "collection"):
                    rec_doc = self._catalog_record_doc(db, sid, cid)
                    if supports_tx:
                        def _txn_outcome(tx: Any) -> Tuple[Optional[CatalogRecordV3], int, str, str, int, bool]:
                            target_cid, redir_reads, tx_resolved_ok = self._follow_catalog_redirect_in_tx(db, tx, cid)
                            if not tx_resolved_ok:
                                logger.warning(
                                    "Skipping playback outcome for %s: unresolved redirect chain at %s",
                                    cid,
                                    target_cid,
                                )
                                return None, 0, cid, sid, redir_reads, False
                            target_sid = _shard_id_for_media_key(target_cid)
                            target_doc = self._catalog_record_doc(db, target_sid, target_cid)
                            snap = self._tx_get(db, tx, target_doc)
                            tx_reads = redir_reads + 1
                            if getattr(snap, "exists", False):
                                raw = snap.to_dict() if hasattr(snap, "to_dict") else None
                                if not isinstance(raw, dict):
                                    return None, 0, target_cid, target_sid, tx_reads, True
                                try:
                                    base_rec = CatalogRecordV3.model_validate(raw)
                                except Exception:
                                    return None, 0, target_cid, target_sid, tx_reads, True
                                updated, changed = _apply_outcome(base_rec)
                                if changed:
                                    tx.set(target_doc, updated.model_dump(mode="json"), merge=False)
                                    return updated, 1, target_cid, target_sid, tx_reads, True
                                return updated, 0, target_cid, target_sid, tx_reads, True

                            # Legacy fallback: check unmigrated inline shard records before treating as absent.
                            manifest_ref = self._catalog_col(db).document(target_sid)
                            msnap = self._tx_get(db, tx, manifest_ref)
                            tx_reads += 1
                            mdata = msnap.to_dict() if getattr(msnap, "exists", False) and hasattr(msnap, "to_dict") else None
                            inline_records = mdata.get("records") if isinstance(mdata, dict) and isinstance(mdata.get("records"), dict) else None
                            if not inline_records:
                                return None, 0, target_cid, target_sid, tx_reads, True
                            inline_key: Optional[str] = None
                            inline_raw: Any = None
                            if target_cid in inline_records and isinstance(inline_records[target_cid], dict):
                                inline_key = target_cid
                                inline_raw = inline_records[target_cid]
                            else:
                                for ik, iv in inline_records.items():
                                    if isinstance(iv, dict) and (iv.get("canonicalId") or iv.get("mediaKey")) == target_cid:
                                        inline_key = ik
                                        inline_raw = iv
                                        break
                            if inline_key is None or not isinstance(inline_raw, dict):
                                return None, 0, target_cid, target_sid, tx_reads, True
                            try:
                                base_rec = CatalogRecordV3.model_validate(inline_raw)
                            except Exception:
                                return None, 0, target_cid, target_sid, tx_reads, True
                            updated, changed = _apply_outcome(base_rec)
                            if changed:
                                tx.set(target_doc, updated.model_dump(mode="json"), merge=False)
                                new_inline = {k: v for k, v in inline_records.items() if k != inline_key}
                                new_mdata = dict(mdata)
                                new_mdata["records"] = new_inline
                                new_mdata["migratedToPerRecordDocs"] = len(new_inline) == 0
                                new_mdata["updatedAtMs"] = now_ms
                                new_mdata["version"] = int(new_mdata.get("version") or 0) + 1
                                tx.set(manifest_ref, new_mdata, merge=False)
                                return updated, 2, target_cid, target_sid, tx_reads, True
                            return updated, 0, target_cid, target_sid, tx_reads, True

                        rec_copy, writes_done, resolved_cid, resolved_sid, reads_done, resolved_ok = self._run_db_tx(db, fb_fs, _txn_outcome)
                    else:
                        rec_copy, did_write = _apply_outcome(rec)
                        if did_write:
                            rec_doc.set(rec_copy.model_dump(mode="json"), merge=False)
                            writes_done = 1
                else:
                    if supports_tx:
                        def _txn_shard_outcome(tx: Any) -> Tuple[Optional[CatalogRecordV3], bool]:
                            snap = self._tx_get(db, tx, shard_doc)
                            if getattr(snap, "exists", False):
                                raw = snap.to_dict() if hasattr(snap, "to_dict") else None
                                shard = CatalogShardV3.model_validate(raw) if isinstance(raw, dict) else CatalogShardV3(shardId=sid)
                            else:
                                with self._lock:
                                    shard = (self._catalog_shards.get(sid) or CatalogShardV3(shardId=sid)).model_copy(deep=True)
                            base_rec = shard.records.get(cid)
                            if base_rec is None:
                                return None, False
                            updated, changed = _apply_outcome(base_rec)
                            if changed:
                                shard.records[cid] = updated
                                shard.version += 1
                                shard.updatedAtMs = now_ms
                                tx.set(shard_doc, shard.model_dump(mode="json"), merge=False)
                            return updated, changed

                        rec_copy, did_write = self._run_db_tx(db, fb_fs, _txn_shard_outcome)
                        reads_done = 1
                        writes_done = 1 if did_write else 0
                    else:
                        rec_copy, did_write = _apply_outcome(rec)
                        if did_write:
                            with self._lock:
                                shard = (self._catalog_shards.get(sid) or CatalogShardV3(shardId=sid)).model_copy(deep=True)
                                shard.records[cid] = rec_copy
                                shard.version += 1
                                shard.updatedAtMs = now_ms
                            shard_doc.set(shard.model_dump(mode="json"), merge=False)
                            writes_done = 1
            except Exception as exc:
                if _is_quota_or_rate_error(exc):
                    with self._lock:
                        self._fs_quota_errors += 1
                raise EiPersistenceError(
                    f"Firestore record_provider_stream_outcome failed ({type(exc).__name__})"
                ) from exc
        else:
            rec_copy, _ = _apply_outcome(rec)

        with self._lock:
            self._fs_reads += reads_done
            self._fs_writes += writes_done
            if not resolved_ok:
                return None
            if rec_copy is None:
                self._point_record_cache.pop(cid, None)
                if sid in self._catalog_shards and cid in self._catalog_shards[sid].records:
                    old_shard = self._catalog_shards[sid]
                    new_records = dict(old_shard.records)
                    new_records.pop(cid, None)
                    new_shards = dict(self._catalog_shards)
                    new_shards[sid] = old_shard.model_copy(update={"records": new_records, "recordCount": len(new_records)})
                    self._catalog_shards = new_shards
                    self._rebuild_catalog_indexes_locked()
                if self._scoring_index is not None:
                    self._patch_scoring_index_locked([], removed_cids=[cid])
                if self._serving_pool_records is not None:
                    self._serving_pool_records = [
                        pr for pr in self._serving_pool_records if (pr.canonicalId or pr.mediaKey) != cid
                    ]
                return None

            if resolved_cid != cid:
                self._point_record_cache.pop(cid, None)
                if sid in self._catalog_shards and cid in self._catalog_shards[sid].records:
                    old_shard = self._catalog_shards[sid]
                    new_records = dict(old_shard.records)
                    new_records.pop(cid, None)
                    new_shards = dict(self._catalog_shards)
                    new_shards[sid] = old_shard.model_copy(update={"records": new_records, "recordCount": len(new_records)})
                    self._catalog_shards = new_shards
                self._canonical_ids_set.discard(cid)
                self._canonical_ids_set.add(resolved_cid)
                self._provider_to_canonical[pkey] = resolved_cid
                self._index_catalog_record(
                    resolved_cid, rec_copy, self._ext_id_to_canonical, self._provider_to_canonical, self._title_year_to_canonical,
                )
            self._cache_point_record_locked(resolved_cid, rec_copy)
            if resolved_sid in self._catalog_shards:
                old_shard = self._catalog_shards[resolved_sid]
                new_records = dict(old_shard.records)
                new_records[resolved_cid] = rec_copy
                new_shard = old_shard.model_copy(update={"records": new_records, "updatedAtMs": now_ms, "recordCount": len(new_records)})
                new_shards = dict(self._catalog_shards)
                new_shards[resolved_sid] = new_shard
                self._catalog_shards = new_shards
            if self._scoring_index is not None:
                self._patch_scoring_index_locked(
                    [rec_copy],
                    removed_cids=[cid] if resolved_cid != cid else (),
                )
            if self._serving_pool_records is not None:
                updated_pool: List[CatalogRecordV3] = []
                matched_target = False
                for pr in self._serving_pool_records:
                    pr_cid = pr.canonicalId or pr.mediaKey
                    if pr_cid == resolved_cid:
                        matched_target = True
                        if rec_copy.available:
                            updated_pool.append(rec_copy)
                    elif resolved_cid != cid and pr_cid == cid:
                        continue
                    else:
                        updated_pool.append(pr)
                if not matched_target and resolved_cid != cid and rec_copy.available:
                    updated_pool.append(rec_copy)
                self._serving_pool_records = updated_pool
            return rec_copy

    @staticmethod
    def _build_serving_pool_payload(
        shards: Dict[str, CatalogShardV3],
        *,
        max_records: int = 180,
        max_bytes: int = 820_000,
    ) -> Tuple[List[CatalogRecordV3], Dict[str, Any]]:
        """Builds a single compact Firestore serving-pool doc (<1 MiB) of top diverse available titles."""
        import json as _json

        available_recs: List[CatalogRecordV3] = []
        for shard in shards.values():
            for rec in shard.records.values():
                if rec.available:
                    available_recs.append(rec)

        available_recs.sort(
            key=lambda r: (
                1 if r.hydrationStatus == "COMPLETE" else 0,
                1 if any(p.streamStatus == "PLAYABLE" for p in r.providers.values()) else 0,
                float(r.popularityScore or 0.0),
                float(r.imdbRating or 0.0),
                r.canonicalId,
            ),
            reverse=True,
        )
        target = max(1, max_records)
        if len(available_recs) <= target:
            selected = available_recs
        else:
            def _primary_genre(rec: CatalogRecordV3) -> str:
                return rec.genres[0].strip().lower() if rec.genres and rec.genres[0].strip() else "_other"

            def _primary_region(rec: CatalogRecordV3) -> str:
                if rec.productionCountries and rec.productionCountries[0].strip():
                    return rec.productionCountries[0].strip().upper()
                if rec.country and rec.country.strip():
                    return rec.country.strip().upper()
                if rec.originalLanguageCode and rec.originalLanguageCode.strip():
                    return rec.originalLanguageCode.strip().lower()
                return "_unknown"

            def _kind(rec: CatalogRecordV3) -> str:
                return (rec.contentType or rec.format or "movie").strip().lower()

            selected = []
            selected_ids: Set[str] = set()
            genre_counts: Dict[str, int] = {}
            region_counts: Dict[str, int] = {}
            kind_counts: Dict[str, int] = {}

            def _pick(rec: CatalogRecordV3) -> None:
                selected.append(rec)
                selected_ids.add(rec.canonicalId or rec.mediaKey)
                g = _primary_genre(rec)
                rg = _primary_region(rec)
                k = _kind(rec)
                genre_counts[g] = genre_counts.get(g, 0) + 1
                region_counts[rg] = region_counts.get(rg, 0) + 1
                kind_counts[k] = kind_counts.get(k, 0) + 1

            # Group by region and genre (lists preserve quality sort order)
            by_region: Dict[str, List[CatalogRecordV3]] = {}
            by_genre: Dict[str, List[CatalogRecordV3]] = {}
            by_kind: Dict[str, List[CatalogRecordV3]] = {}
            for rec in available_recs:
                by_region.setdefault(_primary_region(rec), []).append(rec)
                by_genre.setdefault(_primary_genre(rec), []).append(rec)
                by_kind.setdefault(_kind(rec), []).append(rec)

            # Pass 1: Round-robin across countries/regions so niche/regional catalogs are preserved
            num_regions = max(1, len(by_region))
            region_quota = max(2, min(12, (target // 2) // num_regions + 1))
            region_keys = sorted(by_region.keys(), key=lambda rk: (-len(by_region[rk]), rk))
            for round_idx in range(region_quota):
                if len(selected) >= target:
                    break
                for rk in region_keys:
                    if len(selected) >= target:
                        break
                    bucket = by_region[rk]
                    if round_idx < len(bucket):
                        rec = bucket[round_idx]
                        rid = rec.canonicalId or rec.mediaKey
                        if rid not in selected_ids:
                            _pick(rec)

            # Pass 2: Round-robin across primary genres with soft movie/series balance
            num_genres = max(1, len(by_genre))
            genre_cap = max(3, int(target * 0.25)) if num_genres >= 4 else target
            kind_soft_cap = max(1, int(target * 0.65)) if len(by_kind) >= 2 else target
            genre_keys = sorted(by_genre.keys(), key=lambda gk: (-len(by_genre[gk]), gk))
            genre_cursors: Dict[str, int] = {gk: 0 for gk in genre_keys}
            made_progress = True
            while len(selected) < target and made_progress:
                made_progress = False
                for gk in genre_keys:
                    if len(selected) >= target:
                        break
                    if genre_counts.get(gk, 0) >= genre_cap:
                        continue
                    bucket = by_genre[gk]
                    cur = genre_cursors[gk]
                    while cur < len(bucket):
                        cand = bucket[cur]
                        cur += 1
                        rid = cand.canonicalId or cand.mediaKey
                        if rid in selected_ids:
                            continue
                        if kind_counts.get(_kind(cand), 0) >= kind_soft_cap:
                            continue
                        _pick(cand)
                        made_progress = True
                        break
                    genre_cursors[gk] = cur

            # Pass 3: Fill remaining slots up to target in quality order
            if len(selected) < target:
                for rec in available_recs:
                    if len(selected) >= target:
                        break
                    rid = rec.canonicalId or rec.mediaKey
                    if rid not in selected_ids:
                        _pick(rec)

        serialized: List[Dict[str, Any]] = []
        kept_records: List[CatalogRecordV3] = []
        total_bytes = 256
        for rec in selected:
            if rec.embedding256:
                copy_rec = rec.model_copy(update={"embedding256": [round(float(v), 4) for v in rec.embedding256]})
            else:
                copy_rec = rec
            item_dict = copy_rec.model_dump(mode="json", exclude_none=True)
            item_bytes = len(_json.dumps(item_dict, separators=(",", ":")).encode("utf-8"))
            if total_bytes + item_bytes > max_bytes and copy_rec.embedding256:
                copy_rec = copy_rec.model_copy(update={"embedding256": None})
                item_dict = copy_rec.model_dump(mode="json", exclude_none=True)
                item_bytes = len(_json.dumps(item_dict, separators=(",", ":")).encode("utf-8"))
            if total_bytes + item_bytes > max_bytes:
                break
            serialized.append(item_dict)
            kept_records.append(copy_rec)
            total_bytes += item_bytes

        payload = {
            "version": 1,
            "updatedAtMs": _utc_now_ms(),
            "recordCount": len(serialized),
            "records": serialized,
        }
        return kept_records, payload

    def is_local_sqlite_backed(self) -> bool:
        db = self._get_db()
        return db is not None and callable(getattr(db, "sql_read", None))

    def get_catalog_scoring_index(
        self, *, include_unavailable: bool = False
    ) -> Optional[List[CatalogIndexEntry]]:
        """Returns a lightweight in-memory scoring index across the full catalog when local SQLite
        (or warm in-memory shards) is available. Returns None on cold remote Firestore so callers
        fall back to the 1-read `serving_pool` document."""
        now = time.monotonic()
        now_ms = _utc_now_ms()

        def _is_entry_available_or_retryable(e: CatalogIndexEntry) -> bool:
            return e.available or (e.unavailableRetryAfterMs > 0 and now_ms >= e.unavailableRetryAfterMs)

        with self._lock:
            if self._scoring_index is not None and now < self._scoring_index_exp:
                self._cache_hits += 1
                if include_unavailable:
                    return list(self._scoring_index)
                return [e for e in self._scoring_index if _is_entry_available_or_retryable(e)]
            if self._catalog_shards and now < self._catalog_cache_exp:
                self._cache_hits += 1
                entries = [
                    CatalogIndexEntry.from_record(rec)
                    for shard in self._catalog_shards.values()
                    for rec in shard.records.values()
                ]
                self._scoring_index = entries
                self._scoring_index_pos = {e.canonicalId: i for i, e in enumerate(entries)}
                self._scoring_index_exp = self._catalog_cache_exp
                if include_unavailable:
                    return list(entries)
                return [e for e in entries if _is_entry_available_or_retryable(e)]

        db = self._get_db()
        if db is None or not callable(getattr(db, "sql_read", None)):
            return None

        def _load_sqlite_index() -> Optional[List[CatalogIndexEntry]]:
            inner_now = time.monotonic()
            with self._lock:
                if self._scoring_index is not None and inner_now < self._scoring_index_exp:
                    return self._scoring_index
            catalog_col_name = f"{self._prefix}_ei_v3_catalog"
            shard_ids = [f"shard_{i:02d}" for i in range(CATALOG_SHARD_COUNT)]
            sid_ph = ",".join("?" for _ in shard_ids)
            shard_cols = [f"{catalog_col_name}/{sid}/records" for sid in shard_ids]
            placeholders = ",".join("?" for _ in shard_cols)
            loaded_entries: List[CatalogIndexEntry] = []
            cids_set: Set[str] = set()
            prov_map: Dict[str, str] = {}
            ext_map: Dict[str, str] = {}
            try:
                inline_items: List[Tuple[str, Dict[str, Any]]] = []
                per_record_entries: Dict[str, Tuple[CatalogIndexEntry, Dict[str, Any]]] = {}
                per_record_identities: Set[str] = set()
                redirect_map: Dict[str, str] = {}

                with self._sqlite_read_snapshot(db) as conn:
                    # Read shard manifests FIRST so concurrent inline -> per-record migrations appear in BOTH reads.
                    manifest_rows = conn.execute(
                        f"SELECT data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({sid_ph})",
                        [catalog_col_name, *shard_ids],
                    ).fetchall()
                    for (m_dj,) in manifest_rows:
                        try:
                            mdata = json.loads(m_dj)
                        except Exception:
                            continue
                        inline_map = mdata.get("records") if isinstance(mdata, dict) else None
                        if isinstance(inline_map, dict) and inline_map:
                            for ikey, ival in inline_map.items():
                                if isinstance(ival, dict):
                                    inline_items.append((ikey, ival))

                    # Read per-record subcollection docs SECOND; they always take precedence over inline entries.
                    rows = conn.execute(
                        f"SELECT doc_id, data_json FROM lb_docs WHERE collection IN ({placeholders})",
                        shard_cols,
                    ).fetchall()
                    for doc_id, dj in rows:
                        doc_id_str = str(doc_id or "").strip()
                        if doc_id_str:
                            per_record_identities.add(doc_id_str)
                        try:
                            raw = json.loads(dj)
                        except Exception:
                            continue
                        if isinstance(raw, dict):
                            raw_cid = str(raw.get("canonicalId") or "").strip()
                            raw_mk = str(raw.get("mediaKey") or "").strip()
                            if raw_cid:
                                per_record_identities.add(raw_cid)
                            if raw_mk:
                                per_record_identities.add(raw_mk)
                            entry = CatalogIndexEntry.from_raw_dict(raw)
                            if entry is not None:
                                per_record_entries[entry.canonicalId] = (entry, raw)
                                per_record_identities.add(entry.canonicalId)
                                if entry.mediaKey:
                                    per_record_identities.add(entry.mediaKey)

                    # Deduplicate inline entries against per-record identities, then check durable redirects.
                    candidate_inline: List[Tuple[str, Dict[str, Any]]] = []
                    for ikey, raw in inline_items:
                        raw_key, rec_cid, rec_mk = self._inline_entry_identities(ikey, raw)
                        if any(
                            cand and (cand in per_record_identities or _safe_doc_id(cand) in per_record_identities)
                            for cand in (raw_key, rec_cid, rec_mk)
                        ):
                            continue
                        candidate_inline.append((ikey, raw))

                    if candidate_inline:
                        cand_keys: Set[str] = set()
                        for ikey, raw in candidate_inline:
                            raw_key, rec_cid, rec_mk = self._inline_entry_identities(ikey, raw)
                            for cand in (raw_key, rec_cid, rec_mk):
                                if cand:
                                    cand_keys.add(cand)
                        if cand_keys:
                            redir_col_name = f"{self._prefix}_ei_v3_catalog_redirects"
                            doc_id_to_raw_keys: Dict[str, List[str]] = {}
                            for ck in cand_keys:
                                doc_id_to_raw_keys.setdefault(_safe_doc_id(ck), []).append(ck)
                            doc_ids = list(doc_id_to_raw_keys.keys())
                            for start in range(0, len(doc_ids), 200):
                                chunk = doc_ids[start : start + 200]
                                r_ph = ",".join("?" for _ in chunk)
                                rrows = conn.execute(
                                    f"SELECT doc_id, data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({r_ph})",
                                    [redir_col_name, *chunk],
                                ).fetchall()
                                for r_doc_id, r_dj in rrows:
                                    try:
                                        rdata = json.loads(r_dj)
                                    except Exception:
                                        continue
                                    if not isinstance(rdata, dict):
                                        continue
                                    target = str(rdata.get("redirectTo") or rdata.get("canonicalId") or "").strip()
                                    if not target:
                                        continue
                                    from_cid = str(rdata.get("fromCanonicalId") or "").strip()
                                    if from_cid:
                                        redirect_map[from_cid] = target
                                    for raw_k in doc_id_to_raw_keys.get(r_doc_id, ()):
                                        redirect_map[raw_k] = target

                merged_entries: Dict[str, Tuple[CatalogIndexEntry, Dict[str, Any]]] = {}
                for ikey, raw in candidate_inline:
                    if self._is_inline_entry_redirected(ikey, raw, redirect_map):
                        continue
                    entry = CatalogIndexEntry.from_raw_dict(raw)
                    if entry is not None and entry.canonicalId not in per_record_entries:
                        merged_entries[entry.canonicalId] = (entry, raw)
                merged_entries.update(per_record_entries)

                for entry, raw in merged_entries.values():
                    loaded_entries.append(entry)
                    cids_set.add(entry.canonicalId)
                    if entry.mediaKey:
                        prov_map[entry.mediaKey] = entry.canonicalId
                    for pmk in entry.providerMediaKeys:
                        prov_map[pmk] = entry.canonicalId
                    raw_imdb = str(raw.get("imdbId") or "").strip().lower()
                    if raw_imdb:
                        ext_map[f"imdb:{raw_imdb}"] = entry.canonicalId
                    raw_tmdb = str(raw.get("tmdbId") or "").strip().lower()
                    if raw_tmdb:
                        ext_map[f"tmdb:{raw_tmdb}"] = entry.canonicalId
            except Exception as exc:
                logger.warning("Failed building SQLite catalog scoring index: %s", type(exc).__name__)
                return None

            with self._lock:
                self._scoring_index = loaded_entries
                self._scoring_index_pos = {e.canonicalId: i for i, e in enumerate(loaded_entries)}
                self._scoring_index_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
                self._canonical_ids_set.update(cids_set)
                self._provider_to_canonical.update(prov_map)
                self._ext_id_to_canonical.update(ext_map)
                self._cache_misses += 1
            return loaded_entries

        entries = self._manifest_flight.do("sqlite_scoring_index", _load_sqlite_index)
        if entries is None:
            return None
        if include_unavailable:
            return list(entries)
        return [e for e in entries if _is_entry_available_or_retryable(e)]

    def get_catalog_records_by_ids(self, canonical_ids: Sequence[str]) -> Dict[str, CatalogRecordV3]:
        """Hydrates only the requested canonical IDs into full CatalogRecordV3 objects."""
        unique_ids = list(dict.fromkeys(cid.strip() for cid in canonical_ids if cid and cid.strip()))
        if not unique_ids:
            return {}

        now = time.monotonic()
        found: Dict[str, CatalogRecordV3] = {}
        missing: List[str] = []
        with self._lock:
            for cid in unique_ids:
                cached = self._point_record_cache.get(cid)
                if cached is not None and now < cached[1]:
                    found[cid] = cached[0]
                    continue
                if self._catalog_shards and now < self._catalog_cache_exp:
                    sid = _shard_id_for_media_key(cid)
                    shard = self._catalog_shards.get(sid)
                    rec = shard.records.get(cid) if shard is not None else None
                    if rec is not None:
                        found[cid] = rec
                        continue
                missing.append(cid)

        if not missing:
            return found

        db = self._get_db()
        if db is not None and callable(getattr(db, "sql_read", None)):
            try:
                per_record_docs_by_id: Dict[str, CatalogRecordV3] = {}
                per_record_raw_ids: Set[str] = set()
                cache_to_write: List[Tuple[str, CatalogRecordV3]] = []
                shard_cols = [f"{self._prefix}_ei_v3_catalog/shard_{i:02d}/records" for i in range(CATALOG_SHARD_COUNT)]
                col_ph = ",".join("?" for _ in shard_cols)
                redir_col_name = f"{self._prefix}_ei_v3_catalog_redirects"

                def _record_per_record_row(
                    rows_in: Sequence[Tuple[Any, Any]],
                ) -> None:
                    for doc_id, dj in rows_in:
                        doc_id_str = str(doc_id or "").strip()
                        if doc_id_str:
                            per_record_raw_ids.add(doc_id_str)
                        try:
                            raw_obj = json.loads(dj)
                        except Exception:
                            continue
                        if isinstance(raw_obj, dict):
                            raw_cid = str(raw_obj.get("canonicalId") or "").strip()
                            raw_mk = str(raw_obj.get("mediaKey") or "").strip()
                            if raw_cid:
                                per_record_raw_ids.add(raw_cid)
                            if raw_mk:
                                per_record_raw_ids.add(raw_mk)
                        try:
                            rec = CatalogRecordV3.model_validate(raw_obj)
                        except Exception:
                            continue
                        if doc_id_str:
                            per_record_docs_by_id[doc_id_str] = rec
                        if rec.canonicalId:
                            per_record_docs_by_id[rec.canonicalId] = rec
                            per_record_raw_ids.add(rec.canonicalId)
                        if rec.mediaKey:
                            per_record_docs_by_id[rec.mediaKey] = rec
                            per_record_raw_ids.add(rec.mediaKey)

                def _fetch_redirects_sql(conn_obj: Any, keys: Iterable[str]) -> Dict[str, str]:
                    clean_keys = list(dict.fromkeys(str(k).strip() for k in keys if k and str(k).strip()))
                    if not clean_keys:
                        return {}
                    did_to_keys: Dict[str, List[str]] = {}
                    for ck in clean_keys:
                        did_to_keys.setdefault(_safe_doc_id(ck), []).append(ck)
                    dids = list(did_to_keys.keys())
                    rmap: Dict[str, str] = {}
                    for start in range(0, len(dids), 200):
                        chunk = dids[start : start + 200]
                        r_ph = ",".join("?" for _ in chunk)
                        rrows = conn_obj.execute(
                            f"SELECT doc_id, data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({r_ph})",
                            [redir_col_name, *chunk],
                        ).fetchall()
                        for r_doc_id, r_dj in rrows:
                            try:
                                rdata = json.loads(r_dj)
                            except Exception:
                                continue
                            if not isinstance(rdata, dict):
                                continue
                            target = str(rdata.get("redirectTo") or rdata.get("canonicalId") or "").strip()
                            if not target:
                                continue
                            from_cid = str(rdata.get("fromCanonicalId") or "").strip()
                            if from_cid:
                                rmap[from_cid] = target
                            for rk in did_to_keys.get(str(r_doc_id), ()):
                                rmap[rk] = target
                    return rmap

                def _resolve_chains_sql(
                    conn_obj: Any,
                    start_ids: Iterable[str],
                    *,
                    max_hops: int = 16,
                ) -> Tuple[Dict[str, str], Dict[str, str], Set[str]]:
                    starts = list(dict.fromkeys(str(s).strip() for s in start_ids if s and str(s).strip()))
                    if not starts:
                        return {}, {}, set()
                    rmap: Dict[str, str] = {}
                    queried: Set[str] = set()
                    frontier = list(starts)
                    for _ in range(max_hops + 1):
                        if not frontier:
                            break
                        queried.update(frontier)
                        fetched = _fetch_redirects_sql(conn_obj, frontier)
                        if not fetched:
                            break
                        rmap.update(fetched)
                        next_frontier: List[str] = []
                        for t in fetched.values():
                            if t and t not in queried:
                                next_frontier.append(t)
                        frontier = list(dict.fromkeys(next_frontier))
                    targets: Dict[str, str] = {}
                    unresolved: Set[str] = set()
                    for s in starts:
                        cur = s
                        visited: Set[str] = {cur}
                        hit_problem = False
                        reached_terminal = False
                        for _ in range(max_hops):
                            nxt = str(rmap.get(cur) or "").strip()
                            if not nxt or nxt == cur:
                                if cur in queried:
                                    reached_terminal = True
                                else:
                                    hit_problem = True
                                break
                            if nxt in visited:
                                hit_problem = True
                                break
                            visited.add(nxt)
                            cur = nxt
                        if not reached_terminal and not hit_problem:
                            nxt = str(rmap.get(cur) or "").strip()
                            if cur in queried and (not nxt or nxt == cur):
                                reached_terminal = True
                            else:
                                hit_problem = True
                        targets[s] = cur
                        if hit_problem or not reached_terminal:
                            unresolved.add(s)
                    return rmap, targets, unresolved

                # Run ALL SQLite hydration queries inside ONE explicit read transaction snapshot.
                with self._sqlite_read_snapshot(db) as conn:
                    # Resolve redirects for ALL requested IDs FIRST before querying or caching any per-record doc.
                    rmap, resolved_targets, cycled_keys = _resolve_chains_sql(conn, missing)

                    def _lookup_per_record(ident: str) -> Optional[CatalogRecordV3]:
                        if not ident:
                            return None
                        return (
                            per_record_docs_by_id.get(ident)
                            or per_record_docs_by_id.get(_safe_doc_id(ident))
                        )

                    def _has_per_record(ident: str) -> bool:
                        return bool(ident) and (
                            ident in per_record_raw_ids or _safe_doc_id(ident) in per_record_raw_ids
                        )

                    def _cache_if_not_redirected(key: str, rec_obj: CatalogRecordV3) -> None:
                        if not key or key in rmap or key in cycled_keys:
                            return
                        key_tgt = resolved_targets.get(key, key)
                        if key_tgt and key_tgt != key:
                            return
                        rec_cid = (rec_obj.canonicalId or "").strip()
                        if rec_cid:
                            if rec_cid in rmap or rec_cid in cycled_keys:
                                return
                            rec_cid_tgt = resolved_targets.get(rec_cid, rec_cid)
                            if rec_cid_tgt and rec_cid_tgt != rec_cid:
                                return
                        rec_mk = (rec_obj.mediaKey or "").strip()
                        if rec_mk:
                            if rec_mk in cycled_keys:
                                return
                            if rec_mk in rmap and rec_mk not in resolved_targets:
                                return
                            rec_mk_tgt = resolved_targets.get(rec_mk, rec_mk)
                            if rec_mk_tgt and rec_mk_tgt != rec_mk and rec_mk_tgt != rec_cid:
                                return
                        cache_to_write.append((key, rec_obj))

                    active_missing = [cid for cid in missing if cid not in cycled_keys]
                    target_ids = list(dict.fromkeys(resolved_targets.get(cid, cid) for cid in active_missing))

                    def _fetch_per_record_batch(ids_to_fetch: Iterable[str]) -> None:
                        clean_ids = list(
                            dict.fromkeys(
                                str(tid).strip()
                                for tid in ids_to_fetch
                                if tid and str(tid).strip() and not _has_per_record(str(tid).strip())
                            )
                        )
                        if not clean_ids:
                            return
                        by_shard_col: Dict[str, List[str]] = {}
                        for tid in clean_ids:
                            sid = _shard_id_for_media_key(tid)
                            col = f"{self._prefix}_ei_v3_catalog/{sid}/records"
                            by_shard_col.setdefault(col, []).append(_safe_doc_id(tid))
                        for col, doc_ids in by_shard_col.items():
                            unique_dids = list(dict.fromkeys(doc_ids))
                            for start in range(0, len(unique_dids), 200):
                                chunk = unique_dids[start : start + 200]
                                placeholders = ",".join("?" for _ in chunk)
                                rows = conn.execute(
                                    f"SELECT doc_id, data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({placeholders})",
                                    [col, *chunk],
                                ).fetchall()
                                _record_per_record_row(rows)
                        # Fallback only for IDs not yet found under their canonical shard.
                        unfound = [tid for tid in clean_ids if not _has_per_record(tid)]
                        if unfound:
                            ut_dids = list(dict.fromkeys(_safe_doc_id(tid) for tid in unfound))
                            for start in range(0, len(ut_dids), 200):
                                chunk = ut_dids[start : start + 200]
                                id_ph = ",".join("?" for _ in chunk)
                                rows = conn.execute(
                                    f"SELECT doc_id, data_json FROM lb_docs WHERE collection IN ({col_ph}) AND doc_id IN ({id_ph})",
                                    [*shard_cols, *chunk],
                                ).fetchall()
                                _record_per_record_row(rows)

                    _fetch_per_record_batch(target_ids)

                    # Boundedly resolve redirects on BOTH canonicalId and mediaKey of fetched per-record docs.
                    max_pr_hops = 16
                    for _hop in range(max_pr_hops + 1):
                        pending_ids: List[str] = []
                        for pr_rec in list(per_record_docs_by_id.values()):
                            pr_cid = (pr_rec.canonicalId or "").strip()
                            pr_mk = (pr_rec.mediaKey or "").strip()
                            if pr_cid and pr_cid not in resolved_targets and pr_cid not in cycled_keys:
                                pending_ids.append(pr_cid)
                            if pr_mk and pr_mk not in resolved_targets and pr_mk not in cycled_keys:
                                pending_ids.append(pr_mk)
                        pending_ids = list(dict.fromkeys(pending_ids))
                        if not pending_ids:
                            break
                        e_rmap, e_targets, e_cycled = _resolve_chains_sql(conn, pending_ids, max_hops=max_pr_hops)
                        rmap.update(e_rmap)
                        resolved_targets.update(e_targets)
                        cycled_keys.update(e_cycled)
                        next_targets = list(dict.fromkeys(
                            t
                            for ident in pending_ids
                            if ident not in cycled_keys
                            for t in (resolved_targets.get(ident, ident),)
                            if t and t != ident and not _has_per_record(t)
                        ))
                        if not next_targets:
                            break
                        _fetch_per_record_batch(next_targets)

                    def _follow_verified_per_record(req_cid: str) -> Tuple[Optional[CatalogRecordV3], bool, Optional[str]]:
                        """Validates a per-record doc chain (canonicalId AND mediaKey) up to max_pr_hops."""
                        if req_cid and req_cid not in resolved_targets and req_cid not in cycled_keys:
                            e_rmap, e_targets, e_cycled = _resolve_chains_sql(conn, [req_cid], max_hops=max_pr_hops)
                            rmap.update(e_rmap)
                            resolved_targets.update(e_targets)
                            cycled_keys.update(e_cycled)
                        cur_target = resolved_targets.get(req_cid, req_cid)
                        if not cur_target or req_cid in cycled_keys or cur_target in cycled_keys:
                            return None, True, None
                        if not _has_per_record(cur_target):
                            return None, False, (cur_target if cur_target != req_cid else None)

                        visited_ids: Set[str] = {req_cid, cur_target}
                        for _hop in range(max_pr_hops + 1):
                            pr_rec = _lookup_per_record(cur_target)
                            if pr_rec is None:
                                return None, True, None
                            pr_cid = (pr_rec.canonicalId or "").strip()
                            pr_mk = (pr_rec.mediaKey or "").strip()
                            if not pr_cid and not pr_mk:
                                return pr_rec, False, None
                            missing_idents = [
                                ident
                                for ident in dict.fromkeys(x for x in (pr_cid, pr_mk) if x)
                                if ident not in resolved_targets and ident not in cycled_keys
                            ]
                            if missing_idents:
                                e_rmap, e_targets, e_cycled = _resolve_chains_sql(conn, missing_idents, max_hops=max_pr_hops)
                                rmap.update(e_rmap)
                                resolved_targets.update(e_targets)
                                cycled_keys.update(e_cycled)
                            if (pr_cid and pr_cid in cycled_keys) or (pr_mk and pr_mk in cycled_keys):
                                return None, True, None
                            cid_tgt = resolved_targets.get(pr_cid, pr_cid) if pr_cid else ""
                            mk_tgt = resolved_targets.get(pr_mk, pr_mk) if pr_mk else ""
                            cid_redir = bool(pr_cid and cid_tgt and cid_tgt != pr_cid)
                            mk_redir = bool(pr_mk and mk_tgt and mk_tgt != pr_mk and mk_tgt != pr_cid)
                            if (pr_cid and not cid_tgt) or (pr_mk and not mk_tgt):
                                return None, True, None
                            if not cid_redir and not mk_redir:
                                return pr_rec, False, None
                            if cid_redir and mk_redir and cid_tgt != mk_tgt:
                                return None, True, None
                            next_tgt = cid_tgt if cid_redir else mk_tgt
                            if not next_tgt or next_tgt in cycled_keys:
                                return None, True, None
                            if next_tgt in visited_ids or _hop >= max_pr_hops:
                                return None, True, None
                            if pr_cid:
                                visited_ids.add(pr_cid)
                            if pr_mk:
                                visited_ids.add(pr_mk)
                            visited_ids.add(next_tgt)
                            if not _has_per_record(next_tgt):
                                _fetch_per_record_batch([next_tgt])
                            if not _has_per_record(next_tgt):
                                return None, True, next_tgt
                            cur_target = next_tgt
                        return None, True, None

                    # Populate found/cache only from verified non-redirected per-record targets.
                    blocked_by_pr: Set[str] = set()
                    pr_inline_redirect_targets: Dict[str, str] = {}
                    for req_cid in active_missing:
                        pr_rec, blocked, inline_tgt = _follow_verified_per_record(req_cid)
                        if pr_rec is not None:
                            found[req_cid] = pr_rec
                            if pr_rec.canonicalId:
                                found[pr_rec.canonicalId] = pr_rec
                                _cache_if_not_redirected(pr_rec.canonicalId, pr_rec)
                        elif blocked:
                            blocked_by_pr.add(req_cid)
                            if inline_tgt:
                                pr_inline_redirect_targets[req_cid] = inline_tgt

                    still_missing = [cid for cid in active_missing if cid not in found and cid not in blocked_by_pr]
                    if still_missing or pr_inline_redirect_targets:
                            catalog_col_name = f"{self._prefix}_ei_v3_catalog"
                            shard_ids = [f"shard_{i:02d}" for i in range(CATALOG_SHARD_COUNT)]
                            sid_ph = ",".join("?" for _ in shard_ids)
                            manifest_rows = conn.execute(
                                f"SELECT doc_id, data_json FROM lb_docs WHERE collection = ? AND doc_id IN ({sid_ph})",
                                [catalog_col_name, *shard_ids],
                            ).fetchall()
                            still_missing_set = set(still_missing)
                            all_inline_entries: List[Tuple[str, Dict[str, Any], str, str, str]] = []
                            inline_by_ident: Dict[str, List[int]] = {}
                            matched_inline: List[Tuple[str, Dict[str, Any], str, str, str, List[str]]] = []
                            check_redirect_keys: Set[str] = set(still_missing_set) | set(pr_inline_redirect_targets.values())
                            for _m_doc_id, m_dj in manifest_rows:
                                try:
                                    mdata = json.loads(m_dj)
                                except Exception:
                                    continue
                                inline_map = mdata.get("records") if isinstance(mdata, dict) else None
                                if not isinstance(inline_map, dict) or not inline_map:
                                    continue
                                for ikey, ival in inline_map.items():
                                    if not isinstance(ival, dict):
                                        continue
                                    raw_key, rec_cid, rec_mk = self._inline_entry_identities(ikey, ival)
                                    entry_idx = len(all_inline_entries)
                                    all_inline_entries.append((ikey, ival, raw_key, rec_cid, rec_mk))
                                    for cand in dict.fromkeys(c for c in (raw_key, rec_cid, rec_mk) if c):
                                        inline_by_ident.setdefault(cand, []).append(entry_idx)
                                    matched_cids = [
                                        cand
                                        for cand in (raw_key, rec_cid, rec_mk)
                                        if cand and cand in still_missing_set
                                    ]
                                    if not matched_cids:
                                        continue
                                    matched_inline.append((ikey, ival, raw_key, rec_cid, rec_mk, matched_cids))
                                    for cand in (raw_key, rec_cid, rec_mk):
                                        if cand:
                                            check_redirect_keys.add(cand)

                            unchecked_inline_keys = [
                                k for k in check_redirect_keys
                                if k and k not in resolved_targets and k not in cycled_keys
                            ]
                            if unchecked_inline_keys:
                                i_rmap, i_targets, i_cycled = _resolve_chains_sql(conn, unchecked_inline_keys)
                                rmap.update(i_rmap)
                                resolved_targets.update(i_targets)
                                cycled_keys.update(i_cycled)

                            # Discover any inline-only redirect targets and resolve redirects on their
                            # identities within the same SQLite read snapshot.
                            target_inline_indices: Set[int] = set()
                            extra_redirect_keys: Set[str] = set()
                            for req_cid in still_missing:
                                if req_cid in cycled_keys:
                                    continue
                                tgt = resolved_targets.get(req_cid, req_cid)
                                if tgt and tgt != req_cid:
                                    for tidx in inline_by_ident.get(tgt, ()):
                                        if tidx not in target_inline_indices:
                                            target_inline_indices.add(tidx)
                                            _tikey, _tival, traw, tcid, tmk = all_inline_entries[tidx]
                                            for tcand in (traw, tcid, tmk):
                                                if tcand and tcand not in resolved_targets and tcand not in cycled_keys:
                                                    extra_redirect_keys.add(tcand)
                            for tgt in pr_inline_redirect_targets.values():
                                if tgt and tgt not in cycled_keys:
                                    for tidx in inline_by_ident.get(tgt, ()):
                                        if tidx not in target_inline_indices:
                                            target_inline_indices.add(tidx)
                                            _tikey, _tival, traw, tcid, tmk = all_inline_entries[tidx]
                                            for tcand in (traw, tcid, tmk):
                                                if tcand and tcand not in resolved_targets and tcand not in cycled_keys:
                                                    extra_redirect_keys.add(tcand)
                            for _ikey, _ival, raw_key, rec_cid, rec_mk, _mcids in matched_inline:
                                for cand in (raw_key, rec_cid, rec_mk):
                                    if cand and cand not in cycled_keys:
                                        tgt = resolved_targets.get(cand, cand)
                                        if tgt and tgt != cand and tgt != rec_cid:
                                            for tidx in inline_by_ident.get(tgt, ()):
                                                if tidx not in target_inline_indices:
                                                    target_inline_indices.add(tidx)
                                                    _tikey, _tival, traw, tcid, tmk = all_inline_entries[tidx]
                                                    for tcand in (traw, tcid, tmk):
                                                        if tcand and tcand not in resolved_targets and tcand not in cycled_keys:
                                                            extra_redirect_keys.add(tcand)
                            if extra_redirect_keys:
                                e_rmap, e_targets, e_cycled = _resolve_chains_sql(conn, extra_redirect_keys)
                                rmap.update(e_rmap)
                                resolved_targets.update(e_targets)
                                cycled_keys.update(e_cycled)

                            # Check whether a per-record doc already exists for ANY identity of any matched
                            # inline record, any inline redirect target, OR any resolved redirect target
                            # (same snapshot).
                            per_record_probe_ids: Set[str] = set()
                            for _ikey, _ival, raw_key, rec_cid, rec_mk, _mcids in matched_inline:
                                for cand in (raw_key, rec_cid, rec_mk):
                                    if cand:
                                        per_record_probe_ids.add(cand)
                            for tidx in target_inline_indices:
                                _tikey, _tival, traw, tcid, tmk = all_inline_entries[tidx]
                                for cand in (traw, tcid, tmk):
                                    if cand:
                                        per_record_probe_ids.add(cand)
                            for req_cid in still_missing:
                                tgt = resolved_targets.get(req_cid, req_cid)
                                if tgt and tgt != req_cid and req_cid not in cycled_keys:
                                    per_record_probe_ids.add(tgt)
                            for tgt in pr_inline_redirect_targets.values():
                                if tgt and tgt not in cycled_keys:
                                    per_record_probe_ids.add(tgt)
                            for _ikey, _ival, raw_key, rec_cid, rec_mk, _mcids in matched_inline:
                                for cand in (raw_key, rec_cid, rec_mk):
                                    if cand and cand not in cycled_keys:
                                        tgt = resolved_targets.get(cand, cand)
                                        if tgt:
                                            per_record_probe_ids.add(tgt)

                            if per_record_probe_ids:
                                probe_dids = list(dict.fromkeys(_safe_doc_id(p) for p in per_record_probe_ids))
                                probe_raws = list(dict.fromkeys(per_record_probe_ids))
                                # Chunk by 200 (safe under SQLite parameter limit: 8 + 200 + 200 + 200 = 608).
                                for start in range(0, max(len(probe_dids), len(probe_raws)), 200):
                                    did_chunk = probe_dids[start : start + 200]
                                    raw_chunk = probe_raws[start : start + 200]
                                    clauses: List[str] = []
                                    params: List[Any] = [*shard_cols]
                                    if did_chunk:
                                        id_ph = ",".join("?" for _ in did_chunk)
                                        clauses.append(f"doc_id IN ({id_ph})")
                                        params.extend(did_chunk)
                                    if raw_chunk:
                                        raw_ph = ",".join("?" for _ in raw_chunk)
                                        clauses.append(f"json_extract(data_json, '$.canonicalId') IN ({raw_ph})")
                                        params.extend(raw_chunk)
                                        clauses.append(f"json_extract(data_json, '$.mediaKey') IN ({raw_ph})")
                                        params.extend(raw_chunk)
                                    if clauses:
                                        where_probe = " OR ".join(clauses)
                                        prows = conn.execute(
                                            f"SELECT doc_id, data_json FROM lb_docs WHERE collection IN ({col_ph}) AND ({where_probe})",
                                            params,
                                        ).fetchall()
                                        _record_per_record_row(prows)

                            def _resolve_inline_target(
                                target_id: str,
                                _seen: Optional[Set[str]] = None,
                            ) -> Optional[CatalogRecordV3]:
                                seen_targets = set(_seen) if _seen else set()
                                if not target_id or target_id in seen_targets or len(seen_targets) > max_pr_hops:
                                    return None
                                seen_targets.add(target_id)
                                if target_id not in resolved_targets and target_id not in cycled_keys:
                                    e_rmap, e_targets, e_cycled = _resolve_chains_sql(conn, [target_id], max_hops=max_pr_hops)
                                    rmap.update(e_rmap)
                                    resolved_targets.update(e_targets)
                                    cycled_keys.update(e_cycled)
                                if target_id in cycled_keys:
                                    return None
                                if not _has_per_record(target_id):
                                    _fetch_per_record_batch([target_id])
                                if _has_per_record(target_id):
                                    pr_rec, blocked, inline_tgt = _follow_verified_per_record(target_id)
                                    if pr_rec is not None:
                                        return pr_rec
                                    if blocked and inline_tgt and inline_tgt not in seen_targets:
                                        return _resolve_inline_target(inline_tgt, seen_targets)
                                    return None
                                for tidx in inline_by_ident.get(target_id, ()):
                                    _tikey, tival, traw, tcid, tmk = all_inline_entries[tidx]
                                    tidents = tuple(c for c in (traw, tcid, tmk) if c)
                                    unres_tidents = [
                                        c for c in tidents if c not in resolved_targets and c not in cycled_keys
                                    ]
                                    if unres_tidents:
                                        e_rmap, e_targets, e_cycled = _resolve_chains_sql(
                                            conn, unres_tidents, max_hops=max_pr_hops
                                        )
                                        rmap.update(e_rmap)
                                        resolved_targets.update(e_targets)
                                        cycled_keys.update(e_cycled)
                                    t_invalid = False
                                    for cand in tidents:
                                        if cand in cycled_keys:
                                            t_invalid = True
                                            break
                                        ctgt = resolved_targets.get(cand, cand)
                                        if ctgt and ctgt != cand and ctgt != tcid:
                                            t_invalid = True
                                            break
                                    if t_invalid:
                                        continue
                                    pr_cands = [cand for cand in tidents if _has_per_record(cand)]
                                    if pr_cands:
                                        for cand in pr_cands:
                                            pr_rec, blocked, inline_tgt = _follow_verified_per_record(cand)
                                            if pr_rec is not None:
                                                return pr_rec
                                            if blocked and inline_tgt and inline_tgt not in seen_targets:
                                                fb_rec = _resolve_inline_target(inline_tgt, seen_targets)
                                                if fb_rec is not None:
                                                    return fb_rec
                                        continue
                                    try:
                                        return CatalogRecordV3.model_validate(tival)
                                    except Exception:
                                        continue
                                return None

                            # First satisfy any requested ID whose redirect resolves to an existing
                            # per-record doc (preferred) or valid inline-only record.
                            for req_cid in still_missing:
                                if req_cid in cycled_keys:
                                    continue
                                tgt = resolved_targets.get(req_cid, req_cid)
                                if tgt and tgt != req_cid:
                                    tgt_rec = _resolve_inline_target(tgt)
                                    if tgt_rec is not None:
                                        found[req_cid] = tgt_rec
                                        if tgt_rec.canonicalId:
                                            found[tgt_rec.canonicalId] = tgt_rec
                                            _cache_if_not_redirected(tgt_rec.canonicalId, tgt_rec)
                            for req_cid, tgt in pr_inline_redirect_targets.items():
                                tgt_rec = _resolve_inline_target(tgt)
                                if tgt_rec is not None:
                                    found[req_cid] = tgt_rec
                                    if tgt_rec.canonicalId:
                                        found[tgt_rec.canonicalId] = tgt_rec
                                        _cache_if_not_redirected(tgt_rec.canonicalId, tgt_rec)

                            # Evaluate matched inline records:
                            # 1) Validate cycles and redirect targets BEFORE per-record precedence.
                            # 2) Prefer per-record docs over stale inline entries.
                            # 3) Never cache under a redirected alias key (only under canonicalId).
                            for _ikey, ival, raw_key, rec_cid, rec_mk, matched_cids in matched_inline:
                                idents = tuple(c for c in (raw_key, rec_cid, rec_mk) if c)
                                has_cycle = False
                                is_redirected = False
                                redir_target_rec: Optional[CatalogRecordV3] = None
                                for cand in idents:
                                    if cand in cycled_keys:
                                        has_cycle = True
                                        is_redirected = True
                                        break
                                    tgt = resolved_targets.get(cand, cand)
                                    if tgt and tgt != cand and tgt != rec_cid:
                                        is_redirected = True
                                        if redir_target_rec is None:
                                            redir_target_rec = _resolve_inline_target(tgt)

                                if has_cycle or is_redirected:
                                    if not has_cycle and redir_target_rec is not None:
                                        for mc in dict.fromkeys(matched_cids):
                                            if mc not in found:
                                                found[mc] = redir_target_rec
                                        if redir_target_rec.canonicalId:
                                            found.setdefault(redir_target_rec.canonicalId, redir_target_rec)
                                            _cache_if_not_redirected(redir_target_rec.canonicalId, redir_target_rec)
                                    continue

                                pr_cands = [cand for cand in idents if _has_per_record(cand)]
                                if pr_cands:
                                    verified_pr: Optional[CatalogRecordV3] = None
                                    for cand in pr_cands:
                                        pr_rec, blocked, inline_tgt = _follow_verified_per_record(cand)
                                        if pr_rec is not None:
                                            verified_pr = pr_rec
                                            break
                                        if blocked and inline_tgt:
                                            fb_rec = _resolve_inline_target(inline_tgt)
                                            if fb_rec is not None:
                                                verified_pr = fb_rec
                                                break
                                    if verified_pr is not None:
                                        for mc in dict.fromkeys(matched_cids):
                                            if mc not in found:
                                                found[mc] = verified_pr
                                        if verified_pr.canonicalId:
                                            found.setdefault(verified_pr.canonicalId, verified_pr)
                                            _cache_if_not_redirected(verified_pr.canonicalId, verified_pr)
                                    continue

                                try:
                                    rec = CatalogRecordV3.model_validate(ival)
                                except Exception:
                                    continue
                                for matched_cid in dict.fromkeys(matched_cids):
                                    if matched_cid not in found:
                                        found[matched_cid] = rec
                                        _cache_if_not_redirected(matched_cid, rec)
                                if rec.canonicalId:
                                    found.setdefault(rec.canonicalId, rec)
                                    _cache_if_not_redirected(rec.canonicalId, rec)

                if cache_to_write:
                    with self._lock:
                        for c_key, c_rec in cache_to_write:
                            self._cache_point_record_locked(c_key, c_rec)
                return found
            except Exception as exc:
                logger.warning("Batched SQLite catalog record fetch failed: %s", type(exc).__name__)

        for cid in missing:
            rec = self.resolve_catalog_record(cid)
            if rec is not None:
                found[cid] = rec
        return found

    def get_catalog_serving_pool(self, *, include_unavailable: bool = False) -> List[CatalogRecordV3]:
        """Returns compact serving catalog candidates via 1-read persisted pool doc (no 8-shard full scan)."""
        from firestore_telemetry import record_firestore_op

        now = time.monotonic()
        with self._lock:
            if self._catalog_shards and now < self._catalog_cache_exp:
                self._cache_hits += 1
                out: List[CatalogRecordV3] = []
                for shard in self._catalog_shards.values():
                    for rec in shard.records.values():
                        if include_unavailable or rec.available:
                            out.append(rec)
                return out
            if self._serving_pool_records is not None and now < self._serving_pool_cache_exp:
                self._cache_hits += 1
                if include_unavailable:
                    return list(self._serving_pool_records)
                return [r for r in self._serving_pool_records if r.available]
            if now < self._catalog_quota_backoff_until:
                self._cache_hits += 1
                pool_ref_list = self._serving_pool_records or []
                if include_unavailable:
                    return list(pool_ref_list)
                return [r for r in pool_ref_list if r.available]
            self._cache_misses += 1

        db = self._require_db()
        if db is None:
            return self.list_all_catalog_records(include_unavailable=include_unavailable)

        pool_ref = self._catalog_col(db).document("serving_pool")
        try:
            snap = pool_ref.get()
            with self._lock:
                self._fs_reads += 1
                self._fs_point_reads += 1
            record_firestore_op(
                repository="ei_v3",
                collection="ei_v3_catalog_serving_pool",
                op_type="read",
                count=1,
            )
            if getattr(snap, "exists", False):
                data = snap.to_dict() if hasattr(snap, "to_dict") else None
                raw_recs = data.get("records") if isinstance(data, dict) else None
                if isinstance(raw_recs, list):
                    parsed: List[CatalogRecordV3] = []
                    for item in raw_recs:
                        if isinstance(item, dict):
                            try:
                                parsed.append(CatalogRecordV3.model_validate(item))
                            except Exception:
                                continue
                    with self._lock:
                        self._serving_pool_records = parsed
                        self._serving_pool_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
                        self._catalog_quota_backoff_until = 0.0
                    if include_unavailable:
                        return list(parsed)
                    return [r for r in parsed if r.available]
        except Exception as exc:
            if _is_quota_or_rate_error(exc):
                with self._lock:
                    self._fs_quota_errors += 1
                    self._catalog_quota_backoff_until = time.monotonic() + 120.0
                    self._serving_pool_cache_exp = time.monotonic() + 120.0
                pool_ref_list = self._serving_pool_records or []
                if include_unavailable:
                    return list(pool_ref_list)
                return [r for r in pool_ref_list if r.available]
            logger.warning("Failed reading catalog serving_pool: %s", type(exc).__name__)

        # One-time bootstrap if serving_pool does not exist yet: load shards once and persist serving_pool
        shards = self._load_catalog_shards()
        pool_records, pool_payload = self._build_serving_pool_payload(shards)
        if pool_records:
            try:
                pool_ref.set(pool_payload, merge=False)
                with self._lock:
                    self._fs_writes += 1
            except Exception as write_exc:
                logger.debug("Best-effort serving_pool bootstrap write skipped: %s", type(write_exc).__name__)
        with self._lock:
            self._serving_pool_records = [r.model_copy(deep=True) for r in pool_records]
            self._serving_pool_cache_exp = time.monotonic() + CATALOG_CACHE_TTL_SEC
        if include_unavailable:
            return [rec.model_copy(deep=True) for s in shards.values() for rec in s.records.values()]
        return [r.model_copy(deep=True) for r in pool_records]

    def list_all_catalog_records(self, *, include_unavailable: bool = False) -> List[CatalogRecordV3]:
        shards = self._load_catalog_shards()
        out: List[CatalogRecordV3] = []
        for shard in shards.values():
            for rec in shard.records.values():
                if include_unavailable or rec.available:
                    out.append(rec)
        return out

    def list_catalog_records_paginated(
        self,
        *,
        include_unavailable: bool = False,
        offset: int = 0,
        limit: int = 100,
    ) -> Tuple[List[CatalogRecordV3], int, Optional[int]]:
        """Deterministic bounded page slice over canonical catalog records."""
        all_recs = self.list_all_catalog_records(include_unavailable=include_unavailable)
        all_recs.sort(key=lambda r: (r.popularityScore, r.imdbRating or 0.0, r.canonicalId), reverse=True)
        total = len(all_recs)
        safe_offset = max(0, offset)
        safe_limit = max(1, min(500, limit))
        page = all_recs[safe_offset : safe_offset + safe_limit]
        next_offset = safe_offset + safe_limit if (safe_offset + safe_limit) < total else None
        return page, total, next_offset

    # ------------------------------------------------------------------
    # Catalog Sync State & Concurrency Lock
    # ------------------------------------------------------------------

    def get_catalog_sync_state(self, *, force_refresh: bool = False) -> CatalogIngestionStatusV3:
        now_mono = time.monotonic()
        if not force_refresh:
            with self._lock:
                if now_mono < self._catalog_sync_status_exp:
                    self._cache_hits += 1
                    return self._catalog_sync_status.model_copy(deep=True)
        db = self._require_db()
        if db is not None:
            from firestore_telemetry import (
                get_firestore_quota_retry_after,
                is_firestore_quota_error,
                trip_firestore_quota_breaker,
            )
            from storage.sqlite_firestore import is_sqlite_backend_enabled

            if not is_sqlite_backend_enabled() and get_firestore_quota_retry_after() > 0:
                with self._lock:
                    return self._catalog_sync_status.model_copy(deep=True)
            try:
                snap = self._catalog_col(db).document("sync_state").get()
                with self._lock:
                    self._fs_reads += 1
                    if getattr(snap, "exists", False) and isinstance(snap.to_dict(), dict):
                        self._catalog_sync_status = CatalogIngestionStatusV3.model_validate(snap.to_dict())
                    self._catalog_sync_status_exp = time.monotonic() + 15.0
            except Exception as exc:
                if is_firestore_quota_error(exc):
                    trip_firestore_quota_breaker(repository="ei_v3", collection="catalog_sync_state")
                logger.warning("Failed reading catalog sync_state: %s", type(exc).__name__)
        with self._lock:
            return self._catalog_sync_status.model_copy(deep=True)

    def save_catalog_sync_state(self, state: CatalogIngestionStatusV3) -> CatalogIngestionStatusV3:
        def save_progress(cur: CatalogIngestionStatusV3) -> Tuple[bool, CatalogIngestionStatusV3]:
            if cur.lockOwner != state.lockOwner or not cur.lockOwner:
                return False, cur
            return True, state.model_copy(update={"lockExpiresAtMs": cur.lockExpiresAtMs}, deep=True)

        updated, current = self._update_catalog_sync_lease(self._require_db(), _get_fb_firestore(), save_progress)
        if not updated:
            raise EiPersistenceError("Catalog sync lease was superseded before saving progress.")
        return current

    def try_acquire_catalog_sync_lock(self, owner_id: str, ttl_sec: float = 55.0) -> Tuple[bool, CatalogIngestionStatusV3]:
        now_ms = _utc_now_ms()
        db = self._require_db()
        fb_fs = _get_fb_firestore()

        def acquire(cur: CatalogIngestionStatusV3) -> Tuple[bool, CatalogIngestionStatusV3]:
            if cur.lockOwner and cur.lockOwner != owner_id and cur.lockExpiresAtMs > now_ms:
                return False, cur
            cur.lockOwner = owner_id
            cur.lockExpiresAtMs = now_ms + int(ttl_sec * 1000)
            cur.status = "RUNNING"
            cur.lastAttemptAtMs = now_ms
            return True, cur

        return self._update_catalog_sync_lease(db, fb_fs, acquire)

    def release_catalog_sync_lock(self, owner_id: str, final_state: Optional[CatalogIngestionStatusV3] = None) -> CatalogIngestionStatusV3:
        def release(cur: CatalogIngestionStatusV3) -> Tuple[bool, CatalogIngestionStatusV3]:
            if cur.lockOwner != owner_id:
                return False, cur
            state = (final_state or cur).model_copy(deep=True)
            state.lockOwner = ""
            state.lockExpiresAtMs = 0
            return True, state

        _, state = self._update_catalog_sync_lease(self._require_db(), _get_fb_firestore(), release)
        return state

    def _update_catalog_sync_lease(
        self,
        db: Any,
        fb_fs: Any,
        update: Callable[[CatalogIngestionStatusV3], Tuple[bool, CatalogIngestionStatusV3]],
    ) -> Tuple[bool, CatalogIngestionStatusV3]:
        if db is None:
            with self._lock:
                changed, state = update(self._catalog_sync_status.model_copy(deep=True))
                if changed:
                    self._catalog_sync_status = state.model_copy(deep=True)
                    self._catalog_sync_status_exp = time.monotonic() + 15.0
                return changed, state

        if not hasattr(db, "transaction") or not hasattr(fb_fs, "transactional"):
            raise EiPersistenceError("Persistent catalog sync leases require transactional storage.")
        sync_ref = self._catalog_col(db).document("sync_state")

        @fb_fs.transactional
        def apply(transaction: Any) -> Tuple[bool, CatalogIngestionStatusV3]:
            snap = sync_ref.get(transaction=transaction)
            cur = CatalogIngestionStatusV3.model_validate(snap.to_dict()) if snap.exists else CatalogIngestionStatusV3()
            changed, state = update(cur)
            if changed:
                transaction.set(sync_ref, state.model_dump(mode="json"), merge=False)
            return changed, state

        try:
            changed, state = apply(db.transaction())
        except Exception as exc:
            raise EiPersistenceError(f"Catalog sync lease transaction failed ({type(exc).__name__})") from exc
        with self._lock:
            self._fs_reads += 1
            if changed:
                self._fs_writes += 1
            self._catalog_sync_status = state.model_copy(deep=True)
            self._catalog_sync_status_exp = time.monotonic() + 15.0
        return changed, state

    def get_catalog_index_stats(
        self, *, sync_state: Optional[CatalogIngestionStatusV3] = None, cached_only: bool = False
    ) -> CatalogIndexStatsV3:
        with self._lock:
            warm_shards = dict(self._catalog_shards)
        if warm_shards:
            shards = warm_shards
            all_recs = [r for s in shards.values() for r in s.records.values()]
            total_records = len(all_recs)
            total_prov = sum(max(1, len(r.providers)) for r in all_recs)
            hydrated = sum(1 for r in all_recs if r.hydrationStatus in ("PARTIAL", "COMPLETE"))
            enriched = sum(1 for r in all_recs if r.enrichmentStatus == "COMPLETED")
            embedded = sum(1 for r in all_recs if r.embedding256 is not None)
            playable = sum(1 for r in all_recs if any(p.streamStatus == "PLAYABLE" for p in r.providers.values()))
            unavail = sum(1 for r in all_recs if not r.available)
            unknown_stream = sum(
                1
                for r in all_recs
                if r.available and not any(p.streamStatus == "PLAYABLE" for p in r.providers.values())
            )
            hyd_failures = sum(1 for r in all_recs if bool(r.lastHydrationError))
            emb_failures = sum(1 for r in all_recs if r.enrichmentStatus == "FAILED")
        else:
            if cached_only:
                with self._lock:
                    shards = dict(self._manifest_shards)
            else:
                shards = self._load_catalog_manifests_only()
            effective_sync_state = sync_state if sync_state is not None else self.get_catalog_sync_state()
            total_records = sum(max(s.recordCount, len(s.canonicalIds), len(s.records)) for s in shards.values())
            total_prov = sum(max(len(s.lookupIndex), s.recordCount) for s in shards.values())
            hydrated = 0
            enriched = int(getattr(effective_sync_state, "enrichedCompletedCount", 0) or 0)
            embedded = int(getattr(effective_sync_state, "embeddedCount", 0) or 0)
            playable = 0
            unavail = 0
            unknown_stream = 0
            hyd_failures = 0
            emb_failures = int(getattr(effective_sync_state, "enrichedFailedCount", 0) or 0)
        migrated_cnt = sum(1 for s in shards.values() if s.migratedToPerRecordDocs)
        with self._lock:
            return CatalogIndexStatsV3(
                shardCount=len(shards),
                totalRecords=total_records,
                totalProviderMappings=total_prov,
                hydratedRecords=hydrated,
                enrichedRecords=enriched,
                embeddedRecords=embedded,
                playableVerifiedRecords=playable,
                unavailableRecords=unavail,
                unknownStreamRecords=unknown_stream,
                hydrationFailures=hyd_failures,
                embeddingFailures=emb_failures,
                migratedShardCount=migrated_cnt,
                perRecordStorageActive=(migrated_cnt > 0 or total_records == 0),
                firestoreReads=self._fs_reads,
                firestoreWrites=self._fs_writes,
                inMemoryCacheHits=self._cache_hits,
                inMemoryCacheMisses=self._cache_misses,
            )

    # ------------------------------------------------------------------
    # Guest-to-Account Linking + Cascade Deletion
    # ------------------------------------------------------------------

    @staticmethod
    def _run_db_tx(db: Any, fb_fs: Any, fn: Callable[[Any], Any]) -> Any:
        if hasattr(db, "sql_transaction") and hasattr(db, "transaction"):
            with db.transaction() as tx:
                return fn(tx)
        if fb_fs is not None and hasattr(fb_fs, "transactional") and hasattr(db, "transaction"):
            @fb_fs.transactional
            def _wrapped(tx: Any) -> Any:
                return fn(tx)

            return _wrapped(db.transaction())
        raise RuntimeError("Database client does not support transactions")

    @staticmethod
    def _is_placeholder_profile(prof: Optional[UserUnderstandingProfileV3]) -> bool:
        if prof is None:
            return True
        if (prof.summaryNarrative or "").strip():
            return False
        if int(prof.lastSynthesizedAtMs or 0) > 0:
            return False
        if (prof.synthesizedByModel or "").strip():
            return False
        dict_fields = (
            prof.explicitPreferences,
            prof.inferredPreferences,
            prof.longTermInterests,
            prof.recentInterests,
            prof.negativePreferences,
            prof.storytellingStyles,
            prof.pacingPreferences,
            prof.moodPreferences,
            prof.creatorAffinities,
            prof.franchiseAffinities,
            prof.languagePreferences,
            prof.audioTrackPreferences,
            prof.subtitleLanguagePreferences,
            prof.negativeGenreAttribution,
            prof.originalLanguagePreferences,
            prof.productionCountryPreferences,
            prof.cinemaIndustryPreferences,
        )
        if any(bool(d) for d in dict_fields):
            return False
        if prof.emergingInterests:
            return False
        return True

    @classmethod
    def _merge_guest_profile_into_account(
        cls,
        guest_prof: UserUnderstandingProfileV3,
        current_acc_prof: Optional[UserUnderstandingProfileV3],
        account_scope: str,
        moved_events: int,
    ) -> UserUnderstandingProfileV3:
        if current_acc_prof is None or cls._is_placeholder_profile(current_acc_prof):
            merged = guest_prof.model_copy(deep=True)
            merged.scopeKey = account_scope
            merged.consentActive = True
            merged.dirty = True
            if current_acc_prof is not None:
                merged.dirtySignalCount = max(merged.dirtySignalCount, current_acc_prof.dirtySignalCount, moved_events)
                merged.totalSignalsProcessed = max(merged.totalSignalsProcessed, current_acc_prof.totalSignalsProcessed)
                merged.lastSignalAtMs = max(merged.lastSignalAtMs, current_acc_prof.lastSignalAtMs)
            else:
                merged.dirtySignalCount = max(merged.dirtySignalCount, moved_events)
            return merged

        merged = current_acc_prof.model_copy(deep=True)
        merged.scopeKey = account_scope
        merged.consentActive = True
        merged.dirty = True
        merged.dirtySignalCount = max(merged.dirtySignalCount, guest_prof.dirtySignalCount, moved_events)
        merged.totalSignalsProcessed = max(merged.totalSignalsProcessed, moved_events)
        merged.lastSignalAtMs = max(merged.lastSignalAtMs, guest_prof.lastSignalAtMs)
        imported_neg_keys: Set[str] = set()
        for field_name in (
            "explicitPreferences",
            "inferredPreferences",
            "longTermInterests",
            "recentInterests",
            "negativePreferences",
            "storytellingStyles",
            "pacingPreferences",
            "moodPreferences",
            "creatorAffinities",
            "franchiseAffinities",
            "languagePreferences",
            "audioTrackPreferences",
            "subtitleLanguagePreferences",
            "originalLanguagePreferences",
            "productionCountryPreferences",
            "cinemaIndustryPreferences",
        ):
            cur_map = dict(getattr(merged, field_name) or {})
            guest_map = getattr(guest_prof, field_name) or {}
            for k, v in guest_map.items():
                if k not in cur_map:
                    cur_map[k] = v.model_copy(deep=True) if hasattr(v, "model_copy") else v
                    if field_name == "negativePreferences":
                        imported_neg_keys.add(k)
            setattr(merged, field_name, cur_map)
        # Preserve account attribution entries; import guest attribution only for weights actually imported.
        cur_attr: Dict[str, Dict[str, float]] = {
            mk: dict(deltas)
            for mk, deltas in (merged.negativeGenreAttribution or {}).items()
            if isinstance(deltas, dict)
        }
        for mk, deltas in (guest_prof.negativeGenreAttribution or {}).items():
            if not isinstance(deltas, dict):
                continue
            existing_topics = cur_attr.get(mk)
            filtered = {
                topic: float(delta)
                for topic, delta in deltas.items()
                if topic in imported_neg_keys
                and float(delta) > 0.0
                and (existing_topics is None or topic not in existing_topics)
            }
            if filtered:
                if existing_topics is None:
                    cur_attr[mk] = filtered
                else:
                    existing_topics.update(filtered)
        merged.negativeGenreAttribution = cur_attr
        return merged

    def _stream_all_subcollection_snaps(self, col: Any, *, page_size: int = 400) -> List[Any]:
        """Reads all documents in a subcollection, using cursor pagination when supported."""
        snaps: List[Any] = []
        if hasattr(col, "order_by") and hasattr(col, "limit") and hasattr(col, "start_after"):
            last_snap: Any = None
            while True:
                q = col.order_by("__name__").limit(page_size)
                if last_snap is not None:
                    q = q.start_after(last_snap)
                page = list(q.stream())
                if not page:
                    break
                snaps.extend(page)
                if len(page) < page_size:
                    break
                last_snap = page[-1]
        else:
            snaps = list(col.stream())
        with self._lock:
            self._fs_reads += max(1, len(snaps)) if snaps else 1
        return snaps

    def link_guest_to_account_v3(self, guest_scope: str, account_scope: str) -> Dict[str, int]:
        """Migrates guest EI 3.0 consent, events, feedback, and profile context into the linked account cleanly."""
        if not guest_scope or not account_scope or guest_scope == account_scope:
            return {"movedEvents": 0, "movedFeedback": 0, "profileMerged": 0}

        # Cloud Personalization is unconditionally enabled for all scopes; preserve
        # explicit guest consent metadata when the destination account is unset.
        guest_consent = self.get_consent(guest_scope)
        acc_consent = self.get_consent(account_scope)
        if guest_consent.consentExplicitlySet and not acc_consent.consentExplicitlySet:
            self.set_consent(
                account_scope,
                ConsentUpdateRequestV3(
                    cloudPersonalizationConsent=True,
                    consentSource="guest_link_migration",
                    invalidateSnapshot=False,
                ),
            )

        db = self._require_db()
        fb_fs = _get_fb_firestore()
        supports_tx = (
            db is not None
            and hasattr(db, "transaction")
            and (hasattr(db, "sql_transaction") or (fb_fs is not None and hasattr(fb_fs, "transactional")))
        )

        guest_prof: Optional[UserUnderstandingProfileV3] = None
        initial_guest_prof_dump: Optional[Dict[str, Any]] = None
        if db is not None:
            try:
                g_snap = self._user_doc(db, guest_scope).get()
                with self._lock:
                    self._fs_reads += 1
                if getattr(g_snap, "exists", False):
                    g_data = g_snap.to_dict() if hasattr(g_snap, "to_dict") else None
                    if isinstance(g_data, dict) and isinstance(g_data.get("profile"), dict):
                        initial_guest_prof_dump = g_data["profile"]
                        guest_prof = UserUnderstandingProfileV3.model_validate(
                            {**initial_guest_prof_dump, "scopeKey": guest_scope}
                        )
            except Exception as exc:
                raise EiPersistenceError(f"Failed to read guest profile for link ({type(exc).__name__})") from exc
        else:
            guest_prof = self.get_profile(guest_scope)
            if guest_prof is not None:
                initial_guest_prof_dump = guest_prof.model_dump(mode="json")

        # Read ALL persisted guest events (paginated where supported) before migrating.
        guest_events: List[EiV3Event] = []
        acked_event_dumps: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        if db is not None:
            try:
                ev_snaps = self._stream_all_subcollection_snaps(self._events_col(db, guest_scope))
                for s in ev_snaps:
                    d = s.to_dict() if hasattr(s, "to_dict") else None
                    if isinstance(d, dict):
                        ev_obj = EiV3Event.model_validate(d)
                        guest_events.append(ev_obj)
                        ev_doc_id = str(getattr(s, "id", "") or _safe_doc_id(ev_obj.eventId))
                        acked_event_dumps[ev_doc_id] = (ev_obj.eventId, d)
                guest_events.sort(key=lambda e: e.createdAtMs)
            except Exception as exc:
                raise EiPersistenceError(f"Failed to read guest events for link ({type(exc).__name__})") from exc
        else:
            guest_events = self.list_recent_events(guest_scope, limit=MAX_EVENTS_PER_USER)
            for ev_obj in guest_events:
                acked_event_dumps[_safe_doc_id(ev_obj.eventId)] = (ev_obj.eventId, ev_obj.model_dump(mode="json"))

        moved_events = 0
        acked_event_ids: Set[str] = set()
        if guest_events:
            # Chunk to stay within Firestore transaction write limits (<=399 events + 1 profile doc).
            for start in range(0, len(guest_events), 350):
                chunk = guest_events[start : start + 350]
                acc, deduped, rejected, _, _ = self.ingest_events(account_scope, chunk)
                if rejected:
                    raise EiPersistenceError(
                        f"Guest event migration rejected {len(rejected)} event(s); refusing to delete guest source data"
                    )
                moved_events += len(acc)
                acked_event_ids.update(acc)
                acked_event_ids.update(deduped)
            expected_event_ids = {ev.eventId for ev in guest_events if ev.eventId.strip()}
            if not expected_event_ids.issubset(acked_event_ids):
                raise EiPersistenceError(
                    "Destination account did not acknowledge all guest events; refusing to delete guest source data"
                )

        # Read ALL persisted guest feedback records (never capped at 400).
        moved_feedback = 0
        acked_feedback_ids: Set[str] = set()
        guest_fb: List[FeedbackEventV3] = []
        acked_fb_dumps: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        if db is not None:
            try:
                fb_snaps = self._stream_all_subcollection_snaps(self._feedback_col(db, guest_scope))
                for s in fb_snaps:
                    d = s.to_dict() if hasattr(s, "to_dict") else None
                    if isinstance(d, dict):
                        fb_obj = FeedbackEventV3.model_validate(d)
                        guest_fb.append(fb_obj)
                        fb_doc_id = str(getattr(s, "id", "") or _safe_doc_id(fb_obj.feedbackId))
                        acked_fb_dumps[fb_doc_id] = (fb_obj.feedbackId, d)
            except Exception as exc:
                raise EiPersistenceError(f"Failed to read guest feedback for link ({type(exc).__name__})") from exc
        else:
            with self._lock:
                guest_fb = [v.model_copy(deep=True) for v in self._feedback_by_scope.get(guest_scope, {}).values()]
            for fb_obj in guest_fb:
                acked_fb_dumps[_safe_doc_id(fb_obj.feedbackId)] = (fb_obj.feedbackId, fb_obj.model_dump(mode="json"))

        if guest_fb:
            for start in range(0, len(guest_fb), 400):
                fb_chunk = guest_fb[start : start + 400]
                fb_acc, fb_deduped, _ = self.ingest_feedback(account_scope, fb_chunk)
                moved_feedback += len(fb_acc)
                acked_feedback_ids.update(fb_acc)
                acked_feedback_ids.update(fb_deduped)
            expected_fb_ids = {ev.feedbackId for ev in guest_fb}
            if not expected_fb_ids.issubset(acked_feedback_ids):
                raise EiPersistenceError(
                    "Destination account did not acknowledge all guest feedback; refusing to delete guest source data"
                )

        profile_merged = 0
        if guest_prof is not None:
            if db is not None and supports_tx:
                user_ref = self._user_doc(db, account_scope)

                def _txn_merge_profile(tx: Any) -> Tuple[UserUnderstandingProfileV3, Dict[str, Any]]:
                    snap = self._tx_get(db, tx, user_ref)
                    data = snap.to_dict() or {} if getattr(snap, "exists", False) else {}
                    raw_prof = data.get("profile")
                    cur_prof = (
                        UserUnderstandingProfileV3.model_validate({**raw_prof, "scopeKey": account_scope})
                        if isinstance(raw_prof, dict)
                        else None
                    )
                    merged = self._merge_guest_profile_into_account(guest_prof, cur_prof, account_scope, moved_events)
                    merged.updatedAtMs = _utc_now_ms()
                    dump = merged.model_dump(mode="json")
                    tx.set(user_ref, {"scopeKey": account_scope, "profile": dump}, merge=True)
                    return merged, dump

                try:
                    merged_prof, merged_dump = self._run_db_tx(db, fb_fs, _txn_merge_profile)
                    with self._lock:
                        self._fs_reads += 1
                        self._fs_writes += 1
                        self._profiles_by_scope[account_scope] = merged_prof.model_copy(deep=True)
                        self._persisted_profile_dumps[account_scope] = merged_dump
                        self._user_cache_exp[account_scope] = time.monotonic() + USER_STATE_CACHE_TTL_SEC
                    profile_merged = 1
                except Exception as exc:
                    raise EiPersistenceError(f"Guest profile merge transaction failed ({type(exc).__name__})") from exc
            elif db is not None:
                user_data = self._load_user_doc_cached(account_scope, bypass_cache=True) or {}
                raw_prof = user_data.get("profile")
                cur_prof = (
                    UserUnderstandingProfileV3.model_validate({**raw_prof, "scopeKey": account_scope})
                    if isinstance(raw_prof, dict)
                    else None
                )
                merged = self._merge_guest_profile_into_account(guest_prof, cur_prof, account_scope, moved_events)
                merged.updatedAtMs = _utc_now_ms()
                self.save_profile(account_scope, merged, force_persist=True)
                profile_merged = 1
            else:
                with self._lock:
                    cur_prof = self._profiles_by_scope.get(account_scope)
                    merged = self._merge_guest_profile_into_account(guest_prof, cur_prof, account_scope, moved_events)
                    merged.updatedAtMs = _utc_now_ms()
                    self._profiles_by_scope[account_scope] = merged.model_copy(deep=True)
                profile_merged = 1

        # Invalidate any stale snapshot on the account (local RAM + persisted store) so next compose picks up merged guest signals
        self.invalidate_snapshot(account_scope)

        # Delete ONLY the exact acknowledged guest events/feedback and verify no new data arrived before deleting the guest doc.
        deleted_event_ids: Set[str] = set()
        deleted_fb_ids: Set[str] = set()
        has_remaining = False
        if db is not None:
            try:
                ev_col = self._events_col(db, guest_scope)
                fb_col = self._feedback_col(db, guest_scope)
                guest_user_ref = self._user_doc(db, guest_scope)
                snap_ref = self._meta_doc(db, guest_scope, "snapshot")
                metrics_ref = self._meta_doc(db, guest_scope, "metrics")

                def _delete_matching_acked(
                    col: Any,
                    acked_map: Dict[str, Tuple[str, Dict[str, Any]]],
                ) -> Tuple[Set[str], bool]:
                    removed: Set[str] = set()
                    modified_found = False
                    items = list(acked_map.items())
                    for start in range(0, len(items), 200):
                        chunk = items[start : start + 200]
                        if supports_tx:
                            def _tx_del_chunk(tx: Any, _chunk: List[Tuple[str, Tuple[str, Dict[str, Any]]]] = chunk) -> Tuple[Set[str], bool]:
                                c_removed: Set[str] = set()
                                c_mod = False
                                docs: List[Tuple[Any, str, Dict[str, Any], Any]] = []
                                for doc_id, (orig_id, orig_dump) in _chunk:
                                    ref = col.document(doc_id)
                                    snap = self._tx_get(db, tx, ref)
                                    docs.append((ref, orig_id, orig_dump, snap))
                                for ref, orig_id, orig_dump, snap in docs:
                                    if not getattr(snap, "exists", False):
                                        continue
                                    cur_dump = snap.to_dict() if hasattr(snap, "to_dict") else None
                                    if cur_dump == orig_dump:
                                        tx.delete(ref)
                                        c_removed.add(orig_id)
                                    else:
                                        c_mod = True
                                return c_removed, c_mod

                            c_rem, c_mod = self._run_db_tx(db, fb_fs, _tx_del_chunk)
                            removed.update(c_rem)
                            if c_mod:
                                modified_found = True
                        else:
                            for doc_id, (orig_id, orig_dump) in chunk:
                                ref = col.document(doc_id)
                                snap = ref.get()
                                if not getattr(snap, "exists", False):
                                    continue
                                cur_dump = snap.to_dict() if hasattr(snap, "to_dict") else None
                                if cur_dump == orig_dump:
                                    ref.delete()
                                    removed.add(orig_id)
                                else:
                                    modified_found = True
                    return removed, modified_found

                deleted_event_ids, ev_mod = _delete_matching_acked(ev_col, acked_event_dumps)
                deleted_fb_ids, fb_mod = _delete_matching_acked(fb_col, acked_fb_dumps)
                has_remaining = ev_mod or fb_mod

                def _col_has_any(col: Any, tx: Any) -> bool:
                    q = col.limit(1) if hasattr(col, "limit") else col
                    if tx is not None and not hasattr(db, "sql_transaction"):
                        try:
                            return bool(list(q.stream(transaction=tx)))
                        except TypeError:
                            return bool(list(q.stream()))
                    return bool(list(q.stream()))

                if supports_tx:
                    def _tx_finalize(tx: Any) -> bool:
                        u_snap = self._tx_get(db, tx, guest_user_ref)
                        cur_prof_dump: Optional[Dict[str, Any]] = None
                        if getattr(u_snap, "exists", False):
                            u_data = u_snap.to_dict() if hasattr(u_snap, "to_dict") else None
                            if isinstance(u_data, dict) and isinstance(u_data.get("profile"), dict):
                                cur_prof_dump = u_data["profile"]
                        ev_left = _col_has_any(ev_col, tx)
                        fb_left = _col_has_any(fb_col, tx)
                        prof_changed = cur_prof_dump != initial_guest_prof_dump
                        if has_remaining or ev_left or fb_left or prof_changed:
                            return True
                        tx.delete(snap_ref)
                        tx.delete(metrics_ref)
                        tx.delete(guest_user_ref)
                        return False

                    has_remaining = self._run_db_tx(db, fb_fs, _tx_finalize)
                else:
                    u_snap = guest_user_ref.get()
                    cur_prof_dump = None
                    if getattr(u_snap, "exists", False):
                        u_data = u_snap.to_dict() if hasattr(u_snap, "to_dict") else None
                        if isinstance(u_data, dict) and isinstance(u_data.get("profile"), dict):
                            cur_prof_dump = u_data["profile"]
                    ev_left = _col_has_any(ev_col, None)
                    fb_left = _col_has_any(fb_col, None)
                    prof_changed = cur_prof_dump != initial_guest_prof_dump
                    if has_remaining or ev_left or fb_left or prof_changed:
                        has_remaining = True
                    else:
                        self._batch_delete(db, [snap_ref, metrics_ref, guest_user_ref])
            except EiPersistenceError:
                raise
            except Exception as exc:
                raise EiPersistenceError(f"Guest source cleanup failed ({type(exc).__name__})") from exc

            if has_remaining:
                with self._lock:
                    ev_bucket = self._events_by_scope.get(guest_scope)
                    if ev_bucket is not None:
                        for eid in deleted_event_ids:
                            ev_bucket.pop(eid, None)
                    fb_bucket = self._feedback_by_scope.get(guest_scope)
                    if fb_bucket is not None:
                        for fid in deleted_fb_ids:
                            fb_bucket.pop(fid, None)
                    for ck in [k for k in self._recent_events_cache.keys() if k[0] == guest_scope]:
                        self._recent_events_cache.pop(ck, None)
                    self._user_cache_exp.pop(guest_scope, None)
                raise EiPersistenceError(
                    "New guest data arrived during migration; remaining guest data retained for retry"
                )
        else:
            with self._lock:
                ev_bucket = self._events_by_scope.get(guest_scope, {})
                for _, (orig_id, orig_dump) in acked_event_dumps.items():
                    cur_ev = ev_bucket.get(orig_id)
                    if cur_ev is not None and cur_ev.model_dump(mode="json") == orig_dump:
                        ev_bucket.pop(orig_id, None)
                        deleted_event_ids.add(orig_id)
                fb_bucket = self._feedback_by_scope.get(guest_scope, {})
                for _, (orig_id, orig_dump) in acked_fb_dumps.items():
                    cur_fb = fb_bucket.get(orig_id)
                    if cur_fb is not None and cur_fb.model_dump(mode="json") == orig_dump:
                        fb_bucket.pop(orig_id, None)
                        deleted_fb_ids.add(orig_id)
                cur_g_prof = self._profiles_by_scope.get(guest_scope)
                cur_g_dump = cur_g_prof.model_dump(mode="json") if cur_g_prof is not None else None
                if ev_bucket or fb_bucket or cur_g_dump != initial_guest_prof_dump:
                    raise EiPersistenceError(
                        "New guest data arrived during migration; remaining guest data retained for retry"
                    )

        # All v3 guest data is confirmed migrated & removed; now clean legacy v2 data and evict local caches.
        v2_cleanup_failed = False
        try:
            get_ei_repository().delete_scope_data(guest_scope)
        except Exception as exc:
            v2_cleanup_failed = True
            logger.warning("Legacy v2 delete_scope_data failed during guest link cleanup: %s", type(exc).__name__)

        with self._lock:
            self._events_by_scope.pop(guest_scope, None)
            self._feedback_by_scope.pop(guest_scope, None)
            self._snapshots_by_scope.pop(guest_scope, None)
            self._profiles_by_scope.pop(guest_scope, None)
            self._persisted_profile_dumps.pop(guest_scope, None)
            self._consent_by_scope.pop(guest_scope, None)
            self._leases_by_scope.pop(guest_scope, None)
            self._metrics_by_scope.pop(guest_scope, None)
            self._user_cache_exp.pop(guest_scope, None)
            self._snapshot_cache_exp.pop(guest_scope, None)
            self._refresh_timestamps_by_scope.pop(guest_scope, None)
            for ck in [k for k in self._recent_events_cache.keys() if k[0] == guest_scope]:
                self._recent_events_cache.pop(ck, None)

        if v2_cleanup_failed:
            raise EiPersistenceError("Guest source data deletion did not complete (PARTIAL)")
        return {
            "movedEvents": moved_events,
            "movedFeedback": moved_feedback,
            "profileMerged": profile_merged,
        }

    def delete_account_data(self, scope_key: str) -> AccountDataDeletionStatusV3:
        deletion_id = f"del_{uuid.uuid4().hex[:12]}"
        deleted_signals = 0
        deleted_profiles = 0
        deleted_snapshots = 0
        deleted_feedback = 0
        deleted_search = 0
        deleted_sync = 0

        db = self._require_db()
        if db is not None:
            try:
                # Delete events and feedback subcollections in bounded batches to avoid RPC timeouts/OOM
                ev_col = self._events_col(db, scope_key)
                while True:
                    ev_query = ev_col.limit(400) if hasattr(ev_col, "limit") else ev_col
                    event_snaps = list(ev_query.stream())
                    if not event_snaps:
                        break
                    ev_refs: List[Any] = []
                    for s in event_snaps:
                        d = s.to_dict() or {}
                        if d.get("signalType") == "SEARCH_QUERY" or d.get("searchQuery"):
                            deleted_search += 1
                        ev_refs.append(s.reference)
                        deleted_signals += 1
                    self._batch_delete(db, ev_refs)
                    if not hasattr(ev_col, "limit") or len(event_snaps) < 400:
                        break

                fb_col = self._feedback_col(db, scope_key)
                while True:
                    fb_query = fb_col.limit(400) if hasattr(fb_col, "limit") else fb_col
                    fb_snaps = list(fb_query.stream())
                    if not fb_snaps:
                        break
                    fb_refs = [s.reference for s in fb_snaps]
                    deleted_feedback += len(fb_refs)
                    self._batch_delete(db, fb_refs)
                    if not hasattr(fb_col, "limit") or len(fb_snaps) < 400:
                        break

                refs_to_delete: List[Any] = []
                snap_ref = self._meta_doc(db, scope_key, "snapshot")
                metrics_ref = self._meta_doc(db, scope_key, "metrics")
                if getattr(snap_ref.get(), "exists", False):
                    deleted_snapshots += 1
                refs_to_delete.extend([snap_ref, metrics_ref])

                user_ref = self._user_doc(db, scope_key)
                if getattr(user_ref.get(), "exists", False):
                    deleted_profiles += 1
                refs_to_delete.append(user_ref)

                self._batch_delete(db, refs_to_delete)
            except Exception as exc:
                raise EiPersistenceError(f"Firestore delete_account_data failed ({type(exc).__name__})") from exc

        # Also clean legacy v2 profile/signals/sync items for this scope so zero active personalization traces remain
        v2_cleanup_failed = False
        try:
            v2_deleted = get_ei_repository().delete_scope_data(scope_key)
            if v2_deleted and deleted_profiles == 0:
                deleted_profiles += 1
        except Exception as exc:
            v2_cleanup_failed = True
            logger.warning("Legacy v2 delete_scope_data failed during v3 deletion: %s", type(exc).__name__)

        with self._lock:
            ev_bucket = self._events_by_scope.pop(scope_key, {})
            if deleted_signals == 0:
                deleted_signals = len(ev_bucket)
                deleted_search = sum(
                    1 for e in ev_bucket.values() if e.signalType == "SEARCH_QUERY" or e.searchQuery
                )
            fb_bucket = self._feedback_by_scope.pop(scope_key, {})
            if deleted_feedback == 0:
                deleted_feedback = len(fb_bucket)
            if self._snapshots_by_scope.pop(scope_key, None) is not None and deleted_snapshots == 0:
                deleted_snapshots = 1
            if self._profiles_by_scope.pop(scope_key, None) is not None and deleted_profiles == 0:
                deleted_profiles = 1
            self._persisted_profile_dumps.pop(scope_key, None)
            self._consent_by_scope.pop(scope_key, None)
            self._leases_by_scope.pop(scope_key, None)
            self._metrics_by_scope.pop(scope_key, None)
            self._user_cache_exp.pop(scope_key, None)
            self._snapshot_cache_exp.pop(scope_key, None)
            self._refresh_timestamps_by_scope.pop(scope_key, None)
            for ck in [k for k in self._recent_events_cache.keys() if k[0] == scope_key]:
                self._recent_events_cache.pop(ck, None)

        status = AccountDataDeletionStatusV3(
            deletionId=deletion_id,
            scopeKey=scope_key,
            status="PARTIAL" if v2_cleanup_failed else "COMPLETED",
            deletedSignals=deleted_signals,
            deletedProfiles=deleted_profiles,
            deletedSnapshots=deleted_snapshots,
            deletedFeedback=deleted_feedback,
            deletedSyncItems=deleted_sync,
            deletedSearchRecords=deleted_search,
            idempotent=True,
            completedAtMs=_utc_now_ms(),
        )
        with self._lock:
            self._deletion_records[scope_key] = status
            self._evict_if_needed_locked()
        return status

    def get_operational_stats(self) -> Dict[str, Any]:
        from firestore_telemetry import get_firestore_telemetry_snapshot

        cat_stats = self.get_catalog_index_stats()
        sync_stat_obj = self.get_catalog_sync_state()
        db = self._require_db()
        backend = "in_memory"
        if db is not None:
            backend = "firestore"
            try:
                from storage.sqlite_firestore import is_sqlite_backend_enabled

                if is_sqlite_backend_enabled():
                    backend = "sqlite"
            except Exception:
                pass
        with self._lock:
            sync_stat = sync_stat_obj.model_dump(mode="json")
            return {
                "storageBackend": backend,
                "statsScope": "worker_process",
                "catalog": cat_stats.model_dump(mode="json"),
                "catalogSync": sync_stat,
                "activeCachedUsers": len(self._profiles_by_scope),
                "activeCachedSnapshots": len(self._snapshots_by_scope),
                "firestoreReads": self._fs_reads,
                "firestoreWrites": self._fs_writes,
                "firestorePointReads": self._fs_point_reads,
                "firestoreFullScans": self._fs_full_scans,
                "firestoreQuotaErrors": self._fs_quota_errors,
                "cacheHits": self._cache_hits,
                "cacheMisses": self._cache_misses,
                "firestoreTelemetry": get_firestore_telemetry_snapshot(),
            }


_v3_repo_lock = threading.Lock()
_v3_repo_singleton: Optional[EiV3Repository] = None


def get_ei_v3_repository() -> EiV3Repository:
    global _v3_repo_singleton
    with _v3_repo_lock:
        if _v3_repo_singleton is None:
            _v3_repo_singleton = EiV3Repository()
        return _v3_repo_singleton


def reset_ei_v3_repository_for_testing(repo: Optional[EiV3Repository] = None) -> EiV3Repository:
    global _v3_repo_singleton
    with _v3_repo_lock:
        _v3_repo_singleton = repo or EiV3Repository()
    try:
        from ei.routes import invalidate_admin_ei_overview_cache
        from ei.v3_catalog import reset_passive_index_cooldown_for_testing
        from ei.v3_ingestion import reset_stream_outcome_cooldown_for_testing

        invalidate_admin_ei_overview_cache()
        reset_passive_index_cooldown_for_testing()
        reset_stream_outcome_cooldown_for_testing()
    except Exception:
        pass
    return _v3_repo_singleton
