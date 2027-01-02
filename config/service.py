"""Cached, single-flight configuration service with ETag support and graceful Firestore fallback."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi import HTTPException

from config.models import (
    ALLOWLISTED_DESTINATIONS,
    ALLOWLISTED_FEATURE_SPECS,
    ALLOWLISTED_RAIL_IDS,
    ALLOWLISTED_UI_COMPONENT_TYPES,
    AdminPrincipal,
    AnalyticsControlConfig,
    AuditEventRecord,
    CONFIG_SCHEMA_VERSION,
    ConfigPayload,
    DraftConfigRecord,
    ExperimentControlConfig,
    FestiveExperienceConfig,
    HeroAssetMetadata,
    MaintenanceConfig,
    NotificationIntelligenceControlConfig,
    PublishedConfigRecord,
    RetentionPolicyConfig,
    RevisionRecord,
    VersionPolicy,
)
from config.repository import ConfigRepositoryProtocol, FirestoreConfigRepository
from config.validation import compute_config_diff, filter_config_for_client, is_notice_active_at, validate_config_payload

logger = logging.getLogger("laterbox_config_service")


class _Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None


class _SingleFlight:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._flights: Dict[str, _Flight] = {}

    def do(self, key: str, fn):
        with self._lock:
            existing = self._flights.get(key)
            if existing is None:
                flight = _Flight()
                self._flights[key] = flight
                is_leader = True
            else:
                flight = existing
                is_leader = False

        if not is_leader:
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


_state_lock = threading.RLock()
_single_flight = _SingleFlight()
_repo_override: Optional[ConfigRepositoryProtocol] = None
_default_firestore_repo: Optional[FirestoreConfigRepository] = None
_published_cache: Optional[Dict[str, Any]] = None  # {record, fetched_at}
_published_failure_backoff_until: float = 0.0
_policy_refresh_inflight: bool = False
_policy_swr_executor: Optional[ThreadPoolExecutor] = None
_client_payload_cache: "OrderedDict[Tuple[Any, ...], Tuple[Dict[str, Any], str]]" = OrderedDict()
_hero_asset_cache: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_capabilities_catalog_cache: Optional[Dict[str, Any]] = None
_last_seen_stamp_mtime_ns: int = 0
_last_seen_stamp_revision: Optional[int] = None
_cache_generation: int = 0
_last_stamp_stat_check_mono: float = 0.0
_last_stamp_path_checked: str = ""
_STAMP_STAT_MIN_INTERVAL_SEC: float = 0.25


def _get_config_stamp_path() -> str:
    return os.environ.get("LATERBOX_CONFIG_STAMP_PATH", "/tmp/laterbox_config_rev.stamp").strip() or "/tmp/laterbox_config_rev.stamp"


def _write_cross_worker_stamp(revision: int) -> None:
    """Atomically bump a tiny shared stamp file so sibling Uvicorn workers invalidate RAM caches in <1ms."""
    global _last_seen_stamp_mtime_ns, _last_seen_stamp_revision
    path = _get_config_stamp_path()
    tmp_path = f"{path}.{os.getpid()}.tmp"
    payload = f"{int(revision)}:{time.time_ns()}\n"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_path, path)
        st = os.stat(path)
        with _state_lock:
            _last_seen_stamp_mtime_ns = st.st_mtime_ns
            _last_seen_stamp_revision = int(revision)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        except Exception:
            pass


def _sync_cross_worker_stamp_locked(*, allow_with_override: bool = False, force_check: bool = False) -> bool:
    """Check shared stamp file (throttled to <=4 os.stat/sec per worker on hot path). Returns True if a sibling worker published a newer revision."""
    global _published_cache, _last_seen_stamp_mtime_ns, _last_seen_stamp_revision, _last_stamp_stat_check_mono, _last_stamp_path_checked
    if _repo_override is not None and not allow_with_override:
        return False
    path = _get_config_stamp_path()
    now_mono = time.monotonic()
    if (
        not force_check
        and not allow_with_override
        and path == _last_stamp_path_checked
        and (now_mono - _last_stamp_stat_check_mono) < _STAMP_STAT_MIN_INTERVAL_SEC
    ):
        return False
    _last_stamp_stat_check_mono = now_mono
    _last_stamp_path_checked = path
    try:
        st = os.stat(path)
    except OSError:
        return False
    if st.st_mtime_ns == _last_seen_stamp_mtime_ns:
        return False
    new_rev: Optional[int] = None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = fh.read().strip()
        if raw:
            new_rev = int(raw.split(":", 1)[0])
    except Exception:
        pass
    _last_seen_stamp_mtime_ns = st.st_mtime_ns
    if new_rev is not None:
        _last_seen_stamp_revision = new_rev
        if _published_cache is not None and int(_published_cache["record"].revision) == new_rev:
            return False
    _published_cache = None
    _client_payload_cache.clear()
    return True


def get_cached_published_revision_fast() -> Optional[int]:
    """Non-blocking RAM + 0.005ms stamp check returning the latest known published revision for X-Laterbox-Config-Rev."""
    with _state_lock:
        _sync_cross_worker_stamp_locked()
        cached = _published_cache
        if cached is not None:
            return int(cached["record"].revision)
        if _last_seen_stamp_revision is not None:
            return int(_last_seen_stamp_revision)
    return None


def set_config_repository_for_testing(repo: Optional[ConfigRepositoryProtocol]) -> None:
    global _repo_override, _published_cache, _published_failure_backoff_until, _default_firestore_repo, _policy_refresh_inflight, _cache_generation, _last_seen_stamp_revision, _last_seen_stamp_mtime_ns
    with _state_lock:
        _cache_generation += 1
        _repo_override = repo
        _published_cache = None
        _published_failure_backoff_until = 0.0
        _policy_refresh_inflight = False
        _last_seen_stamp_revision = None
        _last_seen_stamp_mtime_ns = 0
        _client_payload_cache.clear()
        _hero_asset_cache.clear()
        if repo is None:
            _default_firestore_repo = None


def reset_config_cache(*, reset_quota_breaker: bool = True) -> None:
    global _published_cache, _published_failure_backoff_until, _policy_refresh_inflight, _cache_generation
    with _state_lock:
        _cache_generation += 1
        _published_cache = None
        _published_failure_backoff_until = 0.0
        _policy_refresh_inflight = False
        _client_payload_cache.clear()
        _hero_asset_cache.clear()
    if reset_quota_breaker:
        from firestore_telemetry import reset_firestore_quota_breaker

        reset_firestore_quota_breaker()


def get_config_repository() -> ConfigRepositoryProtocol:
    global _default_firestore_repo
    with _state_lock:
        if _repo_override is not None:
            return _repo_override
        if _default_firestore_repo is None:
            _default_firestore_repo = FirestoreConfigRepository()
        return _default_firestore_repo


def _float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(min_val, min(max_val, float(raw)))
    except ValueError:
        return default


def get_public_config_cache_ttl_sec() -> float:
    """Dedicated TTL for GET /config/v1/published (default 10s) so Control Centre publishes
    propagate across serverless/multi-host workers within <=10s while single-host workers invalidate in <1ms."""
    return _float_env("LATERBOX_PUBLIC_CONFIG_CACHE_TTL_SEC", 10.0, 1.0, 3600.0)


def get_policy_cache_ttl_sec() -> float:
    """Soft SWR TTL for backend policy enforcement (maintenance, version 426, kill-switches)."""
    return _float_env("LATERBOX_POLICY_CACHE_TTL_SEC", 10.0, 0.0, 600.0)


def get_policy_cache_hard_ttl_sec(policy_ttl: float) -> float:
    """Hard cap for SWR policy enforcement cache (default 20s)."""
    return max(policy_ttl, _float_env("LATERBOX_POLICY_CACHE_HARD_TTL_SEC", 20.0, 1.0, 600.0))


def get_published_cache_age_seconds() -> int:
    """Returns non-negative age in whole seconds of the current in-memory published config cache."""
    with _state_lock:
        cached = _published_cache
    if cached is None:
        return 0
    return max(0, int(time.monotonic() - cached["fetched_at"]))


def get_published_cached(
    *,
    force_refresh: bool = False,
    ttl_override_sec: Optional[float] = None,
    allow_stale_fallback: bool = True,
) -> Tuple[PublishedConfigRecord, str]:
    from firestore_telemetry import (
        get_firestore_quota_retry_after,
        is_firestore_quota_error,
        record_firestore_op,
        trip_firestore_quota_breaker,
    )

    default_ttl = _float_env("LATERBOX_CONFIG_CACHE_TTL_SEC", 300.0, 1.0, 3600.0)
    cache_ttl = default_ttl if ttl_override_sec is None else max(0.0, ttl_override_sec)
    stale_max = _float_env("LATERBOX_CONFIG_STALE_MAX_AGE_SEC", 86400.0, 60.0, 604800.0)
    failure_backoff_sec = _float_env("LATERBOX_CONFIG_FAILURE_BACKOFF_SEC", 60.0, 0.0, 600.0)
    now = time.monotonic()

    with _state_lock:
        _sync_cross_worker_stamp_locked()
        cached = _published_cache
        if not force_refresh and cached and cache_ttl > 0.0 and (now - cached["fetched_at"]) < cache_ttl:
            record_firestore_op(
                repository="config",
                collection="config_published",
                op_type="cache_hit",
                cache_status="hit",
            )
            return cached["record"], "hit"
        if failure_backoff_sec > 0.0 and (
            get_firestore_quota_retry_after() > 0 or (not force_refresh and now < _published_failure_backoff_until)
        ):
            record_firestore_op(
                repository="config",
                collection="config_published",
                op_type="cache_hit",
                cache_status="backoff",
            )
            if allow_stale_fallback and cached and (now - cached["fetched_at"]) <= stale_max:
                return cached["record"], "stale"
            raise HTTPException(
                status_code=503,
                detail="Configuration store is temporarily unavailable.",
            )

    def _load() -> Tuple[PublishedConfigRecord, str]:
        global _published_cache, _published_failure_backoff_until
        inner_now = time.monotonic()
        with _state_lock:
            start_gen = _cache_generation
            inner_cached = _published_cache
            if not force_refresh and inner_cached and cache_ttl > 0.0 and (inner_now - inner_cached["fetched_at"]) < cache_ttl:
                record_firestore_op(
                    repository="config",
                    collection="config_published",
                    op_type="cache_hit",
                    cache_status="hit",
                )
                return inner_cached["record"], "hit"
            if failure_backoff_sec > 0.0 and (
                get_firestore_quota_retry_after() > 0 or (not force_refresh and inner_now < _published_failure_backoff_until)
            ):
                if allow_stale_fallback and inner_cached and (inner_now - inner_cached["fetched_at"]) <= stale_max:
                    return inner_cached["record"], "stale"
                raise HTTPException(
                    status_code=503,
                    detail="Configuration store is temporarily unavailable.",
                )

        record_firestore_op(
            repository="config",
            collection="config_published",
            op_type="point_read",
            cache_status="miss",
        )
        repo = get_config_repository()
        try:
            record = repo.get_published()
        except HTTPException as exc:
            if exc.status_code in (429, 502, 503, 504) and failure_backoff_sec > 0.0:
                with _state_lock:
                    _published_failure_backoff_until = time.monotonic() + failure_backoff_sec
            if exc.status_code == 429 or is_firestore_quota_error(exc) or "quota" in str(exc.detail).lower():
                trip_firestore_quota_breaker(repository="config", collection="config_published")
            if allow_stale_fallback and inner_cached and (time.monotonic() - inner_cached["fetched_at"]) <= stale_max:
                logger.warning("Serving stale cached remote config after repository HTTP error")
                return inner_cached["record"], "stale"
            raise
        except Exception as exc:
            if failure_backoff_sec > 0.0:
                with _state_lock:
                    _published_failure_backoff_until = time.monotonic() + failure_backoff_sec
            if is_firestore_quota_error(exc):
                trip_firestore_quota_breaker(repository="config", collection="config_published")
            if allow_stale_fallback and inner_cached and (time.monotonic() - inner_cached["fetched_at"]) <= stale_max:
                logger.warning("Serving stale cached remote config after upstream failure: %s", type(exc).__name__)
                return inner_cached["record"], "stale"
            logger.error("Failed loading published configuration from Firestore: %s", type(exc).__name__)
            raise HTTPException(
                status_code=503,
                detail="Configuration store is temporarily unavailable.",
            ) from exc

        with _state_lock:
            can_store = (
                _cache_generation == start_gen
                and (
                    _repo_override is not None
                    or _last_seen_stamp_revision is None
                    or int(record.revision) >= int(_last_seen_stamp_revision)
                )
                and (_published_cache is None or int(record.revision) >= int(_published_cache["record"].revision))
            )
            if can_store:
                _published_cache = {
                    "record": record,
                    "fetched_at": time.monotonic(),
                }
            _published_failure_backoff_until = 0.0
        return record, "miss"

    if force_refresh:
        flight_key = "published_config_forced" if allow_stale_fallback else "published_config_forced_strict"
    else:
        flight_key = "published_config" if allow_stale_fallback else "published_config_strict"
    return _single_flight.do(flight_key, _load)


def _is_repo_configured_fast() -> bool:
    with _state_lock:
        has_split_sa = bool(
            os.environ.get("FIREBASE_PROJECT_ID", "").strip()
            and os.environ.get("FIREBASE_CLIENT_EMAIL", "").strip()
            and os.environ.get("FIREBASE_PRIVATE_KEY", "").strip()
        )
        return (
            _repo_override is not None
            or _published_cache is not None
            or has_split_sa
            or bool(os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip())
            or bool(os.environ.get("FIREBASE_CREDENTIALS_JSON", "").strip())
        )


def _trigger_policy_swr_refresh() -> None:
    global _policy_refresh_inflight, _policy_swr_executor
    with _state_lock:
        if _policy_refresh_inflight:
            return
        _policy_refresh_inflight = True
        if _policy_swr_executor is None:
            _policy_swr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="laterbox-policy-swr")
        pool = _policy_swr_executor

    def _refresh() -> None:
        global _policy_refresh_inflight
        try:
            get_published_cached(force_refresh=True, allow_stale_fallback=True)
        except Exception as exc:
            logger.debug("Background policy cache refresh skipped/failed: %s", type(exc).__name__)
        finally:
            with _state_lock:
                _policy_refresh_inflight = False

    pool.submit(_refresh)


def get_published_policy_cached() -> PublishedConfigRecord:
    # Instance-local cache only (Vercel serverless workers do not share in-memory caches).
    # Keep default TTLs tight (30s SWR / 60s hard cap) so maintenance/version lockouts/kill-switches stay bounded.
    policy_ttl = get_policy_cache_ttl_sec()
    if policy_ttl <= 0.0:
        record, _ = get_published_cached(ttl_override_sec=0.0)
        return record

    hard_ttl = get_policy_cache_hard_ttl_sec(policy_ttl)
    now = time.monotonic()
    with _state_lock:
        _sync_cross_worker_stamp_locked()
        cached = _published_cache
    if cached is not None:
        age = now - cached["fetched_at"]
        if age < policy_ttl:
            return cached["record"]
        if age <= hard_ttl:
            _trigger_policy_swr_refresh()
            return cached["record"]

    record, _ = get_published_cached(ttl_override_sec=policy_ttl)
    return record


def build_client_published_payload(
    *,
    client_version_code: Optional[int] = None,
    client_capabilities: Optional[Set[str]] = None,
    force_refresh: bool = False,
    include_version_recommendation: bool = True,
) -> Tuple[Dict[str, Any], str, str]:
    record, cache_status = get_published_cached(
        force_refresh=force_refresh,
        ttl_override_sec=get_public_config_cache_ttl_sec(),
    )
    # Only include a 5-second time bucket when at least one notice, announcement, or maintenance banner has a schedule window.
    cfg_obj = record.config
    ui_notices = getattr(cfg_obj.ui, "notices", None) or ()
    ui_banners = getattr(cfg_obj.ui, "banners", None) or ()
    has_schedule = bool(
        cfg_obj.maintenance.starts_at
        or cfg_obj.maintenance.ends_at
        or cfg_obj.maintenance.expires_at
        or any(
            getattr(n, "starts_at", None) or getattr(n, "ends_at", None) or getattr(n, "expires_at", None)
            for n in (
                *(cfg_obj.announcements or ()),
                *ui_notices,
                *ui_banners,
            )
        )
    )
    time_bucket = int(time.time() // 5) if has_schedule else 0
    cap_key = frozenset(client_capabilities) if client_capabilities else None
    vp = cfg_obj.versionPolicy
    auto_recommendation = (
        include_version_recommendation
        and vp.recommendLatestRelease
        and vp.enforcementMode == "monitor"
    )
    recommended_release = None
    if auto_recommendation:
        from updates import get_latest_production_recommendation

        recommended_release = get_latest_production_recommendation()
        if recommended_release and recommended_release[0] < vp.minimumSupportedVersionCode:
            recommended_release = None
    payload_key = (
        record.revision,
        record.publishedAt,
        client_version_code,
        cap_key,
        time_bucket,
        bool(auto_recommendation),
        recommended_release,
    )
    if not force_refresh:
        with _state_lock:
            cached_payload = _client_payload_cache.get(payload_key)
            if cached_payload is not None:
                _client_payload_cache.move_to_end(payload_key)
        if cached_payload is not None:
            return cached_payload[0], cached_payload[1], cache_status

    filtered_cfg = filter_config_for_client(
        record.config,
        client_version_code=client_version_code,
        client_capabilities=client_capabilities,
    )
    client_version_policy = filtered_cfg["versionPolicy"]
    client_version_policy.pop("recommendLatestRelease", None)
    if auto_recommendation:
        code, tag = recommended_release or (0, "")
        client_version_policy.update(recommendedVersionCode=code, recommendedTag=tag, updateMessage="")
    response_body: Dict[str, Any] = {
        "schemaVersion": record.schemaVersion,
        "revision": record.revision,
        "publishedAt": record.publishedAt,
        "expiresAt": filtered_cfg.get("expiresAt"),
        "general": filtered_cfg["general"],
        "versionPolicy": filtered_cfg["versionPolicy"],
        "maintenance": filtered_cfg["maintenance"],
        "analytics": filtered_cfg.get("analytics", {"collectionEnabled": True}),
        "notifications": filtered_cfg.get(
            "notifications",
            NotificationIntelligenceControlConfig().model_dump(mode="json"),
        ),
        "retention": filtered_cfg.get(
            "retention",
            RetentionPolicyConfig().model_dump(mode="json"),
        ),
        "experiments": filtered_cfg.get(
            "experiments",
            ExperimentControlConfig().model_dump(mode="json"),
        ),
        "announcements": filtered_cfg["announcements"],
        "seasonalCategoryRules": filtered_cfg.get("seasonalCategoryRules", []),
        "festiveExperience": filtered_cfg.get(
            "festiveExperience",
            FestiveExperienceConfig().model_dump(mode="json"),
        ),
        "features": filtered_cfg["features"],
        "ui": filtered_cfg["ui"],
    }
    canonical = json.dumps(response_body, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    etag = f'"rev-{record.revision}-{digest}"'
    with _state_lock:
        if len(_client_payload_cache) >= 64:
            _client_payload_cache.clear()
        _client_payload_cache[payload_key] = (response_body, etag)
    return response_body, etag, cache_status


def build_client_notices_payload(
    *,
    client_version_code: Optional[int] = None,
    client_capabilities: Optional[Set[str]] = None,
    force_refresh: bool = False,
) -> Tuple[Dict[str, Any], str, str]:
    published_body, etag, cache_status = build_client_published_payload(
        client_version_code=client_version_code,
        client_capabilities=client_capabilities,
        force_refresh=force_refresh,
        include_version_recommendation=False,
    )
    top_strip = published_body.get("maintenance", {})
    screen_notices = [
        ann for ann in (published_body.get("announcements") or [])
        if ann.get("enabled", True)
    ]
    notices_body: Dict[str, Any] = {
        "schemaVersion": published_body["schemaVersion"],
        "revision": published_body["revision"],
        "publishedAt": published_body["publishedAt"],
        "topStrip": top_strip,
        "maintenance": top_strip,
        "screenNotices": screen_notices,
        "announcements": screen_notices,
    }
    return notices_body, etag, cache_status


def validate_draft_payload(raw_config: Dict[str, Any]) -> Dict[str, Any]:
    validated, errors = validate_config_payload(raw_config)
    if errors or validated is None:
        return {
            "valid": False,
            "errors": errors,
            "diff": [],
        }
    published = get_config_repository().get_published()
    diff = compute_config_diff(published.config, validated)
    return {
        "valid": True,
        "errors": [],
        "diff": diff,
        "normalizedConfig": validated.model_dump(mode="json"),
    }


def save_draft(raw_config: Dict[str, Any], actor: AdminPrincipal) -> DraftConfigRecord:
    validated, errors = validate_config_payload(raw_config)
    if errors or validated is None:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_configuration", "errors": errors},
        )
    return get_config_repository().save_draft(validated, actor)


def publish_draft(
    *,
    expected_base_revision: int,
    summary: str,
    actor: AdminPrincipal,
    raw_config: Optional[Dict[str, Any]] = None,
) -> PublishedConfigRecord:
    validated: Optional[ConfigPayload] = None
    if raw_config is not None:
        validated, errors = validate_config_payload(raw_config)
        if errors or validated is None:
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_configuration", "errors": errors},
            )
    published = get_config_repository().publish_draft(
        expected_base_revision=expected_base_revision,
        summary=summary,
        actor=actor,
        config=validated,
    )
    reset_config_cache(reset_quota_breaker=False)
    _write_cross_worker_stamp(published.revision)
    return published


def rollback_revision(
    *,
    target_revision: int,
    expected_current_revision: int,
    summary: str,
    actor: AdminPrincipal,
) -> PublishedConfigRecord:
    published = get_config_repository().rollback_to_revision(
        target_revision=target_revision,
        expected_current_revision=expected_current_revision,
        summary=summary,
        actor=actor,
    )
    reset_config_cache(reset_quota_breaker=False)
    _write_cross_worker_stamp(published.revision)
    return published


def get_admin_overview() -> Dict[str, Any]:
    repo = get_config_repository()
    # Authoritative uncached read prevents stale post-publish overview across multi-worker serverless
    published = repo.get_published()
    draft = repo.get_draft()
    audit_events = repo.list_audit_events(limit=10)
    diff_pending = compute_config_diff(published.config, draft.config)
    enabled_features = sum(1 for v in published.config.features.values() if v)
    pub_maint = published.config.maintenance
    maint_window_active = is_notice_active_at(pub_maint.starts_at, pub_maint.ends_at, pub_maint.expires_at)
    maint_active_now = bool(pub_maint.enabled and pub_maint.mode in ("partial", "full") and maint_window_active)
    normal_strip_active_now = bool((not pub_maint.enabled) and pub_maint.showBannerInNormalMode and maint_window_active)
    total_announcements = len(published.config.announcements)
    active_announcements = sum(
        1
        for a in published.config.announcements
        if a.enabled and is_notice_active_at(a.starts_at, a.ends_at, a.expires_at)
    )
    pub_intel = published.config.intelligence
    pub_notif = published.config.notifications
    return {
        "schemaVersion": CONFIG_SCHEMA_VERSION,
        "publishedRevision": published.revision,
        "publishedAt": published.publishedAt,
        "publishedByEmail": published.publishedByEmail,
        "publishedSummary": published.summary,
        "publishedEtag": published.etag,
        "publicCacheTtlSec": int(get_public_config_cache_ttl_sec()),
        "policyCacheTtlSec": int(get_policy_cache_ttl_sec()),
        "draftBaseRevision": draft.baseRevision,
        "draftIsStale": draft.baseRevision < published.revision,
        "draftUpdatedAt": draft.updatedAt,
        "draftUpdatedByEmail": draft.updatedByEmail,
        "hasUnpublishedChanges": len(diff_pending) > 0,
        "pendingDiff": diff_pending,
        "maintenance": pub_maint.model_dump(mode="json"),
        "maintenanceActiveNow": maint_active_now,
        "normalStripActiveNow": normal_strip_active_now,
        "activeAnnouncementCount": active_announcements,
        "totalAnnouncementCount": total_announcements,
        "versionPolicy": published.config.versionPolicy.model_dump(mode="json"),
        "analytics": published.config.analytics.model_dump(mode="json"),
        "intelligenceSummary": {
            "globalPaused": bool(pub_intel.globalPaused),
            "pausedReason": pub_intel.pausedReason,
            "eiV3Enabled": bool(pub_intel.eiV3Enabled),
            "disabledModelCount": len(pub_intel.disabledModels or []),
            "dailyTokenBudget": int(pub_intel.dailyTokenBudget),
            "monthlyCostBudgetUsd": float(pub_intel.monthlyCostBudgetUsd),
        },
        "notificationsSummary": {
            "globalPaused": bool(pub_notif.globalPaused),
            "pausedReason": pub_notif.pausedReason,
            "moviesTvNotificationsEnabled": bool(pub_notif.moviesTvNotificationsEnabled),
            "defaultDailyTier3Cap": int(pub_notif.defaultDailyTier3Cap),
            "minTier3SpacingSeconds": int(pub_notif.minTier3SpacingSeconds),
        },
        "enabledFeatureCount": enabled_features,
        "totalFeatureCount": len(ALLOWLISTED_FEATURE_SPECS),
        "recentAudit": [ev.model_dump(mode="json") for ev in audit_events],
    }


def try_get_active_maintenance_nonblocking() -> Tuple[bool, Optional[MaintenanceConfig]]:
    """Fast-path maintenance lookup strictly from RAM without blocking the ASGI event loop.
    Returns (True, maint_or_none) if answered without I/O, or (False, None) if a cache miss
    requires calling get_active_maintenance_if_configured() on a worker thread."""
    if not _is_repo_configured_fast():
        return True, None
    policy_ttl = get_policy_cache_ttl_sec()
    if policy_ttl <= 0.0:
        return False, None
    hard_ttl = get_policy_cache_hard_ttl_sec(policy_ttl)
    now = time.monotonic()
    with _state_lock:
        _sync_cross_worker_stamp_locked()
        cached = _published_cache
    if cached is None:
        return False, None
    age = now - cached["fetched_at"]
    if age > hard_ttl:
        return False, None
    if age >= policy_ttl:
        _trigger_policy_swr_refresh()
    maint = cached["record"].config.maintenance
    if (
        maint.enabled
        and maint.mode in ("partial", "full")
        and is_notice_active_at(maint.starts_at, maint.ends_at, maint.expires_at)
    ):
        return True, maint
    return True, None


def get_active_maintenance_if_configured() -> Optional[MaintenanceConfig]:
    """Return active partial/full MaintenanceConfig if configured and enabled, failing open if store unavailable."""
    if not _is_repo_configured_fast():
        return None
    try:
        record = get_published_policy_cached()
    except Exception:
        return None
    maint = record.config.maintenance
    if (
        maint.enabled
        and maint.mode in ("partial", "full")
        and is_notice_active_at(maint.starts_at, maint.ends_at, maint.expires_at)
    ):
        return maint
    return None


def get_analytics_control_if_configured() -> AnalyticsControlConfig:
    """Return authoritative AnalyticsControlConfig (defaulting enabled=True if store is unconfigured/unavailable)."""
    if not _is_repo_configured_fast():
        return AnalyticsControlConfig(collectionEnabled=True)
    try:
        record = get_published_policy_cached()
    except Exception:
        return AnalyticsControlConfig(collectionEnabled=True)
    return record.config.analytics


def get_authoritative_analytics_control_for_ingest() -> AnalyticsControlConfig:
    """Return authoritative AnalyticsControlConfig for ingestion, failing safely (503) if configured store fails."""
    if not _is_repo_configured_fast():
        return AnalyticsControlConfig(collectionEnabled=True)
    policy_ttl = get_policy_cache_ttl_sec()
    record, _ = get_published_cached(
        ttl_override_sec=policy_ttl,
        allow_stale_fallback=False,
    )
    return record.config.analytics


def get_notifications_control_if_configured() -> NotificationIntelligenceControlConfig:
    """Return authoritative NotificationIntelligenceControlConfig (defaulting safely if unconfigured)."""
    if not _is_repo_configured_fast():
        return NotificationIntelligenceControlConfig()
    try:
        record = get_published_policy_cached()
    except Exception:
        return NotificationIntelligenceControlConfig()
    return record.config.notifications


def get_retention_policy_if_configured() -> RetentionPolicyConfig:
    """Return authoritative RetentionPolicyConfig (defaulting safely if unconfigured)."""
    if not _is_repo_configured_fast():
        return RetentionPolicyConfig()
    try:
        record = get_published_policy_cached()
    except Exception:
        return RetentionPolicyConfig()
    return record.config.retention


def get_experiments_control_if_configured() -> ExperimentControlConfig:
    """Return authoritative ExperimentControlConfig (defaulting safely if unconfigured)."""
    if not _is_repo_configured_fast():
        return ExperimentControlConfig()
    try:
        record = get_published_policy_cached()
    except Exception:
        return ExperimentControlConfig()
    return record.config.experiments


def get_enforcement_version_policy_if_configured() -> Optional[VersionPolicy]:
    """Return active monitor/enforce VersionPolicy if configured and minimumSupportedVersionCode > 0."""
    if not _is_repo_configured_fast():
        return None
    try:
        record = get_published_policy_cached()
    except Exception:
        return None
    vp = record.config.versionPolicy
    if vp.minimumSupportedVersionCode <= 0:
        return None
    effective_mode = "enforce" if vp.enforcementEnabled else vp.enforcementMode
    if effective_mode in ("monitor", "enforce"):
        return vp
    return None


def get_capabilities_catalog() -> Dict[str, Any]:
    global _capabilities_catalog_cache
    cached = _capabilities_catalog_cache
    if cached is not None:
        return cached
    built = {
        "schemaVersion": CONFIG_SCHEMA_VERSION,
        "features": [spec.model_dump(mode="json") for spec in ALLOWLISTED_FEATURE_SPECS.values()],
        "uiComponentTypes": list(ALLOWLISTED_UI_COMPONENT_TYPES),
        "surfaces": ["home", "inbox", "movies", "profile", "collections", "downloads", "archive", "assistant"],
        "railIds": list(ALLOWLISTED_RAIL_IDS),
        "destinations": ["home", "movies", "downloads", "collections", "inbox", "profile", "archive", "assistant", "settings"],
        "festiveExperience": {
            "supported": True,
            "campaigns": ["christmas", "newYear"],
        },
    }
    _capabilities_catalog_cache = built
    return built


def list_revisions(limit: int = 30) -> List[RevisionRecord]:
    return get_config_repository().list_revisions(limit=limit)


def get_revision(revision: int) -> RevisionRecord:
    rec = get_config_repository().get_revision(revision)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Revision {revision} not found.")
    return rec


def list_audit_events(limit: int = 50) -> List[AuditEventRecord]:
    return get_config_repository().list_audit_events(limit=limit)


def upload_hero_asset(
    data: bytes,
    *,
    filename: str = "",
    declared_content_type: Optional[str] = None,
    actor: AdminPrincipal,
) -> HeroAssetMetadata:
    from config.assets import HeroAssetValidationError, validate_hero_image_bytes

    try:
        validated = validate_hero_image_bytes(
            data,
            filename=filename,
            declared_content_type=declared_content_type,
        )
    except HeroAssetValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return get_config_repository().save_hero_asset(validated, actor)


_hero_asset_miss_cache: Dict[str, float] = {}
_HERO_ASSET_MISS_TTL_SEC = 60.0
_HERO_ASSET_MISS_MAX_ENTRIES = 512


def get_hero_asset_payload(asset_id: str) -> Dict[str, Any]:
    now = time.monotonic()
    with _state_lock:
        cached = _hero_asset_cache.get(asset_id)
        if cached is not None:
            return cached
        miss_until = _hero_asset_miss_cache.get(asset_id)
        if miss_until is not None:
            if now < miss_until:
                raise HTTPException(status_code=404, detail="Hero asset not found.")
            _hero_asset_miss_cache.pop(asset_id, None)
    asset = get_config_repository().get_hero_asset(asset_id)
    if asset is None:
        with _state_lock:
            if len(_hero_asset_miss_cache) >= _HERO_ASSET_MISS_MAX_ENTRIES:
                _hero_asset_miss_cache.pop(next(iter(_hero_asset_miss_cache)), None)
            _hero_asset_miss_cache[asset_id] = time.monotonic() + _HERO_ASSET_MISS_TTL_SEC
        raise HTTPException(status_code=404, detail="Hero asset not found.")
    with _state_lock:
        _hero_asset_miss_cache.pop(asset_id, None)
        if len(_hero_asset_cache) >= 32:
            _hero_asset_cache.pop(next(iter(_hero_asset_cache)), None)
        _hero_asset_cache[asset_id] = asset
    return asset


def get_stream_remote_poll_interval_sec() -> float:
    """Periodic remote Firestore re-check interval for SSE config streams.
    On serverless runtimes (no shared local stamp file), falls back to public config cache TTL (default 10s).
    On long-lived single-host workers (EC2), cross-worker stamp files propagate local publishes in <500ms,
    so a 60s periodic remote check avoids hundreds of redundant Firestore point reads while still converging
    external publishes."""
    from runtime_env import is_serverless_runtime

    default_poll = get_public_config_cache_ttl_sec() if is_serverless_runtime() else 60.0
    return _float_env("LATERBOX_CONFIG_STREAM_REMOTE_POLL_SEC", default_poll, 5.0, 600.0)


async def stream_published_config_events(
    *,
    last_known_revision: Optional[int] = None,
    max_duration_sec: Optional[float] = None,
    poll_interval_sec: float = 0.5,
    is_disconnected: Optional[Callable[[], Any]] = None,
):
    """Lightweight SSE stream pushing remote config revision updates to foreground Android clients in <500ms."""
    import asyncio
    from runtime_env import is_serverless_runtime

    default_max = 40.0 if is_serverless_runtime() else 240.0
    duration_cap = max_duration_sec if max_duration_sec is not None else _float_env(
        "LATERBOX_CONFIG_STREAM_MAX_SEC", default_max, 5.0, 600.0
    )
    remote_poll_sec = get_stream_remote_poll_interval_sec()
    started = time.monotonic()
    last_keepalive = started
    last_remote_check = started
    next_retry_at = 0.0
    failure_backoff_sec = 0.0
    min_failure_backoff_sec = min(5.0, remote_poll_sec)
    max_failure_backoff_sec = max(min_failure_backoff_sec, min(60.0, remote_poll_sec))

    def _current_meta(force: bool = False) -> Tuple[int, str, str]:
        rec, _ = get_published_cached(
            force_refresh=force,
            ttl_override_sec=remote_poll_sec,
        )
        return int(rec.revision), str(rec.publishedAt or ""), str(rec.etag or "")

    try:
        rev, pub_at, etag = await asyncio.to_thread(_current_meta, False)
    except Exception:
        rev, pub_at, etag = (int(last_known_revision or 0), "", "")

    init_event = "config_updated" if (last_known_revision is not None and rev != last_known_revision) else "config_version"
    yield f"event: {init_event}\ndata: {json.dumps({'revision': rev, 'publishedAt': pub_at, 'etag': etag})}\n\n"
    last_emitted_rev = rev

    while (time.monotonic() - started) < duration_cap:
        if is_disconnected is not None:
            try:
                disconnected = is_disconnected()
                if asyncio.iscoroutine(disconnected):
                    disconnected = await disconnected
                if disconnected:
                    break
            except Exception:
                break
        await asyncio.sleep(max(0.1, poll_interval_sec))
        if is_disconnected is not None:
            try:
                disconnected = is_disconnected()
                if asyncio.iscoroutine(disconnected):
                    disconnected = await disconnected
                if disconnected:
                    break
            except Exception:
                break
        now = time.monotonic()
        with _state_lock:
            stamp_bumped = _sync_cross_worker_stamp_locked(allow_with_override=False)
            cached_rev = int(_published_cache["record"].revision) if _published_cache is not None else None
            stamp_rev = int(_last_seen_stamp_revision) if _last_seen_stamp_revision is not None else None
        stamp_ahead = stamp_rev is not None and stamp_rev != last_emitted_rev
        needs_remote_check = (
            stamp_bumped
            or stamp_ahead
            or (cached_rev is not None and cached_rev != last_emitted_rev)
            or ((now - last_remote_check) >= remote_poll_sec)
        )
        if needs_remote_check and now >= next_retry_at:
            last_remote_check = now
            force_fetch = stamp_bumped or (stamp_ahead and cached_rev != stamp_rev)
            try:
                new_rev, new_pub_at, new_etag = await asyncio.to_thread(_current_meta, force_fetch)
            except Exception:
                failure_backoff_sec = (
                    min_failure_backoff_sec
                    if failure_backoff_sec <= 0.0
                    else min(max_failure_backoff_sec, failure_backoff_sec * 2.0)
                )
                next_retry_at = now + failure_backoff_sec
            else:
                failure_backoff_sec = 0.0
                next_retry_at = 0.0
                if new_rev != last_emitted_rev:
                    last_emitted_rev = new_rev
                    last_keepalive = now
                    yield f"event: config_updated\ndata: {json.dumps({'revision': new_rev, 'publishedAt': new_pub_at, 'etag': new_etag})}\n\n"
                    continue
        if (now - last_keepalive) >= 20.0:
            last_keepalive = now
            yield ": keepalive\n\n"
