"""Analytics storage, rollup aggregation, 5-minute live session tracking, and overview queries."""

from __future__ import annotations

import copy
import logging
import os

from runtime_env import env_flag, is_serverless_runtime
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Tuple

logger = logging.getLogger("laterbox_analytics_repository")

from analytics.geo import (
    GEO_ACTIVITY_EVENT_TYPES,
    GEO_LIVE_TTL_MS,
    GeoContext,
    NIGERIA_STATES,
    UNMAPPED_GEO,
    build_geo_activity_payload,
)
from analytics.models import (
    ACTIVITY_EVENT_TYPES,
    ALLOWED_ERROR_CATEGORIES,
    ALLOWED_FEATURE_IDS,
    ALLOWED_PERFORMANCE_METRICS,
    ALLOWED_SCREEN_IDS,
    HEARTBEAT_ONLY_EVENT_TYPES,
    LIVE_SESSION_WINDOW_MS,
    RETENTION_DAYS,
    AnalyticsEventInput,
    AnalyticsRange,
    InstallHistoryRange,
    estimate_histogram_p95_ms,
    perf_histogram_bucket_key,
)
from config.auth import get_firebase_app

_SDK_SENTINEL = object()
_fb_firestore_mod: Any = _SDK_SENTINEL
_fb_firestore_lock = threading.Lock()


def _get_fb_firestore() -> Any:
    global _fb_firestore_mod
    if _fb_firestore_mod is not _SDK_SENTINEL:
        return _fb_firestore_mod
    with _fb_firestore_lock:
        if _fb_firestore_mod is _SDK_SENTINEL:
            try:
                from firebase_admin import firestore as fb_firestore
                _fb_firestore_mod = fb_firestore
            except Exception:  # pragma: no cover
                _fb_firestore_mod = None
    return _fb_firestore_mod


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


MAX_FUTURE_SKEW_MS = 5 * 60 * 1000
RETENTION_WINDOW_MS = RETENTION_DAYS * 24 * 60 * 60 * 1000


def _normalize_event_ts(ts_ms: int, current_ms: int) -> Optional[int]:
    """Clamp minor future clock skew to server time and drop events older than retention window."""
    if ts_ms < (current_ms - RETENTION_WINDOW_MS):
        return None
    if ts_ms > (current_ms + MAX_FUTURE_SKEW_MS):
        return current_ms
    return ts_ms


def _day_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _hour_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H")


def _version_key(version_name: str, version_code: int) -> str:
    return f"{version_name} ({version_code})"


def _range_days_count(range_key: AnalyticsRange) -> int:
    if range_key == "24h":
        return 1
    if range_key == "4d":
        return 4
    if range_key == "7d":
        return 7
    return 30


def _range_cutoff_ms(range_key: AnalyticsRange, current_ms: int) -> int:
    return current_ms - (_range_days_count(range_key) * 24 * 60 * 60 * 1000)


def _is_doc_expired(doc: Dict[str, Any], now_dt: datetime) -> bool:
    exp = doc.get("expireAt")
    if exp is None:
        return False
    if isinstance(exp, datetime):
        exp_dt = exp if exp.tzinfo is not None else exp.replace(tzinfo=timezone.utc)
        return exp_dt <= now_dt
    if isinstance(exp, str):
        raw = exp.strip()
        if not raw:
            return False
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed <= now_dt
        except ValueError:
            return False
    return False


def _extract_version_entry(doc: Dict[str, Any]) -> Optional[tuple[str, str, Optional[int]]]:
    v_name = str(doc.get("versionName") or "").strip()
    raw_code = doc.get("versionCode")
    v_code: Optional[int] = int(raw_code) if isinstance(raw_code, (int, float)) and not isinstance(raw_code, bool) and int(raw_code) > 0 else None
    v_label = str(doc.get("versionLabel") or "").strip()
    if v_name and v_code is not None:
        return (_version_key(v_name, v_code), v_name, v_code)
    if v_label:
        if v_label.endswith(")") and " (" in v_label:
            name_part, code_part = v_label[:-1].rsplit(" (", 1)
            if code_part.isdigit() and name_part.strip():
                return (v_label, name_part.strip(), int(code_part))
        return (v_label, v_label, v_code)
    return None


def _new_rollup_bucket() -> Dict[str, Any]:
    return {
        "eventsCount": 0,
        "rawSignalsCount": 0,
        "sessionsStarted": 0,
        "screenViews": 0,
        "featureUses": 0,
        "errorsCount": 0,
        "screens": {},
        "features": {},
        "errors": {},
        "perf": {},
        "enforcementChecks": {},
    }


def _merge_nested_counts(dest: Dict[str, int], src: Dict[str, Any]) -> None:
    for k, v in (src or {}).items():
        dest[str(k)] = dest.get(str(k), 0) + int(v or 0)


def _merge_enforcement_counts(dest: Dict[str, int], src: Dict[str, Any]) -> None:
    """Merge enforcement check counts, stripping the kind: prefix.

    enforcementChecks keys are stored as "kind:clean" (e.g. "android:below_minimum")
    to support the client_kind dimension. This function aggregates them into
    plain clean keys (e.g. "below_minimum") for the overview endpoint.
    """
    for k, v in (src or {}).items():
        clean = str(k).split(":", 1)[1] if ":" in str(k) else str(k)
        dest[clean] = dest.get(clean, 0) + int(v or 0)


def _merge_perf_counts(dest: Dict[str, Dict[str, Any]], src: Dict[str, Any]) -> None:
    for m_name, m_val in (src or {}).items():
        if not isinstance(m_val, dict):
            continue
        entry = dest.setdefault(str(m_name), {"sumMs": 0, "count": 0, "buckets": {}})
        entry["sumMs"] += int(m_val.get("sumMs", 0) or 0)
        entry["count"] += int(m_val.get("count", 0) or 0)
        raw_buckets = m_val.get("buckets")
        if isinstance(raw_buckets, dict):
            dest_buckets = entry.setdefault("buckets", {})
            for b_key, b_cnt in raw_buckets.items():
                dest_buckets[str(b_key)] = int(dest_buckets.get(str(b_key), 0) or 0) + int(b_cnt or 0)


SESSION_WINDOW_EVENT_TYPES = (
    "app_session_started",
    "app_session_heartbeat",
    "screen_viewed",
    "feature_used",
    "app_session_ended",
)


def _compute_session_window_state(
    existing: Optional[Dict[str, Any]],
    *,
    session_id: str,
    install_id: str,
    event_type: str,
    effective_ts: int,
    expire_dt: datetime,
) -> Dict[str, Any]:
    prev = existing or {}
    prev_start = int(prev.get("startMs", effective_ts) or effective_ts)
    prev_last = int(prev.get("lastEventMs", 0) or 0)
    prev_ended_at = int(prev.get("endedAtMs", 0) or 0)
    prev_has_start = bool(prev.get("hasExplicitStart", False))

    new_start = min(prev_start, effective_ts)
    new_last = max(prev_last, effective_ts)
    new_has_start = prev_has_start or (event_type == "app_session_started")
    new_ended_at = max(effective_ts, prev_ended_at) if event_type == "app_session_ended" else prev_ended_at
    is_ended = new_ended_at >= new_last and new_ended_at > 0
    effective_end = new_ended_at if is_ended else (new_last + LIVE_SESSION_WINDOW_MS)

    return {
        "sessionId": session_id,
        "installId": install_id,
        "hasExplicitStart": new_has_start,
        "startMs": new_start,
        "lastEventMs": new_last,
        "endedAtMs": new_ended_at,
        "ended": is_ended,
        "endMs": effective_end,
        "expireAt": expire_dt,
    }


def _finalize_trend_with_session_sanity_and_stats(
    raw_buckets: List[Dict[str, Any]],
    session_windows: List[Dict[str, Any]],
    *,
    has_prior_session_before_range: bool = False,
) -> Tuple[List[Dict[str, Any]], int, int]:
    result: List[Dict[str, Any]] = []
    seen_preceding_start = has_prior_session_before_range
    dropped_count = 0
    backfilled_count = 0

    for item in raw_buckets:
        b_start = int(item["startMs"])
        b_end = int(item["endMs"])
        started_cnt = int(item.get("sessionsStarted", 0) or 0)
        screen_cnt = int(item.get("screenViews", 0) or 0)

        overlapping_cnt = 0
        has_window_started_before_end = False
        for w in session_windows:
            w_start = int(w.get("startMs", 0) or 0)
            w_end = int(w.get("endMs", 0) or 0)
            if w_start < b_end and w_end >= b_start:
                overlapping_cnt += 1
            if w_start < b_end and bool(w.get("hasExplicitStart", True)):
                has_window_started_before_end = True

        if started_cnt > 0 or has_window_started_before_end:
            seen_preceding_start = True

        sessions_active = max(started_cnt, overlapping_cnt)
        if screen_cnt > 0 and sessions_active == 0:
            if seen_preceding_start:
                logger.warning(
                    "Analytics bucket %s had %d screens opened with 0 recorded active sessions; backfilling sessionsActive=1 from nearest preceding session.",
                    item["bucketLabel"],
                    screen_cnt,
                )
                sessions_active = 1
                backfilled_count += 1
            else:
                logger.warning(
                    "Excluding contradictory analytics bucket %s (%d screens opened, 0 active sessions, no preceding app_session_started).",
                    item["bucketLabel"],
                    screen_cnt,
                )
                dropped_count += 1
                continue

        result.append(
            {
                "bucketLabel": item["bucketLabel"],
                "timestampIso": item["timestampIso"],
                "eventsCount": int(item.get("eventsCount", 0) or 0),
                "sessionsStarted": started_cnt,
                "sessionsActive": sessions_active,
                "screenViews": screen_cnt,
                "featureUses": int(item.get("featureUses", 0) or 0),
            }
        )
    return result, dropped_count, backfilled_count


def _finalize_trend_with_session_sanity(
    raw_buckets: List[Dict[str, Any]],
    session_windows: List[Dict[str, Any]],
    *,
    has_prior_session_before_range: bool = False,
) -> List[Dict[str, Any]]:
    result, _, _ = _finalize_trend_with_session_sanity_and_stats(
        raw_buckets,
        session_windows,
        has_prior_session_before_range=has_prior_session_before_range,
    )
    return result


class AnalyticsRepositoryProtocol(Protocol):
    def ingest_events(
        self,
        events: List[AnalyticsEventInput],
        *,
        now_ms: Optional[int] = None,
        geo_context: Optional[GeoContext] = None,
    ) -> Dict[str, Any]: ...
    def get_overview(self, range_key: AnalyticsRange = "4d", *, now_ms: Optional[int] = None, force_refresh: bool = False) -> Dict[str, Any]: ...
    def get_installs_history(self, range_key: InstallHistoryRange = "30d", *, now_ms: Optional[int] = None, force_refresh: bool = False) -> Dict[str, Any]: ...
    def record_version_enforcement_check(
        self, outcome: str, *, now_ms: Optional[int] = None, client_kind: Optional[str] = None
    ) -> None: ...


class InMemoryAnalyticsRepository:
    """Thread-safe analytics repository with exact same semantics as Firestore backend for dev/test."""

    def __init__(self, clock_ms: Callable[[], int] = _utc_now_ms) -> None:
        self._lock = threading.Lock()
        self._clock_ms = clock_ms
        self._seen_event_ids: deque[str] = deque(maxlen=50000)
        self._seen_set: set[str] = set()
        self._daily: Dict[str, Dict[str, Any]] = {}
        self._daily_new_installs: Dict[str, int] = {}
        self._hourly: Dict[str, Dict[str, Any]] = {}
        self._hourly_geo: Dict[str, Dict[str, Any]] = {}
        self._installs: Dict[str, Dict[str, Any]] = {}
        self._lifetime_install_ids: set[str] = set()
        self._live_sessions: Dict[str, Dict[str, Any]] = {}
        self._session_windows: Dict[str, Dict[str, Any]] = {}

    def _remember_event_id(self, event_id: str) -> bool:
        if event_id in self._seen_set:
            return False
        if len(self._seen_event_ids) == self._seen_event_ids.maxlen:
            oldest = self._seen_event_ids.popleft()
            self._seen_set.discard(oldest)
        self._seen_event_ids.append(event_id)
        self._seen_set.add(event_id)
        return True

    def _prune_old_buckets(self, now_ms: int) -> None:
        cutoff_day = (datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc) - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%d")
        for day in [k for k in self._daily if k < cutoff_day]:
            del self._daily[day]
        cutoff_hour = (datetime.fromtimestamp(now_ms / 1000.0, tz=timezone.utc) - timedelta(hours=72)).strftime("%Y-%m-%dT%H")
        for hr in [k for k in self._hourly if k < cutoff_hour]:
            del self._hourly[hr]
        for hr in [k for k in self._hourly_geo if k < cutoff_hour]:
            del self._hourly_geo[hr]
        retention_cutoff_ms = now_ms - RETENTION_WINDOW_MS
        for iid in [k for k, v in self._installs.items() if int(v.get("lastSeenAtMs", 0)) < retention_cutoff_ms]:
            del self._installs[iid]
        for sid in [k for k, v in self._session_windows.items() if int(v.get("endMs", 0)) < retention_cutoff_ms]:
            del self._session_windows[sid]
        stale_session_cutoff = now_ms - (LIVE_SESSION_WINDOW_MS * 6)
        for sid in [k for k, v in self._live_sessions.items() if v.get("lastHeartbeatAtMs", 0) < stale_session_cutoff]:
            del self._live_sessions[sid]

    def record_version_enforcement_check(
        self, outcome: str, *, now_ms: Optional[int] = None, client_kind: Optional[str] = None
    ) -> None:
        clean = str(outcome or "").strip()
        # Serverless: a sleeping daemon flush thread keeps the invocation billed, and the
        # counter is best-effort. Skip on Vercel unless explicitly enabled or while quota is blown.
        if is_serverless_runtime() and not env_flag("LATERBOX_ENABLE_ENFORCEMENT_TELEMETRY"):
            return
        from firestore_telemetry import get_firestore_quota_retry_after as _qra

        if _qra(record_short_circuit=True) > 0:
            return
        if clean not in (
            "supported",
            "below_minimum",
            "missing_version",
            "malformed_version",
            "blocked",
            "web_exempt",
        ):
            return
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        day = _day_key(current_ms)
        hour = _hour_key(current_ms)
        kind = client_kind or "android"
        with self._lock:
            d_bucket = self._daily.setdefault(day, _new_rollup_bucket())
            h_bucket = self._hourly.setdefault(hour, _new_rollup_bucket())
            kind_key = f"{kind}:{clean}"
            d_bucket["enforcementChecks"][kind_key] = (
                d_bucket["enforcementChecks"].get(kind_key, 0) + 1
            )
            h_bucket["enforcementChecks"][kind_key] = (
                h_bucket["enforcementChecks"].get(kind_key, 0) + 1
            )

    def ingest_events(
        self,
        events: List[AnalyticsEventInput],
        *,
        now_ms: Optional[int] = None,
        geo_context: Optional[GeoContext] = None,
    ) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        effective_geo = geo_context if geo_context is not None else UNMAPPED_GEO
        ingest_hour_key = _hour_key(current_ms)
        accepted = 0
        duplicates = 0
        live_updated = 0

        with self._lock:
            self._prune_old_buckets(current_ms)
            normalized_batch: List[tuple[AnalyticsEventInput, int]] = []
            for ev in events:
                effective_ts = _normalize_event_ts(ev.timestampMs, current_ms)
                if effective_ts is None:
                    continue
                normalized_batch.append((ev, effective_ts))
            normalized_batch.sort(key=lambda pair: pair[1])
            for ev, effective_ts in normalized_batch:
                if not self._remember_event_id(ev.eventId):
                    duplicates += 1
                    continue
                accepted += 1

                day = _day_key(effective_ts)
                hour = _hour_key(effective_ts)
                expire_dt = datetime.fromtimestamp((effective_ts + RETENTION_WINDOW_MS) / 1000.0, tz=timezone.utc)
                d_bucket = self._daily.setdefault(day, _new_rollup_bucket())
                h_bucket = self._hourly.setdefault(hour, _new_rollup_bucket())

                is_heartbeat = ev.eventType in HEARTBEAT_ONLY_EVENT_TYPES
                is_activity = ev.eventType in ACTIVITY_EVENT_TYPES

                d_bucket["rawSignalsCount"] += 1
                h_bucket["rawSignalsCount"] += 1
                if is_activity:
                    d_bucket["eventsCount"] += 1
                    h_bucket["eventsCount"] += 1

                v_key = _version_key(ev.versionName, ev.versionCode)
                existing_inst = self._installs.get(ev.installId) or {}
                is_brand_new_install = not existing_inst
                self._lifetime_install_ids.add(ev.installId)
                prev_first_seen = int(existing_inst.get("firstSeenAtMs", 0) or 0)
                if is_brand_new_install:
                    self._daily_new_installs[day] = self._daily_new_installs.get(day, 0) + 1
                elif prev_first_seen > 0 and effective_ts < prev_first_seen:
                    old_day = _day_key(prev_first_seen)
                    if old_day != day:
                        old_cnt = self._daily_new_installs.get(old_day, 0)
                        if old_cnt <= 1:
                            self._daily_new_installs.pop(old_day, None)
                        else:
                            self._daily_new_installs[old_day] = old_cnt - 1
                        self._daily_new_installs[day] = self._daily_new_installs.get(day, 0) + 1
                first_seen = min(prev_first_seen, effective_ts) if prev_first_seen > 0 else effective_ts
                prev_last_seen = int(existing_inst.get("lastSeenAtMs", 0) or 0)
                prev_last_activity = int(existing_inst.get("lastActivityAtMs", 0) or 0)
                candidate_activity = effective_ts if is_activity else 0
                new_last_activity = max(prev_last_activity, candidate_activity)
                should_advance_seen = not existing_inst or prev_last_seen <= effective_ts
                self._installs[ev.installId] = {
                    "installId": ev.installId,
                    "firstSeenAtMs": first_seen,
                    "lastSeenAtMs": effective_ts if should_advance_seen else prev_last_seen,
                    "lastActivityAtMs": new_last_activity,
                    "lastDay": day if should_advance_seen else existing_inst.get("lastDay", day),
                    "versionLabel": v_key if should_advance_seen else existing_inst.get("versionLabel", v_key),
                    "versionName": ev.versionName if should_advance_seen else existing_inst.get("versionName", ev.versionName),
                    "versionCode": ev.versionCode if should_advance_seen else existing_inst.get("versionCode", ev.versionCode),
                    "expireAt": expire_dt if should_advance_seen else existing_inst.get("expireAt", expire_dt),
                }

                if ev.eventType == "app_session_started":
                    d_bucket["sessionsStarted"] += 1
                    h_bucket["sessionsStarted"] += 1
                elif ev.eventType == "screen_viewed" and ev.screenId:
                    d_bucket["screenViews"] += 1
                    h_bucket["screenViews"] += 1
                    d_bucket["screens"][ev.screenId] = d_bucket["screens"].get(ev.screenId, 0) + 1
                    h_bucket["screens"][ev.screenId] = h_bucket["screens"].get(ev.screenId, 0) + 1
                elif ev.eventType == "feature_used" and ev.featureId:
                    d_bucket["featureUses"] += 1
                    h_bucket["featureUses"] += 1
                    d_bucket["features"][ev.featureId] = d_bucket["features"].get(ev.featureId, 0) + 1
                    h_bucket["features"][ev.featureId] = h_bucket["features"].get(ev.featureId, 0) + 1
                elif ev.eventType == "app_error_observed" and ev.errorCategory:
                    d_bucket["errorsCount"] += 1
                    h_bucket["errorsCount"] += 1
                    d_bucket["errors"][ev.errorCategory] = d_bucket["errors"].get(ev.errorCategory, 0) + 1
                    h_bucket["errors"][ev.errorCategory] = h_bucket["errors"].get(ev.errorCategory, 0) + 1
                elif ev.eventType == "performance_metric" and ev.metricName and ev.durationMs is not None:
                    dur = int(ev.durationMs)
                    bkt_key = perf_histogram_bucket_key(dur)
                    for bkt in (d_bucket, h_bucket):
                        p_entry = bkt["perf"].setdefault(
                            ev.metricName,
                            {"sumMs": 0, "count": 0, "buckets": {}},
                        )
                        p_entry["sumMs"] += dur
                        p_entry["count"] += 1
                        p_buckets = p_entry.setdefault("buckets", {})
                        p_buckets[bkt_key] = int(p_buckets.get(bkt_key, 0) or 0) + 1

                if ev.eventType in SESSION_WINDOW_EVENT_TYPES:
                    self._session_windows[ev.sessionId] = _compute_session_window_state(
                        self._session_windows.get(ev.sessionId),
                        session_id=ev.sessionId,
                        install_id=ev.installId,
                        event_type=ev.eventType,
                        effective_ts=effective_ts,
                        expire_dt=expire_dt,
                    )

                # Historical geographic aggregation uses server ingestion time, excludes offline/stale replays & heartbeats
                if (
                    not ev.isOfflineReplay
                    and (current_ms - effective_ts) <= 3_600_000
                    and not is_heartbeat
                    and ev.eventType in GEO_ACTIVITY_EVENT_TYPES
                ):
                    g_bkt = self._hourly_geo.setdefault(
                        ingest_hour_key,
                        {
                            "unmappedEvents": 0,
                            "unmappedErrorEvents": 0,
                            "outsideNigeriaEvents": 0,
                            "outsideNigeriaErrorEvents": 0,
                            "states": {},
                        },
                    )
                    if effective_geo.is_ng_state and effective_geo.state_code:
                        s_entry = g_bkt["states"].setdefault(
                            effective_geo.state_code,
                            {
                                "activityEvents": 0,
                                "sessionsStarted": 0,
                                "screenViews": 0,
                                "featureUses": 0,
                                "errorEvents": 0,
                                "errors": {},
                            },
                        )
                        s_entry["activityEvents"] += 1
                        if ev.eventType == "app_session_started":
                            s_entry["sessionsStarted"] += 1
                        elif ev.eventType == "screen_viewed":
                            s_entry["screenViews"] += 1
                        elif ev.eventType == "feature_used":
                            s_entry["featureUses"] += 1
                        elif ev.eventType == "app_error_observed":
                            s_entry["errorEvents"] += 1
                            if ev.errorCategory:
                                s_entry["errors"][ev.errorCategory] = s_entry["errors"].get(ev.errorCategory, 0) + 1
                    elif effective_geo.kind == "outside_ng":
                        g_bkt["outsideNigeriaEvents"] += 1
                        if ev.eventType == "app_error_observed":
                            g_bkt["outsideNigeriaErrorEvents"] += 1
                    else:
                        g_bkt["unmappedEvents"] += 1
                        if ev.eventType == "app_error_observed":
                            g_bkt["unmappedErrorEvents"] += 1

                # Live active session updates ONLY for real-time non-replay events inside active window
                if not ev.isOfflineReplay and (current_ms - effective_ts) <= LIVE_SESSION_WINDOW_MS:
                    existing_sess = self._live_sessions.get(ev.sessionId)
                    if ev.eventType in (
                        "app_session_started",
                        "app_session_heartbeat",
                        "screen_viewed",
                        "feature_used",
                    ):
                        prev_ended_at = int(existing_sess.get("endedAtMs", 0)) if existing_sess else 0
                        if existing_sess and existing_sess.get("ended") and effective_ts <= prev_ended_at:
                            continue
                        live_updated += 1
                        live_geo_kind = effective_geo.kind
                        live_geo_code = effective_geo.state_code if effective_geo.is_ng_state else None
                        live_geo_exp = current_ms + GEO_LIVE_TTL_MS
                        # Preserve existing unexpired state if current request was unmapped
                        if (
                            live_geo_kind == "unmapped"
                            and existing_sess
                            and int(existing_sess.get("geoExpireAtMs", 0) or 0) > current_ms
                            and existing_sess.get("geoKind") in ("ng_state", "outside_ng")
                        ):
                            live_geo_kind = str(existing_sess.get("geoKind"))
                            live_geo_code = existing_sess.get("geoStateCode")
                            live_geo_exp = int(existing_sess.get("geoExpireAtMs", live_geo_exp))
                        self._live_sessions[ev.sessionId] = {
                            "sessionId": ev.sessionId,
                            "installId": ev.installId,
                            "versionName": ev.versionName,
                            "versionCode": ev.versionCode,
                            "lastHeartbeatAtMs": max(
                                effective_ts,
                                int(existing_sess.get("lastHeartbeatAtMs", 0)) if existing_sess else 0,
                            ),
                            "ended": False,
                            "endedAtMs": prev_ended_at,
                            "expireAt": expire_dt,
                            "geoKind": live_geo_kind,
                            "geoStateCode": live_geo_code,
                            "geoExpireAtMs": live_geo_exp,
                        }
                    elif ev.eventType == "app_session_ended":
                        prev_hb = int(existing_sess.get("lastHeartbeatAtMs", 0)) if existing_sess else 0
                        prev_ended = int(existing_sess.get("endedAtMs", 0)) if existing_sess else 0
                        new_hb = max(effective_ts, prev_hb)
                        new_ended = max(effective_ts, prev_ended)
                        self._live_sessions[ev.sessionId] = {
                            "sessionId": ev.sessionId,
                            "installId": ev.installId,
                            "versionName": ev.versionName,
                            "versionCode": ev.versionCode,
                            "lastHeartbeatAtMs": new_hb,
                            "ended": new_ended >= prev_hb,
                            "endedAtMs": new_ended,
                            "expireAt": expire_dt,
                        }

        return {
            "acceptedCount": accepted,
            "skippedDuplicates": duplicates,
            "liveUpdated": live_updated,
        }

    def get_overview(self, range_key: AnalyticsRange = "4d", *, now_ms: Optional[int] = None, force_refresh: bool = False) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)

        with self._lock:
            live_cutoff = current_ms - LIVE_SESSION_WINDOW_MS
            active_live_list = [
                s
                for s in self._live_sessions.values()
                if not s.get("ended")
                and not _is_doc_expired(s, now_dt)
                and int(s.get("lastHeartbeatAtMs", 0)) >= live_cutoff
            ]
            live_sessions = len(active_live_list)
            live_installs = len({str(s.get("installId") or "") for s in active_live_list if s.get("installId")})
            live_geo_states: Dict[str, int] = {}
            live_geo_unmapped = 0
            live_geo_outside_ng = 0
            for s in active_live_list:
                g_exp = int(s.get("geoExpireAtMs", 0) or 0)
                g_kind = str(s.get("geoKind") or "unmapped") if g_exp > current_ms else "unmapped"
                g_code = s.get("geoStateCode") if g_exp > current_ms else None
                if g_kind == "ng_state" and g_code in NIGERIA_STATES:
                    live_geo_states[str(g_code)] = live_geo_states.get(str(g_code), 0) + 1
                elif g_kind == "outside_ng":
                    live_geo_outside_ng += 1
                else:
                    live_geo_unmapped += 1
            inmem_geo_activity = build_geo_activity_payload(
                now_dt=now_dt,
                hourly_geo_by_key=self._hourly_geo,
                live_state_counts=live_geo_states,
                live_unmapped_sessions=live_geo_unmapped,
                live_outside_ng_sessions=live_geo_outside_ng,
            )

            cutoff_30d = current_ms - (30 * 24 * 60 * 60 * 1000)
            cutoff_7d = current_ms - (7 * 24 * 60 * 60 * 1000)
            cutoff_24h = current_ms - (24 * 60 * 60 * 1000)
            range_cutoff = _range_cutoff_ms(range_key, current_ms)
            retention_cutoff = current_ms - RETENTION_WINDOW_MS

            known_installs_count = 0
            new_installs_24h = 0
            new_installs_7d = 0
            dau_count = 0
            wau_count = 0
            mau_count = 0
            range_installs_count = 0
            version_entries: Dict[str, Dict[str, Any]] = {}
            missing_version_install_count = 0

            for doc in self._installs.values():
                if _is_doc_expired(doc, now_dt):
                    continue
                last_seen = int(doc.get("lastSeenAtMs", 0) or 0)
                if last_seen < retention_cutoff:
                    continue
                known_installs_count += 1
                first_seen = int(doc.get("firstSeenAtMs", 0) or 0)
                if first_seen >= cutoff_24h:
                    new_installs_24h += 1
                if first_seen >= cutoff_7d:
                    new_installs_7d += 1
                raw_activity = doc.get("lastActivityAtMs")
                activity_ts = int(raw_activity) if raw_activity is not None else last_seen

                if activity_ts >= cutoff_30d:
                    mau_count += 1
                if activity_ts >= cutoff_7d:
                    wau_count += 1
                if activity_ts >= cutoff_24h:
                    dau_count += 1
                if activity_ts >= range_cutoff:
                    range_installs_count += 1
                    ver = _extract_version_entry(doc)
                    if ver is None:
                        missing_version_install_count += 1
                    else:
                        label, v_name, v_code = ver
                        entry = version_entries.setdefault(
                            label,
                            {
                                "label": label,
                                "versionName": v_name,
                                "versionCode": v_code,
                                "count": 0,
                            },
                        )
                        entry["count"] += 1

            days_count = _range_days_count(range_key)
            target_days = [
                (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
                for offset in reversed(range(days_count))
            ]

            total_events = 0
            total_raw_signals = 0
            total_sessions = 0
            total_screens = 0
            total_features = 0
            total_errors = 0
            screen_totals: Dict[str, int] = {}
            feature_totals: Dict[str, int] = {}
            error_totals: Dict[str, int] = {}
            perf_totals: Dict[str, Dict[str, int]] = {}
            enforcement_totals: Dict[str, int] = {}

            raw_trend: List[Dict[str, Any]] = []
            if range_key == "24h":
                for offset in reversed(range(24)):
                    dt = now_dt - timedelta(hours=offset)
                    hk = dt.strftime("%Y-%m-%dT%H")
                    hr_start_dt = dt.replace(minute=0, second=0, microsecond=0)
                    hr_start_ms = int(hr_start_dt.timestamp() * 1000)
                    hr_end_ms = hr_start_ms + 3_600_000
                    hb = self._hourly.get(hk, {})
                    total_events += int(hb.get("eventsCount", 0))
                    total_raw_signals += int(hb.get("rawSignalsCount", hb.get("eventsCount", 0)))
                    total_sessions += int(hb.get("sessionsStarted", 0))
                    total_screens += int(hb.get("screenViews", 0))
                    total_features += int(hb.get("featureUses", 0))
                    total_errors += int(hb.get("errorsCount", 0))
                    _merge_nested_counts(screen_totals, hb.get("screens") or {})
                    _merge_nested_counts(feature_totals, hb.get("features") or {})
                    _merge_nested_counts(error_totals, hb.get("errors") or {})
                    _merge_perf_counts(perf_totals, hb.get("perf") or {})
                    _merge_enforcement_counts(enforcement_totals, hb.get("enforcementChecks") or {})
                    raw_trend.append(
                        {
                            "bucketLabel": dt.strftime("%H:00"),
                            "timestampIso": dt.strftime("%Y-%m-%dT%H:00:00Z"),
                            "startMs": hr_start_ms,
                            "endMs": hr_end_ms,
                            "eventsCount": int(hb.get("eventsCount", 0)),
                            "sessionsStarted": int(hb.get("sessionsStarted", 0)),
                            "screenViews": int(hb.get("screenViews", 0)),
                            "featureUses": int(hb.get("featureUses", 0)),
                        }
                    )
            else:
                for day in target_days:
                    b = self._daily.get(day) or {}
                    day_start_dt = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    day_start_ms = int(day_start_dt.timestamp() * 1000)
                    day_end_ms = day_start_ms + 86_400_000
                    total_events += int(b.get("eventsCount", 0))
                    total_raw_signals += int(b.get("rawSignalsCount", b.get("eventsCount", 0)))
                    total_sessions += int(b.get("sessionsStarted", 0))
                    total_screens += int(b.get("screenViews", 0))
                    total_features += int(b.get("featureUses", 0))
                    total_errors += int(b.get("errorsCount", 0))
                    _merge_nested_counts(screen_totals, b.get("screens") or {})
                    _merge_nested_counts(feature_totals, b.get("features") or {})
                    _merge_nested_counts(error_totals, b.get("errors") or {})
                    _merge_perf_counts(perf_totals, b.get("perf") or {})
                    _merge_enforcement_counts(enforcement_totals, b.get("enforcementChecks") or {})
                    raw_trend.append(
                        {
                            "bucketLabel": day[5:],
                            "timestampIso": f"{day}T00:00:00Z",
                            "startMs": day_start_ms,
                            "endMs": day_end_ms,
                            "eventsCount": int(b.get("eventsCount", 0)),
                            "sessionsStarted": int(b.get("sessionsStarted", 0)),
                            "screenViews": int(b.get("screenViews", 0)),
                            "featureUses": int(b.get("featureUses", 0)),
                        }
                    )

            earliest_start_ms = int(raw_trend[0]["startMs"]) if raw_trend else current_ms
            windows = [
                w
                for w in self._session_windows.values()
                if not _is_doc_expired(w, now_dt) and int(w.get("endMs", 0)) >= earliest_start_ms
            ]
            has_prior_session = any(
                bool(w.get("hasExplicitStart", False)) and int(w.get("startMs", 0)) < earliest_start_ms
                for w in self._session_windows.values()
                if not _is_doc_expired(w, now_dt)
            ) or any(
                int(db.get("sessionsStarted", 0) or 0) > 0
                for dk, db in self._daily.items()
                if dk < (target_days[0] if target_days else "")
            )
            trend, dropped_buckets, backfilled_buckets = _finalize_trend_with_session_sanity_and_stats(
                raw_trend,
                windows,
                has_prior_session_before_range=has_prior_session,
            )
            window_start_iso = raw_trend[0]["timestampIso"] if raw_trend else now_dt.isoformat().replace("+00:00", "Z")
            window_end_iso = (
                datetime.fromtimestamp(int(raw_trend[-1]["endMs"]) / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                if raw_trend
                else now_dt.isoformat().replace("+00:00", "Z")
            )
            install_cutoff_iso = datetime.fromtimestamp(range_cutoff / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")

        return _format_overview_response(
            range_key=range_key,
            now_dt=now_dt,
            live_active_sessions=live_sessions,
            live_active_installs=live_installs,
            known_installs=known_installs_count,
            lifetime_installs=max(len(self._lifetime_install_ids), known_installs_count),
            lifetime_installs_exact=True,
            lifetime_installs_source="lifetime_counter",
            new_installs_24h=new_installs_24h,
            new_installs_7d=new_installs_7d,
            active_installs=range_installs_count,
            dau=dau_count,
            wau=wau_count,
            mau=mau_count,
            total_sessions=total_sessions,
            total_events=total_events,
            total_raw_signals=total_raw_signals,
            total_screen_views=total_screens,
            total_feature_uses=total_features,
            total_errors=total_errors,
            screen_totals=screen_totals,
            feature_totals=feature_totals,
            error_totals=error_totals,
            perf_totals=perf_totals,
            enforcement_totals=enforcement_totals,
            version_entries=version_entries,
            missing_version_install_count=missing_version_install_count,
            trend=trend,
            geo_activity=inmem_geo_activity,
            data_quality={
                "cacheStatus": "bypass",
                "windowSemantics": "rolling_24h_hourly" if range_key == "24h" else "utc_calendar_days",
                "windowStartIso": window_start_iso,
                "windowEndIso": window_end_iso,
                "installCutoffIso": install_cutoff_iso,
                "truncated": {
                    "liveSessions": False,
                    "installs": False,
                    "sessionWindows": False,
                },
                "limits": {
                    "liveSessions": 500,
                    "installs": 2000,
                    "sessionWindows": 2000,
                },
                "droppedContradictoryBuckets": dropped_buckets,
                "backfilledSessionBuckets": backfilled_buckets,
            },
        )

    def get_installs_history(
        self,
        range_key: InstallHistoryRange = "30d",
        *,
        now_ms: Optional[int] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        _ = force_refresh
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        with self._lock:
            counts_by_day: Dict[str, int] = dict(self._daily_new_installs)
            first_seen_overlay: Dict[str, int] = {}
            for doc in self._installs.values():
                if _is_doc_expired(doc, now_dt):
                    continue
                fs = doc.get("firstSeenAtMs")
                if fs is not None and int(fs or 0) > 0:
                    dkey = _day_key(int(fs))
                    first_seen_overlay[dkey] = first_seen_overlay.get(dkey, 0) + 1
            for dkey, cnt in first_seen_overlay.items():
                counts_by_day[dkey] = max(counts_by_day.get(dkey, 0), cnt)
            lifetime_total = len(self._lifetime_install_ids)
        return _format_installs_history_response(
            range_key=range_key,
            now_dt=now_dt,
            counts_by_day=counts_by_day,
            lifetime_installs=lifetime_total,
            lifetime_installs_exact=True,
        )

    def get_recent_telemetry_window(self, hours: int = 2, *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        """Lightweight rollup over the most recent N hourly buckets (no install/session scans)."""
        safe_hours = max(1, min(24, int(hours)))
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        total_events = 0
        total_errors = 0
        feature_totals: Dict[str, int] = {}
        error_totals: Dict[str, int] = {}
        perf_totals: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            live_cutoff = current_ms - LIVE_SESSION_WINDOW_MS
            live_sessions = sum(
                1
                for s in self._live_sessions.values()
                if not s.get("ended")
                and not _is_doc_expired(s, now_dt)
                and int(s.get("lastHeartbeatAtMs", 0)) >= live_cutoff
            )
            for offset in range(safe_hours):
                dt = now_dt - timedelta(hours=offset)
                hk = dt.strftime("%Y-%m-%dT%H")
                hb = self._hourly.get(hk, {})
                total_events += int(hb.get("eventsCount", 0))
                total_errors += int(hb.get("errorsCount", 0))
                _merge_nested_counts(feature_totals, hb.get("features") or {})
                _merge_nested_counts(error_totals, hb.get("errors") or {})
                _merge_perf_counts(perf_totals, hb.get("perf") or {})
        perf_summary = []
        for mid, mdata in sorted(perf_totals.items()):
            cnt = int(mdata.get("count", 0))
            if cnt > 0:
                perf_summary.append({
                    "id": mid,
                    "count": cnt,
                    "avgMs": round(int(mdata.get("sumMs", 0)) / cnt),
                    "p95Ms": estimate_histogram_p95_ms(mdata.get("buckets") or {}),
                })
        return {
            "windowHours": safe_hours,
            "kpis": {
                "totalEvents": total_events,
                "totalErrorEvents": total_errors,
                "liveActiveSessions": live_sessions,
            },
            "errorBreakdown": [{"id": k, "count": v} for k, v in error_totals.items()],
            "topFeatures": [{"id": k, "count": v} for k, v in feature_totals.items()],
            "performanceSummary": perf_summary,
        }


def _format_overview_response(
    *,
    range_key: AnalyticsRange,
    now_dt: datetime,
    live_active_sessions: int,
    live_active_installs: int,
    known_installs: int,
    active_installs: int,
    dau: int,
    wau: int,
    mau: int,
    total_sessions: int,
    total_events: int,
    total_raw_signals: int,
    total_screen_views: int,
    total_feature_uses: int,
    total_errors: int,
    screen_totals: Dict[str, int],
    feature_totals: Dict[str, int],
    error_totals: Dict[str, int],
    perf_totals: Dict[str, Dict[str, Any]],
    enforcement_totals: Dict[str, int],
    version_entries: Dict[str, Dict[str, Any]],
    missing_version_install_count: int,
    trend: List[Dict[str, Any]],
    enforcement_mode: str = "disabled",
    lifetime_installs: Optional[int] = None,
    lifetime_installs_exact: bool = False,
    lifetime_installs_source: str = "retention_window_45d",
    new_installs_24h: Optional[int] = None,
    new_installs_7d: Optional[int] = None,
    geo_activity: Optional[Dict[str, Any]] = None,
    data_quality: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    top_screens = [
        {"id": sid, "label": ALLOWED_SCREEN_IDS.get(sid, sid), "count": cnt}
        for sid, cnt in sorted(screen_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    top_features = [
        {"id": fid, "label": ALLOWED_FEATURE_IDS.get(fid, fid), "count": cnt}
        for fid, cnt in sorted(feature_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    error_breakdown = [
        {"id": cid, "label": ALLOWED_ERROR_CATEGORIES.get(cid, cid), "count": cnt}
        for cid, cnt in sorted(error_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    performance_summary = []
    for mid, mdata in sorted(perf_totals.items()):
        sample_count = int(mdata.get("count", 0))
        if sample_count <= 0:
            continue
        p95_ms = estimate_histogram_p95_ms(mdata.get("buckets") or {})
        performance_summary.append(
            {
                "id": mid,
                "label": ALLOWED_PERFORMANCE_METRICS.get(mid, mid),
                "count": sample_count,
                "avgMs": round(int(mdata.get("sumMs", 0)) / sample_count),
                "p95Ms": p95_ms,
                "p95IsApproximate": True,
            }
        )
    known_ver_installs = sum(int(entry.get("count", 0)) for entry in version_entries.values())
    total_period_installs = known_ver_installs + missing_version_install_count
    sorted_versions = sorted(
        version_entries.values(),
        key=lambda e: (-int(e["count"]), str(e["label"])),
    )
    version_distribution = [
        {
            "label": entry["label"],
            "versionName": entry["versionName"],
            "versionCode": entry["versionCode"],
            "count": int(entry["count"]),
            "sharePercent": round((int(entry["count"]) / total_period_installs) * 100.0, 1) if total_period_installs > 0 else 0.0,
        }
        for entry in sorted_versions[:8]
    ]
    other_versions_count = sum(int(e["count"]) for e in sorted_versions[8:])
    other_versions_share = (
        round((other_versions_count / total_period_installs) * 100.0, 1)
        if total_period_installs > 0 and other_versions_count > 0
        else 0.0
    )
    peak_sessions_active = max((int(b.get("sessionsActive", 0) or 0) for b in trend), default=0) if trend else 0
    raw_dq = dict(data_quality or {})
    raw_trunc = raw_dq.get("truncated") if isinstance(raw_dq.get("truncated"), dict) else {}
    raw_limits = raw_dq.get("limits") if isinstance(raw_dq.get("limits"), dict) else {}
    now_iso = now_dt.isoformat().replace("+00:00", "Z")
    default_window_start = trend[0]["timestampIso"] if trend else now_iso
    dq_payload: Dict[str, Any] = {
        "cacheStatus": str(raw_dq.get("cacheStatus") or "bypass"),
        "windowSemantics": str(
            raw_dq.get("windowSemantics") or ("rolling_24h_hourly" if range_key == "24h" else "utc_calendar_days")
        ),
        "windowStartIso": str(raw_dq.get("windowStartIso") or default_window_start),
        "windowEndIso": str(raw_dq.get("windowEndIso") or now_iso),
        "installCutoffIso": str(raw_dq.get("installCutoffIso") or default_window_start),
        "truncated": {
            "liveSessions": bool(raw_trunc.get("liveSessions", raw_dq.get("liveSessionsTruncated", False))),
            "installs": bool(raw_trunc.get("installs", raw_dq.get("installsTruncated", False))),
            "sessionWindows": bool(raw_trunc.get("sessionWindows", raw_dq.get("sessionWindowsTruncated", False))),
        },
        "limits": {
            "liveSessions": int(raw_limits.get("liveSessions", 500)),
            "installs": int(raw_limits.get("installs", 2000)),
            "sessionWindows": int(raw_limits.get("sessionWindows", 2000)),
        },
        "droppedContradictoryBuckets": int(raw_dq.get("droppedContradictoryBuckets", 0) or 0),
        "backfilledSessionBuckets": int(raw_dq.get("backfilledSessionBuckets", 0) or 0),
        "versionCoveragePercent": (
            round((known_ver_installs / total_period_installs) * 100.0, 1) if total_period_installs > 0 else 100.0
        ),
        "missingVersionInstalls": missing_version_install_count,
        "versionDistributionTruncated": other_versions_count > 0,
        "otherVersionsCount": other_versions_count,
        "otherVersionsSharePercent": other_versions_share,
    }
    return {
        "range": range_key,
        "generatedAt": now_dt.isoformat().replace("+00:00", "Z"),
        "collectionEnabled": True,
        "pausedReason": "",
        "liveWindowMinutes": LIVE_SESSION_WINDOW_MS // 60000,
        "retentionDays": RETENTION_DAYS,
        "ttlPolicyConfirmed": False,
        "ttlPolicyNote": (
            f"Analytics records carry {RETENTION_DAYS}-day expiration timestamps and records older than "
            f"{RETENTION_DAYS} days are excluded on read and ingestion, but automatic Firestore server-side "
            "deletion is not confirmed unless Blaze billing and Firestore TTL policies are enabled."
        ),
        "missingVersionInstallCount": missing_version_install_count,
        "otherVersionsCount": other_versions_count,
        "otherVersionsSharePercent": other_versions_share,
        "dataQuality": dq_payload,
        "kpis": {
            "liveActiveSessions": live_active_sessions,
            "liveActiveInstalls": live_active_installs,
            "knownInstalls": known_installs,
            "lifetimeInstalls": lifetime_installs,
            "lifetimeInstallsExact": lifetime_installs_exact,
            "lifetimeInstallsSource": lifetime_installs_source,
            "newInstalls24h": new_installs_24h,
            "newInstalls7d": new_installs_7d,
            "activeInstalls": active_installs,
            "dau": dau,
            "wau": wau,
            "mau": mau,
            "stickinessPercent": round((dau / mau) * 100.0, 1) if mau > 0 else None,
            "totalSessions": total_sessions,
            "peakSessionsActive": peak_sessions_active,
            "totalEvents": total_events,
            "totalRawSignals": total_raw_signals,
            "totalScreenViews": total_screen_views,
            "screensPerSession": round(total_screen_views / total_sessions, 2) if total_sessions > 0 else None,
            "totalFeatureUses": total_feature_uses,
            "totalErrorEvents": total_errors,
            "errorRatePercent": round((total_errors / total_events) * 100.0, 2) if total_events > 0 else None,
        },
        "trend": trend,
        "topScreens": top_screens,
        "topFeatures": top_features,
        "errorBreakdown": error_breakdown,
        "performanceSummary": performance_summary,
        "versionEnforcementSummary": {
            "mode": enforcement_mode,
            "supported": int(enforcement_totals.get("supported", 0)),
            "belowMinimum": int(enforcement_totals.get("below_minimum", 0)),
            "missingVersion": int(enforcement_totals.get("missing_version", 0)),
            "malformedVersion": int(enforcement_totals.get("malformed_version", 0)),
            "blocked": int(enforcement_totals.get("blocked", 0)),
        },
        "versionDistribution": version_distribution,
        "geoActivity": geo_activity,
    }


def _format_installs_history_response(
    *,
    range_key: InstallHistoryRange,
    now_dt: datetime,
    counts_by_day: Dict[str, int],
    lifetime_installs: Optional[int],
    lifetime_installs_exact: bool,
) -> Dict[str, Any]:
    end_date = now_dt.date()
    tracked_days = sorted(d for d, c in counts_by_day.items() if c > 0)
    earliest_day = tracked_days[0] if tracked_days else None

    if range_key == "7d":
        start_date = end_date - timedelta(days=6)
    elif range_key == "30d":
        start_date = end_date - timedelta(days=29)
    elif range_key == "90d":
        start_date = end_date - timedelta(days=89)
    else:
        # "all": start from earliest tracked day (at least 7 days shown, capped at 730 days)
        default_start = end_date - timedelta(days=6)
        if earliest_day:
            try:
                parsed_earliest = datetime.strptime(earliest_day, "%Y-%m-%d").date()
                start_date = min(parsed_earliest, default_start)
            except ValueError:
                start_date = default_start
        else:
            start_date = default_start
        min_allowed = end_date - timedelta(days=729)
        if start_date < min_allowed:
            start_date = min_allowed

    points: List[Dict[str, Any]] = []
    total_in_range = 0
    peak_day: Optional[str] = None
    peak_count = 0
    cur = start_date
    while cur <= end_date:
        day_str = cur.strftime("%Y-%m-%d")
        cnt = max(0, int(counts_by_day.get(day_str, 0) or 0))
        total_in_range += cnt
        if cnt > peak_count:
            peak_count = cnt
            peak_day = day_str
        points.append({
            "day": day_str,
            "timestampIso": f"{day_str}T00:00:00Z",
            "count": cnt,
        })
        cur += timedelta(days=1)

    tracked_total = sum(max(0, int(c or 0)) for c in counts_by_day.values())
    start_str = start_date.strftime("%Y-%m-%d")
    missing_earlier_installs = bool(
        not lifetime_installs_exact
        or lifetime_installs is None
        or lifetime_installs > tracked_total
    )
    has_historical_gap = bool(
        (earliest_day and earliest_day > start_str and missing_earlier_installs)
        or (
            lifetime_installs_exact
            and lifetime_installs is not None
            and lifetime_installs > tracked_total
        )
    )

    coverage_note = ""
    if earliest_day and has_historical_gap:
        try:
            ed = datetime.strptime(earliest_day, "%Y-%m-%d")
            ed_label = f"{ed.strftime('%a')}, {ed.day} {ed.strftime('%b %Y')}"
        except ValueError:
            ed_label = earliest_day
        coverage_note = (
            f"Daily install counts tracked since {ed_label}. "
            "Earlier installs are included in your lifetime total."
        )
    elif earliest_day is None:
        coverage_note = "Daily install tracking starts with your next new installation."

    day_count = max(1, len(points))
    return {
        "range": range_key,
        "generatedAt": now_dt.isoformat().replace("+00:00", "Z"),
        "startDay": start_str,
        "endDay": end_date.strftime("%Y-%m-%d"),
        "daysCount": len(points),
        "totalInRange": total_in_range,
        "averagePerDay": round(total_in_range / day_count, 1),
        "peakDay": peak_day,
        "peakCount": peak_count,
        "earliestTrackedDay": earliest_day,
        "trackedTotal": tracked_total,
        "lifetimeInstalls": lifetime_installs,
        "lifetimeInstallsExact": lifetime_installs_exact,
        "hasHistoricalGap": has_historical_gap,
        "coverageNote": coverage_note,
        "points": points,
    }


def _apply_legacy_dotted_subkey(bucket: Dict[str, Any], subkey: str, raw_val: Any) -> None:
    """
    Merges a legacy literal dotted Firestore key (e.g. 'features.assistant_chat' or
    'perf.app_startup_ms.sumMs') into a normalized rollup bucket without double-counting.
    """
    if subkey in ("eventsCount", "rawSignalsCount", "sessionsStarted", "screenViews", "featureUses", "errorsCount"):
        bucket[subkey] = int(bucket.get(subkey, 0) or 0) + int(raw_val or 0)
        if subkey == "rawSignalsCount":
            bucket["_hasRawSignals"] = True
        return
    parts = subkey.split(".")
    if len(parts) == 2 and parts[0] in ("screens", "features", "errors", "enforcementChecks"):
        target = bucket.setdefault(parts[0], {})
        target[parts[1]] = int(target.get(parts[1], 0) or 0) + int(raw_val or 0)
        return
    if parts[0] == "perf" and len(parts) == 3 and parts[2] in ("sumMs", "count"):
        perf_entry = bucket.setdefault("perf", {}).setdefault(parts[1], {"sumMs": 0, "count": 0, "buckets": {}})
        perf_entry[parts[2]] = int(perf_entry.get(parts[2], 0) or 0) + int(raw_val or 0)
        return
    if parts[0] == "perf" and len(parts) == 4 and parts[2] == "buckets":
        perf_entry = bucket.setdefault("perf", {}).setdefault(parts[1], {"sumMs": 0, "count": 0, "buckets": {}})
        b_map = perf_entry.setdefault("buckets", {})
        b_map[parts[3]] = int(b_map.get(parts[3], 0) or 0) + int(raw_val or 0)


def _extract_firestore_daily_bucket(doc: Dict[str, Any]) -> Dict[str, Any]:
    bucket = _new_rollup_bucket()
    bucket["eventsCount"] = int(doc.get("eventsCount", 0) or 0)
    has_raw = "rawSignalsCount" in doc
    bucket["rawSignalsCount"] = int(doc.get("rawSignalsCount", 0) or 0) if has_raw else 0
    bucket["sessionsStarted"] = int(doc.get("sessionsStarted", 0) or 0)
    bucket["screenViews"] = int(doc.get("screenViews", 0) or 0)
    bucket["featureUses"] = int(doc.get("featureUses", 0) or 0)
    bucket["errorsCount"] = int(doc.get("errorsCount", 0) or 0)
    _merge_nested_counts(bucket["screens"], doc.get("screens") or {})
    _merge_nested_counts(bucket["features"], doc.get("features") or {})
    _merge_nested_counts(bucket["errors"], doc.get("errors") or {})
    _merge_perf_counts(bucket["perf"], doc.get("perf") or {})
    _merge_nested_counts(bucket["enforcementChecks"], doc.get("enforcementChecks") or {})

    for key, val in doc.items():
        if "." in key and not key.startswith("hourly."):
            _apply_legacy_dotted_subkey(bucket, key, val)

    if not has_raw and not bucket.pop("_hasRawSignals", False):
        bucket["rawSignalsCount"] = bucket["eventsCount"]
    else:
        bucket.pop("_hasRawSignals", None)
    return bucket


def _extract_firestore_hourly_bucket(doc: Dict[str, Any], hour_str: str) -> Dict[str, Any]:
    bucket = _new_rollup_bucket()
    nested_hb = ((doc.get("hourly") or {}).get(hour_str) or {})
    has_raw = "rawSignalsCount" in nested_hb
    if isinstance(nested_hb, dict):
        bucket["eventsCount"] = int(nested_hb.get("eventsCount", 0) or 0)
        bucket["rawSignalsCount"] = int(nested_hb.get("rawSignalsCount", 0) or 0) if has_raw else 0
        bucket["sessionsStarted"] = int(nested_hb.get("sessionsStarted", 0) or 0)
        bucket["screenViews"] = int(nested_hb.get("screenViews", 0) or 0)
        bucket["featureUses"] = int(nested_hb.get("featureUses", 0) or 0)
        bucket["errorsCount"] = int(nested_hb.get("errorsCount", 0) or 0)
        _merge_nested_counts(bucket["screens"], nested_hb.get("screens") or {})
        _merge_nested_counts(bucket["features"], nested_hb.get("features") or {})
        _merge_nested_counts(bucket["errors"], nested_hb.get("errors") or {})
        _merge_perf_counts(bucket["perf"], nested_hb.get("perf") or {})
        _merge_nested_counts(bucket["enforcementChecks"], nested_hb.get("enforcementChecks") or {})

    prefix = f"hourly.{hour_str}."
    for key, val in doc.items():
        if key.startswith(prefix):
            _apply_legacy_dotted_subkey(bucket, key[len(prefix) :], val)

    if not has_raw and not bucket.pop("_hasRawSignals", False):
        bucket["rawSignalsCount"] = bucket["eventsCount"]
    else:
        bucket.pop("_hasRawSignals", None)
    return bucket


class FirestoreAnalyticsRepository:
    """Firestore-backed aggregated analytics store reusing configured prefix & Firebase Admin SDK."""

    def __init__(self, prefix: Optional[str] = None) -> None:
        self._prefix = (prefix or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox")).strip() or "laterbox"
        self._dedupe_lock = threading.Lock()
        self._seen_event_ids: deque[str] = deque(maxlen=10000)
        self._seen_set: set[str] = set()
        self._db_lock = threading.Lock()
        self._cached_db: Any = None
        self._cached_db_id: Optional[str] = None
        self._enforcement_lock = threading.Lock()
        self._pending_enforcement: Dict[tuple[str, str, str, str], int] = {}
        self._enforcement_flush_inflight = False
        self._overview_lock = threading.Lock()
        self._overview_cache: Dict[str, tuple[Dict[str, Any], float]] = {}
        self._stale_overview_cache: Dict[str, Dict[str, Any]] = {}
        self._installs_snapshot_cache: Optional[tuple[List[Dict[str, Any]], int, float]] = None
        self._windows_snapshot_cache: Optional[tuple[int, List[Dict[str, Any]], int, float]] = None
        from config.service import _SingleFlight

        self._overview_flight = _SingleFlight()
        self._fs_reads = 0
        self._fs_writes = 0
        self._fs_batches = 0
        self._fs_quota_errors = 0
        self._overview_cache_hits = 0
        self._overview_cache_misses = 0

    def get_operational_stats(self) -> Dict[str, Any]:
        from firestore_telemetry import get_firestore_telemetry_snapshot

        with self._overview_lock:
            return {
                "firestoreReads": self._fs_reads,
                "firestoreWrites": self._fs_writes,
                "firestoreBatches": self._fs_batches,
                "firestoreQuotaErrors": self._fs_quota_errors,
                "overviewCacheHits": self._overview_cache_hits,
                "overviewCacheMisses": self._overview_cache_misses,
                "firestoreTelemetry": get_firestore_telemetry_snapshot(),
            }

    def _db(self) -> Any:
        from storage.sqlite_firestore import get_sqlite_firestore_client, is_sqlite_backend_enabled

        with self._db_lock:
            if self._cached_db is not None:
                return self._cached_db
            if is_sqlite_backend_enabled():
                self._cached_db = get_sqlite_firestore_client()
                self._cached_db_id = "sqlite"
                return self._cached_db
        fb_firestore = _get_fb_firestore()
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        with self._db_lock:
            if self._cached_db is not None and self._cached_db_id == database_id:
                return self._cached_db
            app = get_firebase_app()
            client = (
                fb_firestore.client(app=app, database_id=database_id)
                if database_id
                else fb_firestore.client(app=app)
            )
            from config.repository import FirestoreConfigRepository

            client = FirestoreConfigRepository._configure_rest_transport(client)
            self._cached_db = client
            self._cached_db_id = database_id
            return client

    def _reset_db_client(self) -> None:
        with self._db_lock:
            self._cached_db = None
            self._cached_db_id = None

    def _is_event_id_seen_local(self, event_id: str) -> bool:
        with self._dedupe_lock:
            return event_id in self._seen_set

    def _record_event_id_committed_local(self, event_id: str) -> None:
        with self._dedupe_lock:
            if event_id in self._seen_set:
                return
            if len(self._seen_event_ids) == self._seen_event_ids.maxlen:
                oldest = self._seen_event_ids.popleft()
                self._seen_set.discard(oldest)
            self._seen_event_ids.append(event_id)
            self._seen_set.add(event_id)

    def _run_transaction(self, db: Any, fn: Callable[[Any], Any]) -> Any:
        fb_firestore = _get_fb_firestore()
        txn = db.transaction()
        if fb_firestore is not None and hasattr(txn, "_max_attempts"):
            @fb_firestore.transactional
            def _wrapped(transaction: Any) -> Any:
                return fn(transaction)

            return _wrapped(txn)
        if hasattr(txn, "run") and callable(txn.run):
            return txn.run(fn)
        return fn(txn)

    def flush_version_enforcement_checks(self, *, delay_sec: float = 0.0) -> None:
        from firestore_telemetry import (
            get_firestore_quota_retry_after,
            is_firestore_quota_error,
            record_firestore_op,
            trip_firestore_quota_breaker,
        )

        if delay_sec > 0.0:
            time.sleep(delay_sec)
        fb_firestore = _get_fb_firestore()
        inc = fb_firestore.Increment if fb_firestore is not None else (lambda v: v)
        while True:
            with self._enforcement_lock:
                if not self._pending_enforcement:
                    self._enforcement_flush_inflight = False
                    return
                if get_firestore_quota_retry_after(record_short_circuit=True) > 0:
                    # Quota breaker is open; drop best-effort enforcement telemetry instead of hammering Firestore.
                    self._pending_enforcement.clear()
                    self._enforcement_flush_inflight = False
                    return
                batch = dict(self._pending_enforcement)
                self._pending_enforcement.clear()

            try:
                db = self._db()
                daily_col = db.collection(f"{self._prefix}_analytics_daily")
                by_day: Dict[str, Dict[str, Any]] = {}
                for (day, hr, kind, clean), delta in batch.items():
                    kind_key = f"{kind}:{clean}"
                    doc_payload = by_day.setdefault(
                        day,
                        {"day": day, "enforcementChecks": {}, "hourly": {}},
                    )
                    doc_payload["enforcementChecks"][kind_key] = inc(delta)
                    hr_map = doc_payload["hourly"].setdefault(hr, {"enforcementChecks": {}})
                    hr_map["enforcementChecks"][kind_key] = inc(delta)

                for day, payload in by_day.items():
                    doc_ref = daily_col.document(day)
                    try:
                        doc_ref.set(payload, merge=True, timeout=3.0)
                    except TypeError:
                        doc_ref.set(payload, merge=True)
                    self._fs_writes += 1
                    record_firestore_op(repository="analytics", collection="analytics_daily", op_type="write", count=1)
            except Exception as exc:
                # Best-effort telemetry counter; never fail or block live API traffic.
                if is_firestore_quota_error(exc):
                    trip_firestore_quota_breaker(repository="analytics", collection="analytics_daily")
                self._reset_db_client()
                logger.warning("Version-enforcement telemetry flush failed: %s", type(exc).__name__)

    def record_version_enforcement_check(
        self, outcome: str, *, now_ms: Optional[int] = None, client_kind: Optional[str] = None
    ) -> None:
        clean = str(outcome or "").strip()
        if clean not in (
            "supported",
            "below_minimum",
            "missing_version",
            "malformed_version",
            "blocked",
            "web_exempt",
        ):
            return
        # Serverless: a delayed daemon flush thread keeps the invocation billed (30s sleep)
        # and this counter is best-effort. Enforcement decisions are unaffected. Opt in with
        # LATERBOX_ENABLE_ENFORCEMENT_TELEMETRY=1.
        if is_serverless_runtime() and not env_flag("LATERBOX_ENABLE_ENFORCEMENT_TELEMETRY"):
            return
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        day = _day_key(current_ms)
        hr = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc).strftime("%H")
        kind = client_kind or "android"
        try:
            flush_delay = max(0.0, float(os.environ.get("LATERBOX_ENFORCEMENT_FLUSH_INTERVAL_SEC", "30.0") or 30.0))
        except ValueError:
            flush_delay = 30.0
        should_spawn = False
        with self._enforcement_lock:
            key = (day, hr, kind, clean)
            self._pending_enforcement[key] = self._pending_enforcement.get(key, 0) + 1
            if not self._enforcement_flush_inflight:
                self._enforcement_flush_inflight = True
                should_spawn = True
        if should_spawn:
            worker = threading.Thread(
                target=self.flush_version_enforcement_checks,
                kwargs={"delay_sec": flush_delay},
                name="laterbox-enforcement-flush",
                daemon=True,
            )
            worker.start()

    def _build_daily_increment_payload(self, ev: AnalyticsEventInput, effective_ts: int) -> Dict[str, Any]:
        fb_firestore = _get_fb_firestore()
        day = _day_key(effective_ts)
        hr = datetime.fromtimestamp(effective_ts / 1000.0, tz=timezone.utc).strftime("%H")
        inc = fb_firestore.Increment if fb_firestore is not None else (lambda v: v)
        is_activity = ev.eventType in ACTIVITY_EVENT_TYPES
        hourly_entry: Dict[str, Any] = {
            "rawSignalsCount": inc(1),
        }
        payload: Dict[str, Any] = {
            "day": day,
            "rawSignalsCount": inc(1),
        }
        if is_activity:
            payload["eventsCount"] = inc(1)
            hourly_entry["eventsCount"] = inc(1)
        if ev.eventType == "app_session_started":
            payload["sessionsStarted"] = inc(1)
            hourly_entry["sessionsStarted"] = inc(1)
        elif ev.eventType == "screen_viewed" and ev.screenId:
            payload["screenViews"] = inc(1)
            payload["screens"] = {ev.screenId: inc(1)}
            hourly_entry["screenViews"] = inc(1)
            hourly_entry["screens"] = {ev.screenId: inc(1)}
        elif ev.eventType == "feature_used" and ev.featureId:
            payload["featureUses"] = inc(1)
            payload["features"] = {ev.featureId: inc(1)}
            hourly_entry["featureUses"] = inc(1)
            hourly_entry["features"] = {ev.featureId: inc(1)}
        elif ev.eventType == "app_error_observed" and ev.errorCategory:
            payload["errorsCount"] = inc(1)
            payload["errors"] = {ev.errorCategory: inc(1)}
            hourly_entry["errorsCount"] = inc(1)
            hourly_entry["errors"] = {ev.errorCategory: inc(1)}
        elif ev.eventType == "performance_metric" and ev.metricName and ev.durationMs is not None:
            dur = int(ev.durationMs)
            bkt_key = perf_histogram_bucket_key(dur)
            payload["perf"] = {
                ev.metricName: {
                    "sumMs": inc(dur),
                    "count": inc(1),
                    "buckets": {bkt_key: inc(1)},
                }
            }
            hourly_entry["perf"] = {
                ev.metricName: {
                    "sumMs": inc(dur),
                    "count": inc(1),
                    "buckets": {bkt_key: inc(1)},
                }
            }
        payload["hourly"] = {hr: hourly_entry}
        return payload

    def _build_geo_daily_increment_payload(
        self,
        ev: AnalyticsEventInput,
        ingest_ts_ms: int,
        geo_context: GeoContext,
        *,
        effective_ts: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if ev.isOfflineReplay or ev.eventType not in GEO_ACTIVITY_EVENT_TYPES:
            return None
        if effective_ts is not None and (ingest_ts_ms - effective_ts) > 3_600_000:
            return None
        fb_firestore = _get_fb_firestore()
        inc = fb_firestore.Increment if fb_firestore is not None else (lambda v: v)
        ingest_day = _day_key(ingest_ts_ms)
        ingest_hr = datetime.fromtimestamp(ingest_ts_ms / 1000.0, tz=timezone.utc).strftime("%H")
        geo_entry: Dict[str, Any] = {}
        if geo_context.is_ng_state and geo_context.state_code:
            state_inc: Dict[str, Any] = {"activityEvents": inc(1)}
            if ev.eventType == "app_session_started":
                state_inc["sessionsStarted"] = inc(1)
            elif ev.eventType == "screen_viewed":
                state_inc["screenViews"] = inc(1)
            elif ev.eventType == "feature_used":
                state_inc["featureUses"] = inc(1)
            elif ev.eventType == "app_error_observed":
                state_inc["errorEvents"] = inc(1)
                if ev.errorCategory:
                    state_inc["errors"] = {ev.errorCategory: inc(1)}
            geo_entry["states"] = {geo_context.state_code: state_inc}
        elif geo_context.kind == "outside_ng":
            geo_entry["outsideNigeriaEvents"] = inc(1)
            if ev.eventType == "app_error_observed":
                geo_entry["outsideNigeriaErrorEvents"] = inc(1)
        else:
            geo_entry["unmappedEvents"] = inc(1)
            if ev.eventType == "app_error_observed":
                geo_entry["unmappedErrorEvents"] = inc(1)
        return {
            "day": ingest_day,
            "hourly": {ingest_hr: {"geo": geo_entry}},
        }

    def ingest_events(
        self,
        events: List[AnalyticsEventInput],
        *,
        now_ms: Optional[int] = None,
        geo_context: Optional[GeoContext] = None,
    ) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        effective_geo = geo_context if geo_context is not None else UNMAPPED_GEO
        ingest_day = _day_key(current_ms)
        db = self._db()
        events_col = db.collection(f"{self._prefix}_analytics_events")
        daily_col = db.collection(f"{self._prefix}_analytics_daily")
        installs_col = db.collection(f"{self._prefix}_analytics_installs")
        live_col = db.collection(f"{self._prefix}_analytics_live_sessions")
        windows_col = db.collection(f"{self._prefix}_analytics_session_windows")

        accepted = 0
        duplicates = 0
        live_updated = 0
        candidate_events: List[tuple[AnalyticsEventInput, int]] = []
        seen_in_batch: set[str] = set()
        for ev in events:
            effective_ts = _normalize_event_ts(ev.timestampMs, current_ms)
            if effective_ts is None:
                continue
            if ev.eventId in seen_in_batch or self._is_event_id_seen_local(ev.eventId):
                duplicates += 1
                continue
            seen_in_batch.add(ev.eventId)
            candidate_events.append((ev, effective_ts))

        if not candidate_events:
            return {"acceptedCount": 0, "skippedDuplicates": duplicates, "liveUpdated": 0}

        # Fast batched path for real Firestore (reduces N transactions to 1 batch get_all + 1 WriteBatch)
        if hasattr(db, "batch") and hasattr(db, "get_all"):
            from firestore_telemetry import record_firestore_op

            activity_candidates = [
                (ev, ts) for ev, ts in candidate_events if ev.eventType not in HEARTBEAT_ONLY_EVENT_TYPES
            ]
            heartbeat_candidates = [
                (ev, ts) for ev, ts in candidate_events if ev.eventType in HEARTBEAT_ONLY_EVENT_TYPES
            ]

            activity_candidates.sort(key=lambda pair: pair[1])
            heartbeat_candidates.sort(key=lambda pair: pair[1])

            for attempt in range(2):
                if activity_candidates:
                    ev_refs = [events_col.document(ev.eventId) for ev, _ in activity_candidates]
                    ev_snaps = list(db.get_all(ev_refs))
                    self._fs_reads += len(ev_refs)
                    record_firestore_op(
                        repository="analytics",
                        collection="analytics_events",
                        op_type="batch_read",
                        count=len(ev_refs),
                    )
                    filtered_activity: List[tuple[AnalyticsEventInput, int]] = []
                    for (ev, effective_ts), snap in zip(activity_candidates, ev_snaps):
                        if getattr(snap, "exists", False):
                            ev_data = snap.to_dict() or {}
                            state = ev_data.get("state")
                            if state is None or state == "applied":
                                self._record_event_id_committed_local(ev.eventId)
                                duplicates += 1
                                continue
                        filtered_activity.append((ev, effective_ts))
                    activity_candidates = filtered_activity

                candidate_events = sorted(activity_candidates + heartbeat_candidates, key=lambda pair: pair[1])
                if not candidate_events:
                    return {"acceptedCount": 0, "skippedDuplicates": duplicates, "liveUpdated": 0}

                unique_install_ids = sorted({ev.installId for ev, _ in activity_candidates})
                unique_win_sids = sorted({
                    ev.sessionId for ev, _ in activity_candidates if ev.eventType in SESSION_WINDOW_EVENT_TYPES
                })
                unique_live_sids = sorted({
                    ev.sessionId
                    for ev, ts in candidate_events
                    if not ev.isOfflineReplay and (current_ms - ts) <= LIVE_SESSION_WINDOW_MS and ev.eventType in SESSION_WINDOW_EVENT_TYPES
                })

                batch_refs: List[Any] = []
                inst_refs = {iid: installs_col.document(iid) for iid in unique_install_ids}
                win_refs = {sid: windows_col.document(sid) for sid in unique_win_sids}
                live_refs = {sid: live_col.document(sid) for sid in unique_live_sids}
                batch_refs.extend(inst_refs.values())
                batch_refs.extend(win_refs.values())
                batch_refs.extend(live_refs.values())

                existing_inst_by_id: Dict[str, Dict[str, Any]] = {}
                existing_win_by_sid: Dict[str, Dict[str, Any]] = {}
                existing_live_by_sid: Dict[str, Dict[str, Any]] = {}
                if batch_refs:
                    snaps = list(db.get_all(batch_refs))
                    self._fs_reads += len(batch_refs)
                    if inst_refs:
                        record_firestore_op(repository="analytics", collection="analytics_installs", op_type="batch_read", count=len(inst_refs))
                    if win_refs:
                        record_firestore_op(repository="analytics", collection="analytics_session_windows", op_type="batch_read", count=len(win_refs))
                    if live_refs:
                        record_firestore_op(repository="analytics", collection="analytics_live_sessions", op_type="batch_read", count=len(live_refs))
                    idx = 0
                    for iid in unique_install_ids:
                        s = snaps[idx]; idx += 1
                        existing_inst_by_id[iid] = (s.to_dict() or {}) if getattr(s, "exists", False) else {}
                    for sid in unique_win_sids:
                        s = snaps[idx]; idx += 1
                        existing_win_by_sid[sid] = (s.to_dict() or {}) if getattr(s, "exists", False) else {}
                    for sid in unique_live_sids:
                        s = snaps[idx]; idx += 1
                        existing_live_by_sid[sid] = (s.to_dict() or {}) if getattr(s, "exists", False) else {}

                daily_ops: Dict[str, List[Dict[str, Any]]] = {}
                pending_ops: List[tuple[str, Any, Dict[str, Any], bool]] = []
                inst_dirty_ids: set[str] = set()
                newly_registered_install_ids: set[str] = set()
                new_installs_by_day: Dict[str, int] = {}
                win_dirty_sids: set[str] = set()
                live_dirty_sids: set[str] = set()
                live_updated = 0
                for ev, effective_ts in candidate_events:
                    is_heartbeat = ev.eventType in HEARTBEAT_ONLY_EVENT_TYPES
                    day = _day_key(effective_ts)
                    expire_dt = datetime.fromtimestamp((effective_ts + RETENTION_WINDOW_MS) / 1000.0, tz=timezone.utc)
                    if not is_heartbeat:
                        pending_ops.append(("create", events_col.document(ev.eventId), {
                            "createdAtMs": effective_ts,
                            "state": "applied",
                            "expireAt": expire_dt,
                        }, False))
                        daily_ops.setdefault(day, []).append(self._build_daily_increment_payload(ev, effective_ts))
                        geo_daily_inc = self._build_geo_daily_increment_payload(
                            ev, current_ms, effective_geo, effective_ts=effective_ts
                        )
                        if geo_daily_inc is not None:
                            daily_ops.setdefault(ingest_day, []).append(geo_daily_inc)

                    if not is_heartbeat:
                        existing_inst = existing_inst_by_id.get(ev.installId, {})
                        is_brand_new_install = not existing_inst
                        if is_brand_new_install and ev.installId not in newly_registered_install_ids:
                            newly_registered_install_ids.add(ev.installId)
                            new_installs_by_day[day] = new_installs_by_day.get(day, 0) + 1
                        prev_last_seen = int(existing_inst.get("lastSeenAtMs", 0) or 0)
                        prev_last_activity = int(existing_inst.get("lastActivityAtMs", 0) or 0)
                        candidate_activity = effective_ts if ev.eventType in ACTIVITY_EVENT_TYPES else 0
                        new_last_activity = max(prev_last_activity, candidate_activity)
                        should_advance_seen = not existing_inst or prev_last_seen <= effective_ts
                        meaningful_inst_change = (
                            not existing_inst
                            or existing_inst.get("lastDay") != day
                            or existing_inst.get("versionCode") != ev.versionCode
                            or existing_inst.get("versionName") != ev.versionName
                            or (prev_last_activity == 0 and new_last_activity > 0)
                            or (effective_ts - prev_last_seen) >= 600_000
                            or (new_last_activity - prev_last_activity) >= 600_000
                        )
                        if (should_advance_seen or new_last_activity > prev_last_activity) and meaningful_inst_change:
                            inst_payload: Dict[str, Any] = {
                                "installId": ev.installId,
                                "lastActivityAtMs": new_last_activity,
                            }
                            if is_brand_new_install and not existing_inst.get("firstSeenAtMs"):
                                inst_payload["firstSeenAtMs"] = effective_ts
                            if should_advance_seen:
                                inst_payload.update({
                                    "lastSeenAtMs": effective_ts,
                                    "lastDay": day,
                                    "versionLabel": _version_key(ev.versionName, ev.versionCode),
                                    "versionName": ev.versionName,
                                    "versionCode": ev.versionCode,
                                    "expireAt": expire_dt,
                                })
                            existing_inst = {**existing_inst, **inst_payload}
                            existing_inst_by_id[ev.installId] = existing_inst
                            inst_dirty_ids.add(ev.installId)

                        if ev.eventType in SESSION_WINDOW_EVENT_TYPES:
                            existing_win = existing_win_by_sid.get(ev.sessionId, {})
                            new_win = _compute_session_window_state(
                                existing_win,
                                session_id=ev.sessionId,
                                install_id=ev.installId,
                                event_type=ev.eventType,
                                effective_ts=effective_ts,
                                expire_dt=expire_dt,
                            )
                            prev_win_last = int(existing_win.get("lastEventMs", 0) or 0)
                            meaningful_win_change = (
                                not existing_win
                                or bool(existing_win.get("ended", False)) != bool(new_win.get("ended", False))
                                or bool(existing_win.get("hasExplicitStart", False)) != bool(new_win.get("hasExplicitStart", False))
                                or (int(new_win.get("lastEventMs", 0) or 0) - prev_win_last) >= 120_000
                            )
                            if meaningful_win_change:
                                existing_win_by_sid[ev.sessionId] = new_win
                                win_dirty_sids.add(ev.sessionId)

                    if ev.sessionId in live_refs:
                        existing_sess = existing_live_by_sid.get(ev.sessionId, {})
                        prev_hb = int(existing_sess.get("lastHeartbeatAtMs", 0) or 0)
                        prev_ended_at = int(existing_sess.get("endedAtMs", 0) or 0)
                        prev_ended = bool(existing_sess.get("ended", False))
                        if ev.eventType == "app_session_ended":
                            new_hb = max(effective_ts, prev_hb)
                            new_ended_at = max(effective_ts, prev_ended_at)
                            existing_live_by_sid[ev.sessionId] = {
                                "sessionId": ev.sessionId,
                                "installId": ev.installId,
                                "versionName": ev.versionName,
                                "versionCode": ev.versionCode,
                                "lastHeartbeatAtMs": new_hb,
                                "ended": new_ended_at >= prev_hb,
                                "endedAtMs": new_ended_at,
                                "expireAt": expire_dt,
                            }
                            live_dirty_sids.add(ev.sessionId)
                        elif not (prev_ended and effective_ts <= prev_ended_at):
                            if is_heartbeat and existing_sess and not prev_ended and effective_ts <= prev_hb:
                                continue
                            if (
                                not is_heartbeat
                                and ev.eventType != "app_session_started"
                                and existing_sess
                                and not prev_ended
                                and (effective_ts - prev_hb) < 90_000
                            ):
                                continue
                            live_updated += 1
                            live_geo_kind = effective_geo.kind
                            live_geo_code = effective_geo.state_code if effective_geo.is_ng_state else None
                            live_geo_exp = current_ms + GEO_LIVE_TTL_MS
                            if (
                                live_geo_kind == "unmapped"
                                and existing_sess
                                and int(existing_sess.get("geoExpireAtMs", 0) or 0) > current_ms
                                and existing_sess.get("geoKind") in ("ng_state", "outside_ng")
                            ):
                                live_geo_kind = str(existing_sess.get("geoKind"))
                                live_geo_code = existing_sess.get("geoStateCode")
                                live_geo_exp = int(existing_sess.get("geoExpireAtMs", live_geo_exp))
                            existing_live_by_sid[ev.sessionId] = {
                                "sessionId": ev.sessionId,
                                "installId": ev.installId,
                                "versionName": ev.versionName,
                                "versionCode": ev.versionCode,
                                "lastHeartbeatAtMs": max(effective_ts, prev_hb),
                                "ended": False,
                                "endedAtMs": prev_ended_at,
                                "expireAt": expire_dt,
                                "geoKind": live_geo_kind,
                                "geoStateCode": live_geo_code,
                                "geoExpireAtMs": live_geo_exp,
                            }
                            live_dirty_sids.add(ev.sessionId)

                fb_firestore = _get_fb_firestore()
                inc_cls = getattr(fb_firestore, "Increment", None) if fb_firestore is not None else None

                def _unwrap_inc(val: Any) -> Any:
                    if inc_cls is not None and isinstance(val, inc_cls):
                        return getattr(val, "value", 0)
                    return val

                def _merge_nested_increments(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
                    for k, v in src.items():
                        if isinstance(v, dict):
                            sub = dst.get(k)
                            if not isinstance(sub, dict):
                                sub = {}
                                dst[k] = sub
                            _merge_nested_increments(sub, v)
                        elif (inc_cls is not None and isinstance(v, inc_cls)) or isinstance(v, (int, float)):
                            cur = _unwrap_inc(dst.get(k, 0)) if k in dst else 0
                            nxt = _unwrap_inc(v)
                            total = cur + nxt
                            dst[k] = inc_cls(total) if inc_cls is not None else total
                        else:
                            dst[k] = v

                for day, payloads in daily_ops.items():
                    d_ref = daily_col.document(day)
                    day_new_installs = new_installs_by_day.get(day, 0)
                    if day_new_installs > 0:
                        payloads.append({
                            "newInstalls": inc_cls(day_new_installs) if inc_cls is not None else day_new_installs
                        })
                    if len(payloads) == 1:
                        pending_ops.append(("set", d_ref, payloads[0], True))
                    elif payloads:
                        merged_daily: Dict[str, Any] = {}
                        for p in payloads:
                            _merge_nested_increments(merged_daily, p)
                        pending_ops.append(("set", d_ref, merged_daily, True))
                for iid in inst_dirty_ids:
                    inst_payload = existing_inst_by_id.get(iid)
                    if inst_payload:
                        pending_ops.append(("set", inst_refs[iid], inst_payload, True))
                if newly_registered_install_ids:
                    meta_ref = db.collection(f"{self._prefix}_analytics_meta").document("lifetime_counters")
                    delta = len(newly_registered_install_ids)
                    pending_ops.append((
                        "set",
                        meta_ref,
                        {
                            "totalInstalls": inc_cls(delta) if inc_cls is not None else delta,
                            "updatedAtMs": current_ms,
                        },
                        True,
                    ))
                for sid in win_dirty_sids:
                    win_payload = existing_win_by_sid.get(sid)
                    if win_payload:
                        pending_ops.append(("set", win_refs[sid], win_payload, True))
                for sid in live_dirty_sids:
                    sess_payload = existing_live_by_sid.get(sid)
                    if sess_payload:
                        pending_ops.append(("set", live_refs[sid], sess_payload, True))

                try:
                    for start in range(0, len(pending_ops), 400):
                        chunk = pending_ops[start : start + 400]
                        batch = db.batch()
                        for op_kind, ref, data, merge in chunk:
                            if op_kind == "create" and hasattr(batch, "create"):
                                batch.create(ref, data)
                            else:
                                batch.set(ref, data, merge=merge)
                        batch.commit()
                        self._fs_batches += 1
                        self._fs_writes += len(chunk)
                        record_firestore_op(repository="analytics", collection="analytics_batch", op_type="write", count=len(chunk))
                    break
                except Exception as commit_exc:
                    exc_name = type(commit_exc).__name__
                    is_already_exists = exc_name in ("AlreadyExists", "Conflict") or "already exists" in str(commit_exc).lower()
                    if is_already_exists and attempt == 0 and activity_candidates:
                        continue
                    raise

            has_non_heartbeat = False
            for ev, _ in candidate_events:
                self._record_event_id_committed_local(ev.eventId)
                accepted += 1
                if ev.eventType not in HEARTBEAT_ONLY_EVENT_TYPES:
                    has_non_heartbeat = True
            if has_non_heartbeat:
                with self._overview_lock:
                    self._overview_cache.clear()
            return {"acceptedCount": accepted, "skippedDuplicates": duplicates, "liveUpdated": live_updated}

        non_heartbeat_accepted = 0
        for ev, effective_ts in candidate_events:

            day = _day_key(effective_ts)
            expire_dt = datetime.fromtimestamp((effective_ts + RETENTION_WINDOW_MS) / 1000.0, tz=timezone.utc)
            ev_ref = events_col.document(ev.eventId)
            daily_ref = daily_col.document(day)
            inst_ref = installs_col.document(ev.installId)
            is_live_candidate = (
                not ev.isOfflineReplay
                and (current_ms - effective_ts) <= LIVE_SESSION_WINDOW_MS
                and ev.eventType in SESSION_WINDOW_EVENT_TYPES
            )
            sess_ref = live_col.document(ev.sessionId) if is_live_candidate else None
            win_ref = windows_col.document(ev.sessionId) if ev.eventType in SESSION_WINDOW_EVENT_TYPES else None
            is_activity = ev.eventType in ACTIVITY_EVENT_TYPES

            def _apply_event_txn(transaction: Any) -> tuple[bool, bool]:
                ev_snap = ev_ref.get(transaction=transaction)
                if getattr(ev_snap, "exists", False):
                    ev_data = ev_snap.to_dict() or {}
                    state = ev_data.get("state")
                    # Legacy claim docs (no state) or already-applied docs must not be counted twice.
                    if state is None or state == "applied":
                        return (False, False)

                inst_snap = inst_ref.get(transaction=transaction)
                sess_snap = sess_ref.get(transaction=transaction) if sess_ref is not None else None
                win_snap = win_ref.get(transaction=transaction) if win_ref is not None else None

                # Compute all writes only after all transactional reads have completed.
                transaction.set(
                    ev_ref,
                    {
                        "createdAtMs": effective_ts,
                        "state": "applied",
                        "expireAt": expire_dt,
                    },
                )

                transaction.set(daily_ref, self._build_daily_increment_payload(ev, effective_ts), merge=True)
                geo_txn_inc = self._build_geo_daily_increment_payload(
                    ev, current_ms, effective_geo, effective_ts=effective_ts
                )
                if geo_txn_inc is not None:
                    geo_daily_ref = daily_ref if ingest_day == day else daily_col.document(ingest_day)
                    transaction.set(geo_daily_ref, geo_txn_inc, merge=True)

                existing_inst = inst_snap.to_dict() if getattr(inst_snap, "exists", False) else {}
                is_brand_new_txn_install = not existing_inst
                prev_last_seen = int(existing_inst.get("lastSeenAtMs", 0) or 0)
                prev_last_activity = int(existing_inst.get("lastActivityAtMs", 0) or 0)
                candidate_activity = effective_ts if is_activity else 0
                new_last_activity = max(prev_last_activity, candidate_activity)
                should_advance_seen = not existing_inst or prev_last_seen <= effective_ts
                if should_advance_seen or new_last_activity > prev_last_activity:
                    inst_payload: Dict[str, Any] = {
                        "installId": ev.installId,
                        "lastActivityAtMs": new_last_activity,
                    }
                    if is_brand_new_txn_install and not existing_inst.get("firstSeenAtMs"):
                        inst_payload["firstSeenAtMs"] = effective_ts
                    if should_advance_seen:
                        inst_payload.update(
                            {
                                "lastSeenAtMs": effective_ts,
                                "lastDay": day,
                                "versionLabel": _version_key(ev.versionName, ev.versionCode),
                                "versionName": ev.versionName,
                                "versionCode": ev.versionCode,
                                "expireAt": expire_dt,
                            }
                        )
                    transaction.set(inst_ref, inst_payload, merge=True)
                if is_brand_new_txn_install:
                    fb_fs = _get_fb_firestore()
                    inc_fn = getattr(fb_fs, "Increment", None) if fb_fs is not None else None
                    transaction.set(
                        daily_ref,
                        {"newInstalls": inc_fn(1) if inc_fn is not None else 1},
                        merge=True,
                    )
                    meta_ref = db.collection(f"{self._prefix}_analytics_meta").document("lifetime_counters")
                    transaction.set(
                        meta_ref,
                        {
                            "totalInstalls": inc_fn(1) if inc_fn is not None else 1,
                            "updatedAtMs": current_ms,
                        },
                        merge=True,
                    )

                if win_ref is not None:
                    existing_win = win_snap.to_dict() if getattr(win_snap, "exists", False) else {}
                    win_payload = _compute_session_window_state(
                        existing_win,
                        session_id=ev.sessionId,
                        install_id=ev.installId,
                        event_type=ev.eventType,
                        effective_ts=effective_ts,
                        expire_dt=expire_dt,
                    )
                    transaction.set(win_ref, win_payload, merge=True)

                event_live_updated = False
                if sess_ref is not None:
                    existing_sess = sess_snap.to_dict() if getattr(sess_snap, "exists", False) else {}
                    prev_hb = int(existing_sess.get("lastHeartbeatAtMs", 0) or 0)
                    prev_ended_at = int(existing_sess.get("endedAtMs", 0) or 0)
                    prev_ended = bool(existing_sess.get("ended", False))

                    if ev.eventType == "app_session_ended":
                        new_hb = max(effective_ts, prev_hb)
                        new_ended_at = max(effective_ts, prev_ended_at)
                        transaction.set(
                            sess_ref,
                            {
                                "sessionId": ev.sessionId,
                                "installId": ev.installId,
                                "versionName": ev.versionName,
                                "versionCode": ev.versionCode,
                                "lastHeartbeatAtMs": new_hb,
                                "ended": new_ended_at >= prev_hb,
                                "endedAtMs": new_ended_at,
                                "expireAt": expire_dt,
                            },
                            merge=True,
                        )
                    else:
                        if not (prev_ended and effective_ts <= prev_ended_at):
                            event_live_updated = True
                            live_geo_kind = effective_geo.kind
                            live_geo_code = effective_geo.state_code if effective_geo.is_ng_state else None
                            live_geo_exp = current_ms + GEO_LIVE_TTL_MS
                            if (
                                live_geo_kind == "unmapped"
                                and existing_sess
                                and int(existing_sess.get("geoExpireAtMs", 0) or 0) > current_ms
                                and existing_sess.get("geoKind") in ("ng_state", "outside_ng")
                            ):
                                live_geo_kind = str(existing_sess.get("geoKind"))
                                live_geo_code = existing_sess.get("geoStateCode")
                                live_geo_exp = int(existing_sess.get("geoExpireAtMs", live_geo_exp))
                            transaction.set(
                                sess_ref,
                                {
                                    "sessionId": ev.sessionId,
                                    "installId": ev.installId,
                                    "versionName": ev.versionName,
                                    "versionCode": ev.versionCode,
                                    "lastHeartbeatAtMs": max(effective_ts, prev_hb),
                                    "ended": False,
                                    "endedAtMs": prev_ended_at,
                                    "expireAt": expire_dt,
                                    "geoKind": live_geo_kind,
                                    "geoStateCode": live_geo_code,
                                    "geoExpireAtMs": live_geo_exp,
                                },
                                merge=True,
                            )

                return (True, event_live_updated)

            was_accepted, did_live_update = self._run_transaction(db, _apply_event_txn)
            self._record_event_id_committed_local(ev.eventId)
            if not was_accepted:
                duplicates += 1
                continue
            accepted += 1
            if ev.eventType not in HEARTBEAT_ONLY_EVENT_TYPES:
                non_heartbeat_accepted += 1
            if did_live_update:
                live_updated += 1

        if non_heartbeat_accepted > 0:
            with self._overview_lock:
                self._overview_cache.clear()

        return {
            "acceptedCount": accepted,
            "skippedDuplicates": duplicates,
            "liveUpdated": live_updated,
        }

    @staticmethod
    def _fs_stream_with_timeout(query: Any, timeout: float = 10.0) -> Iterable[Any]:
        try:
            return query.stream(timeout=timeout)
        except TypeError:
            return query.stream()

    @staticmethod
    def _fs_get_with_timeout(ref: Any, timeout: float = 10.0) -> Any:
        try:
            return ref.get(timeout=timeout)
        except TypeError:
            return ref.get()

    @staticmethod
    def _fs_get_all_with_timeout(db: Any, refs: List[Any], timeout: float = 10.0) -> List[Any]:
        try:
            return list(db.get_all(refs, timeout=timeout))
        except TypeError:
            return list(db.get_all(refs))

    @staticmethod
    def _bounded_stream(
        query: Any,
        limit: int,
        *,
        order_by: Optional[str] = None,
        descending: bool = True,
    ) -> Iterable[Any]:
        if order_by and hasattr(query, "order_by"):
            try:
                fb_fs = _get_fb_firestore()
                q_cls = getattr(fb_fs, "Query", None)
                direction = (
                    getattr(q_cls, "DESCENDING", "DESCENDING")
                    if descending
                    else getattr(q_cls, "ASCENDING", "ASCENDING")
                )
                query = query.order_by(order_by, direction=direction)
            except Exception:
                pass
        if hasattr(query, "limit"):
            query = query.limit(limit)
        return FirestoreAnalyticsRepository._fs_stream_with_timeout(query)

    def get_overview(self, range_key: AnalyticsRange = "4d", *, now_ms: Optional[int] = None, force_refresh: bool = False) -> Dict[str, Any]:
        from firestore_telemetry import record_firestore_op

        cache_ttl = max(30.0, float(os.environ.get("LATERBOX_ANALYTICS_OVERVIEW_CACHE_TTL_SEC", "600.0") or 600.0))

        def _get_cached_hit(*, record_hit: bool) -> Optional[Dict[str, Any]]:
            now_mono = time.monotonic()
            with self._overview_lock:
                cached = self._overview_cache.get(str(range_key))
                if cached is not None:
                    payload, exp = cached
                    if now_mono < exp:
                        if record_hit:
                            self._overview_cache_hits += 1
                            record_firestore_op(
                                repository="analytics",
                                collection="analytics_overview",
                                op_type="cache_hit",
                                cache_status="hit",
                            )
                        hit_copy = dict(payload)
                        if isinstance(payload.get("dataQuality"), dict):
                            hit_copy["dataQuality"] = {**payload["dataQuality"], "cacheStatus": "hit"}
                        return hit_copy
                    self._overview_cache.pop(str(range_key), None)
            return None

        if now_ms is None and not force_refresh:
            hit = _get_cached_hit(record_hit=True)
            if hit is not None:
                return hit

            def _coalesced_load() -> Dict[str, Any]:
                inner_hit = _get_cached_hit(record_hit=True)
                if inner_hit is not None:
                    return inner_hit
                with self._overview_lock:
                    self._overview_cache_misses += 1
                record_firestore_op(
                    repository="analytics",
                    collection="analytics_overview",
                    op_type="cache_miss",
                    cache_status="miss",
                )
                return self._load_overview_uncached(
                    range_key=range_key,
                    cache_ttl=cache_ttl,
                    now_ms=None,
                    force_refresh=False,
                )

            res = self._overview_flight.do(f"overview:{range_key}", _coalesced_load)
            res_copy = dict(res)
            if isinstance(res.get("dataQuality"), dict):
                res_copy["dataQuality"] = dict(res["dataQuality"])
            return res_copy

        if now_ms is None:
            with self._overview_lock:
                self._overview_cache_misses += 1
            record_firestore_op(
                repository="analytics",
                collection="analytics_overview",
                op_type="cache_miss",
                cache_status="miss",
            )
        return self._load_overview_uncached(
            range_key=range_key,
            cache_ttl=cache_ttl,
            now_ms=now_ms,
            force_refresh=force_refresh,
        )

    def _load_installs_snapshot(
        self,
        installs_col: Any,
        *,
        retention_cutoff: int,
        now_dt: datetime,
        cache_ttl: float,
        now_ms: Optional[int],
        force_refresh: bool,
    ) -> Tuple[List[Dict[str, Any]], int]:
        from firestore_telemetry import record_firestore_op

        use_cache = now_ms is None and not force_refresh
        if use_cache:
            now_mono = time.monotonic()
            with self._overview_lock:
                snap_entry = self._installs_snapshot_cache
                if snap_entry is not None and now_mono < snap_entry[2]:
                    record_firestore_op(
                        repository="analytics",
                        collection="analytics_installs",
                        op_type="cache_hit",
                        cache_status="hit",
                    )
                    return list(snap_entry[0]), snap_entry[1]

        def _fetch() -> Tuple[List[Dict[str, Any]], int]:
            if use_cache:
                inner_now = time.monotonic()
                with self._overview_lock:
                    snap_entry = self._installs_snapshot_cache
                    if snap_entry is not None and inner_now < snap_entry[2]:
                        return list(snap_entry[0]), snap_entry[1]
            docs: List[Dict[str, Any]] = []
            read_cnt = 0
            for snap in self._bounded_stream(
                installs_col.where("lastSeenAtMs", ">=", retention_cutoff),
                2000,
                order_by="lastSeenAtMs",
                descending=True,
            ):
                self._fs_reads += 1
                read_cnt += 1
                doc = snap.to_dict() or {}
                if not _is_doc_expired(doc, now_dt):
                    docs.append(doc)
            if read_cnt:
                record_firestore_op(
                    repository="analytics",
                    collection="analytics_installs",
                    op_type="query",
                    count=read_cnt,
                )
            if now_ms is None:
                ttl = min(cache_ttl, 300.0)
                with self._overview_lock:
                    self._installs_snapshot_cache = (list(docs), read_cnt, time.monotonic() + ttl)
            return docs, read_cnt

        if use_cache:
            return self._overview_flight.do("installs_snapshot", _fetch)
        return _fetch()

    def _load_session_windows_snapshot(
        self,
        windows_col: Any,
        *,
        earliest_start_ms: int,
        now_dt: datetime,
        cache_ttl: float,
        now_ms: Optional[int],
        force_refresh: bool,
    ) -> Tuple[List[Dict[str, Any]], int]:
        from firestore_telemetry import record_firestore_op

        use_cache = now_ms is None and not force_refresh
        if use_cache:
            now_mono = time.monotonic()
            with self._overview_lock:
                win_entry = self._windows_snapshot_cache
                if win_entry is not None and now_mono < win_entry[3] and win_entry[0] <= earliest_start_ms:
                    record_firestore_op(
                        repository="analytics",
                        collection="analytics_session_windows",
                        op_type="cache_hit",
                        cache_status="hit",
                    )
                    filtered = [
                        w for w in win_entry[1]
                        if int(w.get("endMs", 0) or 0) >= earliest_start_ms
                    ]
                    return filtered, win_entry[2]

        docs: List[Dict[str, Any]] = []
        read_cnt = 0
        for snap in self._bounded_stream(
            windows_col.where("endMs", ">=", earliest_start_ms),
            2000,
            order_by="endMs",
            descending=True,
        ):
            self._fs_reads += 1
            read_cnt += 1
            w_doc = snap.to_dict() or {}
            if not _is_doc_expired(w_doc, now_dt):
                docs.append(w_doc)
        if read_cnt:
            record_firestore_op(
                repository="analytics",
                collection="analytics_session_windows",
                op_type="query",
                count=read_cnt,
            )
        if now_ms is None:
            ttl = min(cache_ttl, 300.0)
            with self._overview_lock:
                existing = self._windows_snapshot_cache
                if existing is None or time.monotonic() >= existing[3] or earliest_start_ms <= existing[0]:
                    self._windows_snapshot_cache = (earliest_start_ms, list(docs), read_cnt, time.monotonic() + ttl)
        return docs, read_cnt

    def _load_overview_uncached(
        self,
        *,
        range_key: AnalyticsRange,
        cache_ttl: float,
        now_ms: Optional[int],
        force_refresh: bool,
    ) -> Dict[str, Any]:
        from firestore_telemetry import record_firestore_op

        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)

        try:
            db = self._db()
            daily_col = db.collection(f"{self._prefix}_analytics_daily")
            installs_col = db.collection(f"{self._prefix}_analytics_installs")
            live_col = db.collection(f"{self._prefix}_analytics_live_sessions")
            live_cutoff = current_ms - LIVE_SESSION_WINDOW_MS
            live_sessions = 0
            live_installs_set: set[str] = set()
            live_geo_states: Dict[str, int] = {}
            live_geo_unmapped = 0
            live_geo_outside_ng = 0
            live_read_count = 0
            for snap in self._bounded_stream(
                live_col.where("lastHeartbeatAtMs", ">=", live_cutoff),
                500,
                order_by="lastHeartbeatAtMs",
                descending=True,
            ):
                self._fs_reads += 1
                live_read_count += 1
                doc = snap.to_dict() or {}
                if _is_doc_expired(doc, now_dt):
                    continue
                if not doc.get("ended"):
                    live_sessions += 1
                    if doc.get("installId"):
                        live_installs_set.add(str(doc["installId"]))
                    g_exp = int(doc.get("geoExpireAtMs", 0) or 0)
                    g_kind = str(doc.get("geoKind") or "unmapped") if g_exp > current_ms else "unmapped"
                    g_code = doc.get("geoStateCode") if g_exp > current_ms else None
                    if g_kind == "ng_state" and g_code in NIGERIA_STATES:
                        live_geo_states[str(g_code)] = live_geo_states.get(str(g_code), 0) + 1
                    elif g_kind == "outside_ng":
                        live_geo_outside_ng += 1
                    else:
                        live_geo_unmapped += 1
            if live_read_count:
                record_firestore_op(repository="analytics", collection="analytics_live_sessions", op_type="query", count=live_read_count)

            cutoff_30d = current_ms - (30 * 24 * 60 * 60 * 1000)
            cutoff_7d = current_ms - (7 * 24 * 60 * 60 * 1000)
            cutoff_24h = current_ms - (24 * 60 * 60 * 1000)
            range_cutoff = _range_cutoff_ms(range_key, current_ms)
            retention_cutoff = current_ms - RETENTION_WINDOW_MS

            known_installs_count = 0
            new_installs_24h = 0
            new_installs_7d = 0
            has_first_seen_field = False
            dau_count = 0
            wau_count = 0
            mau_count = 0
            range_installs_count = 0
            version_entries: Dict[str, Dict[str, Any]] = {}
            missing_version_install_count = 0

            install_docs, install_read_count = self._load_installs_snapshot(
                installs_col,
                retention_cutoff=retention_cutoff,
                now_dt=now_dt,
                cache_ttl=cache_ttl,
                now_ms=now_ms,
                force_refresh=force_refresh,
            )
            for doc in install_docs:
                last_seen = int(doc.get("lastSeenAtMs", 0) or 0)
                if last_seen < retention_cutoff:
                    continue
                known_installs_count += 1
                raw_first_seen = doc.get("firstSeenAtMs")
                if raw_first_seen is not None:
                    has_first_seen_field = True
                    first_seen_ms = int(raw_first_seen or 0)
                    if first_seen_ms >= cutoff_24h:
                        new_installs_24h += 1
                    if first_seen_ms >= cutoff_7d:
                        new_installs_7d += 1
                raw_activity = doc.get("lastActivityAtMs")
                activity_ts = int(raw_activity) if raw_activity is not None else last_seen

                if activity_ts >= cutoff_30d:
                    mau_count += 1
                if activity_ts >= cutoff_7d:
                    wau_count += 1
                if activity_ts >= cutoff_24h:
                    dau_count += 1
                if activity_ts >= range_cutoff:
                    range_installs_count += 1
                    ver = _extract_version_entry(doc)
                    if ver is None:
                        missing_version_install_count += 1
                    else:
                        label, v_name, v_code = ver
                        entry = version_entries.setdefault(
                            label,
                            {
                                "label": label,
                                "versionName": v_name,
                                "versionCode": v_code,
                                "count": 0,
                            },
                        )
                        entry["count"] += 1

            # Resolve lifetime installation count via single lightweight counter doc (one-time count() seed if absent)
            lifetime_installs_val: Optional[int] = None
            lifetime_installs_exact = False
            lifetime_installs_source = "retention_window_45d"
            try:
                meta_ref = db.collection(f"{self._prefix}_analytics_meta").document("lifetime_counters")
                meta_snap = self._fs_get_with_timeout(meta_ref)
                self._fs_reads += 1
                record_firestore_op(repository="analytics", collection="analytics_meta", op_type="point_read", count=1)
                meta_doc = meta_snap.to_dict() if getattr(meta_snap, "exists", False) else None
                if isinstance(meta_doc, dict) and meta_doc.get("seededAtMs") is not None and isinstance(meta_doc.get("totalInstalls"), (int, float)):
                    lifetime_installs_val = max(int(meta_doc["totalInstalls"]), known_installs_count)
                    lifetime_installs_exact = True
                    lifetime_installs_source = "lifetime_counter"
                elif hasattr(installs_col, "count"):
                    # Server-side Firestore aggregation query (no document downloads)
                    agg_res = installs_col.count().get()
                    agg_count: Optional[int] = None
                    if isinstance(agg_res, (list, tuple)) and agg_res:
                        first_row = agg_res[0]
                        if isinstance(first_row, (list, tuple)) and first_row:
                            agg_count = int(getattr(first_row[0], "value", 0))
                        elif hasattr(first_row, "value"):
                            agg_count = int(getattr(first_row, "value", 0))
                    if agg_count is not None:
                        seeded_total = max(agg_count, known_installs_count)
                        meta_ref.set(
                            {
                                "totalInstalls": seeded_total,
                                "seededAtMs": current_ms,
                                "updatedAtMs": current_ms,
                            },
                            merge=True,
                        )
                        self._fs_writes += 1
                        record_firestore_op(repository="analytics", collection="analytics_meta", op_type="write", count=1)
                        lifetime_installs_val = seeded_total
                        lifetime_installs_exact = True
                        lifetime_installs_source = "lifetime_counter"
            except Exception as meta_exc:
                logger.debug("Lifetime install counter lookup skipped: %s", type(meta_exc).__name__)

            days_count = _range_days_count(range_key)
            target_days = [
                (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
                for offset in reversed(range(days_count))
            ]
            days_to_fetch = list(target_days)
            if range_key == "24h":
                earliest_24h_day = (now_dt - timedelta(hours=23)).strftime("%Y-%m-%d")
                if earliest_24h_day not in days_to_fetch:
                    days_to_fetch.insert(0, earliest_24h_day)

            docs_by_day: Dict[str, Dict[str, Any]] = {}
            refs = [daily_col.document(d) for d in days_to_fetch]
            if refs:
                self._fs_reads += len(refs)
                record_firestore_op(repository="analytics", collection="analytics_daily", op_type="batch_read", count=len(refs))
            for snap in self._fs_get_all_with_timeout(db, refs):
                if snap.exists:
                    docs_by_day[snap.id] = snap.to_dict() or {}

            total_events = 0
            total_raw_signals = 0
            total_sessions = 0
            total_screens = 0
            total_features = 0
            total_errors = 0
            screen_totals: Dict[str, int] = {}
            feature_totals: Dict[str, int] = {}
            error_totals: Dict[str, int] = {}
            perf_totals: Dict[str, Dict[str, Any]] = {}
            enforcement_totals: Dict[str, int] = {}

            raw_trend: List[Dict[str, Any]] = []
            if range_key == "24h":
                for offset in reversed(range(24)):
                    dt = now_dt - timedelta(hours=offset)
                    d_str = dt.strftime("%Y-%m-%d")
                    h_str = dt.strftime("%H")
                    hr_start_dt = dt.replace(minute=0, second=0, microsecond=0)
                    hr_start_ms = int(hr_start_dt.timestamp() * 1000)
                    hr_end_ms = hr_start_ms + 3_600_000
                    raw_doc = docs_by_day.get(d_str) or {}
                    hb = _extract_firestore_hourly_bucket(raw_doc, h_str) if raw_doc else {}
                    total_events += int(hb.get("eventsCount", 0))
                    total_raw_signals += int(hb.get("rawSignalsCount", hb.get("eventsCount", 0)))
                    total_sessions += int(hb.get("sessionsStarted", 0))
                    total_screens += int(hb.get("screenViews", 0))
                    total_features += int(hb.get("featureUses", 0))
                    total_errors += int(hb.get("errorsCount", 0))
                    _merge_nested_counts(screen_totals, hb.get("screens") or {})
                    _merge_nested_counts(feature_totals, hb.get("features") or {})
                    _merge_nested_counts(error_totals, hb.get("errors") or {})
                    _merge_perf_counts(perf_totals, hb.get("perf") or {})
                    _merge_enforcement_counts(enforcement_totals, hb.get("enforcementChecks") or {})
                    raw_trend.append(
                        {
                            "bucketLabel": dt.strftime("%H:00"),
                            "timestampIso": dt.strftime("%Y-%m-%dT%H:00:00Z"),
                            "startMs": hr_start_ms,
                            "endMs": hr_end_ms,
                            "eventsCount": int(hb.get("eventsCount", 0)),
                            "sessionsStarted": int(hb.get("sessionsStarted", 0)),
                            "screenViews": int(hb.get("screenViews", 0)),
                            "featureUses": int(hb.get("featureUses", 0)),
                        }
                    )
            else:
                for day in target_days:
                    raw_doc = docs_by_day.get(day) or {}
                    db_doc = _extract_firestore_daily_bucket(raw_doc) if raw_doc else {}
                    day_start_dt = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
                    day_start_ms = int(day_start_dt.timestamp() * 1000)
                    day_end_ms = day_start_ms + 86_400_000
                    total_events += int(db_doc.get("eventsCount", 0))
                    total_raw_signals += int(db_doc.get("rawSignalsCount", db_doc.get("eventsCount", 0)))
                    total_sessions += int(db_doc.get("sessionsStarted", 0))
                    total_screens += int(db_doc.get("screenViews", 0))
                    total_features += int(db_doc.get("featureUses", 0))
                    total_errors += int(db_doc.get("errorsCount", 0))
                    _merge_nested_counts(screen_totals, db_doc.get("screens") or {})
                    _merge_nested_counts(feature_totals, db_doc.get("features") or {})
                    _merge_nested_counts(error_totals, db_doc.get("errors") or {})
                    _merge_perf_counts(perf_totals, db_doc.get("perf") or {})
                    _merge_enforcement_counts(enforcement_totals, db_doc.get("enforcementChecks") or {})
                    raw_trend.append(
                        {
                            "bucketLabel": day[5:],
                            "timestampIso": f"{day}T00:00:00Z",
                            "startMs": day_start_ms,
                            "endMs": day_end_ms,
                            "eventsCount": int(db_doc.get("eventsCount", 0)),
                            "sessionsStarted": int(db_doc.get("sessionsStarted", 0)),
                            "screenViews": int(db_doc.get("screenViews", 0)),
                            "featureUses": int(db_doc.get("featureUses", 0)),
                        }
                    )

            earliest_start_ms = int(raw_trend[0]["startMs"]) if raw_trend else current_ms
            windows_col = db.collection(f"{self._prefix}_analytics_session_windows")
            window_docs, window_read_count = self._load_session_windows_snapshot(
                windows_col,
                earliest_start_ms=earliest_start_ms,
                now_dt=now_dt,
                cache_ttl=cache_ttl,
                now_ms=now_ms,
                force_refresh=force_refresh,
            )

            has_prior_session = any(
                bool(w.get("hasExplicitStart", False)) and int(w.get("startMs", 0) or 0) < earliest_start_ms
                for w in window_docs
            )
            if range_key == "24h" and raw_trend and not has_prior_session:
                earliest_dt = datetime.fromtimestamp(earliest_start_ms / 1000.0, tz=timezone.utc)
                earliest_day = earliest_dt.strftime("%Y-%m-%d")
                raw_earliest_doc = docs_by_day.get(earliest_day) or {}
                for prev_hr in range(earliest_dt.hour):
                    prev_hb = _extract_firestore_hourly_bucket(raw_earliest_doc, f"{prev_hr:02d}")
                    if int(prev_hb.get("sessionsStarted", 0) or 0) > 0:
                        has_prior_session = True
                        break

            trend, dropped_buckets, backfilled_buckets = _finalize_trend_with_session_sanity_and_stats(
                raw_trend,
                window_docs,
                has_prior_session_before_range=has_prior_session,
            )
            window_start_iso = raw_trend[0]["timestampIso"] if raw_trend else now_dt.isoformat().replace("+00:00", "Z")
            window_end_iso = (
                datetime.fromtimestamp(int(raw_trend[-1]["endMs"]) / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")
                if raw_trend
                else now_dt.isoformat().replace("+00:00", "Z")
            )
            install_cutoff_iso = datetime.fromtimestamp(range_cutoff / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")

            hourly_geo_by_key: Dict[str, Dict[str, Any]] = {}
            for offset in range(24):
                g_dt = now_dt - timedelta(hours=offset)
                g_day = g_dt.strftime("%Y-%m-%d")
                g_hr = g_dt.strftime("%H")
                raw_day_doc = docs_by_day.get(g_day) or {}
                nested_hr = ((raw_day_doc.get("hourly") or {}).get(g_hr) or {})
                if isinstance(nested_hr, dict) and isinstance(nested_hr.get("geo"), dict):
                    hourly_geo_by_key[g_dt.strftime("%Y-%m-%dT%H")] = nested_hr["geo"]

            fs_geo_activity = build_geo_activity_payload(
                now_dt=now_dt,
                hourly_geo_by_key=hourly_geo_by_key,
                live_state_counts=live_geo_states,
                live_unmapped_sessions=live_geo_unmapped,
                live_outside_ng_sessions=live_geo_outside_ng,
                is_stale=False,
                truncated=(live_read_count >= 500),
            )

            result = _format_overview_response(
                range_key=range_key,
                now_dt=now_dt,
                live_active_sessions=live_sessions,
                live_active_installs=len(live_installs_set),
                known_installs=known_installs_count,
                lifetime_installs=lifetime_installs_val,
                lifetime_installs_exact=lifetime_installs_exact,
                lifetime_installs_source=lifetime_installs_source,
                new_installs_24h=new_installs_24h if has_first_seen_field else None,
                new_installs_7d=new_installs_7d if has_first_seen_field else None,
                active_installs=range_installs_count,
                dau=dau_count,
                wau=wau_count,
                mau=mau_count,
                total_sessions=total_sessions,
                total_events=total_events,
                total_raw_signals=total_raw_signals,
                total_screen_views=total_screens,
                total_feature_uses=total_features,
                total_errors=total_errors,
                screen_totals=screen_totals,
                feature_totals=feature_totals,
                error_totals=error_totals,
                perf_totals=perf_totals,
                enforcement_totals=enforcement_totals,
                version_entries=version_entries,
                missing_version_install_count=missing_version_install_count,
                trend=trend,
                geo_activity=fs_geo_activity,
                data_quality={
                    "cacheStatus": "bypass" if (force_refresh or now_ms is not None) else "miss",
                    "windowSemantics": "rolling_24h_hourly" if range_key == "24h" else "utc_calendar_days",
                    "windowStartIso": window_start_iso,
                    "windowEndIso": window_end_iso,
                    "installCutoffIso": install_cutoff_iso,
                    "truncated": {
                        "liveSessions": live_read_count >= 500,
                        "installs": install_read_count >= 2000,
                        "sessionWindows": window_read_count >= 2000,
                    },
                    "limits": {
                        "liveSessions": 500,
                        "installs": 2000,
                        "sessionWindows": 2000,
                    },
                    "droppedContradictoryBuckets": dropped_buckets,
                    "backfilledSessionBuckets": backfilled_buckets,
                },
            )
            if now_ms is None:
                with self._overview_lock:
                    self._overview_cache[str(range_key)] = (result, time.monotonic() + cache_ttl)
                    self._stale_overview_cache[str(range_key)] = result
            return result
        except Exception as exc:
            name = type(exc).__name__
            is_quota = name in ("ResourceExhausted", "TooManyRequests") or "quota" in str(exc).lower()
            if is_quota:
                self._fs_quota_errors += 1
                self._reset_db_client()
                if now_ms is None:
                    with self._overview_lock:
                        stale = self._stale_overview_cache.get(str(range_key))
                        if stale is not None:
                            stale_copy = dict(stale)
                            stale_copy["stale"] = True
                            stale_copy["quotaDegraded"] = True
                            if isinstance(stale_copy.get("geoActivity"), dict):
                                stale_copy["geoActivity"] = {
                                    **stale_copy["geoActivity"],
                                    "isStale": True,
                                }
                            self._overview_cache[str(range_key)] = (stale_copy, time.monotonic() + 60.0)
                            return stale_copy
            raise

    def get_recent_telemetry_window(self, hours: int = 2, *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        """Reads only 1-2 daily docs (0 install/session scans) for recent N-hour live status scoring."""
        from firestore_telemetry import record_firestore_op

        safe_hours = max(1, min(24, int(hours)))
        cache_key = f"_recent_{safe_hours}h"
        if now_ms is None:
            now_mono = time.monotonic()
            with self._overview_lock:
                cached = self._overview_cache.get(cache_key)
                if cached is not None and now_mono < cached[1]:
                    return cached[0]

        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        db = self._db()
        daily_col = db.collection(f"{self._prefix}_analytics_daily")

        hour_dts = [now_dt - timedelta(hours=offset) for offset in range(safe_hours)]
        day_keys = sorted({dt.strftime("%Y-%m-%d") for dt in hour_dts})
        refs = [daily_col.document(d) for d in day_keys]
        docs_by_day: Dict[str, Dict[str, Any]] = {}
        if refs:
            self._fs_reads += len(refs)
            record_firestore_op(repository="analytics", collection="analytics_daily", op_type="batch_read", count=len(refs))
            for snap in self._fs_get_all_with_timeout(db, refs):
                if getattr(snap, "exists", False):
                    docs_by_day[snap.id] = snap.to_dict() or {}

        total_events = 0
        total_errors = 0
        feature_totals: Dict[str, int] = {}
        error_totals: Dict[str, int] = {}
        perf_totals: Dict[str, Dict[str, Any]] = {}
        for dt in hour_dts:
            raw_doc = docs_by_day.get(dt.strftime("%Y-%m-%d")) or {}
            hb = _extract_firestore_hourly_bucket(raw_doc, dt.strftime("%H")) if raw_doc else {}
            total_events += int(hb.get("eventsCount", 0))
            total_errors += int(hb.get("errorsCount", 0))
            _merge_nested_counts(feature_totals, hb.get("features") or {})
            _merge_nested_counts(error_totals, hb.get("errors") or {})
            _merge_perf_counts(perf_totals, hb.get("perf") or {})

        perf_summary = []
        for mid, mdata in sorted(perf_totals.items()):
            cnt = int(mdata.get("count", 0))
            if cnt > 0:
                perf_summary.append({
                    "id": mid,
                    "count": cnt,
                    "avgMs": round(int(mdata.get("sumMs", 0)) / cnt),
                    "p95Ms": estimate_histogram_p95_ms(mdata.get("buckets") or {}),
                })
        result = {
            "windowHours": safe_hours,
            "kpis": {
                "totalEvents": total_events,
                "totalErrorEvents": total_errors,
            },
            "errorBreakdown": [{"id": k, "count": v} for k, v in error_totals.items()],
            "topFeatures": [{"id": k, "count": v} for k, v in feature_totals.items()],
            "performanceSummary": perf_summary,
        }
        if now_ms is None:
            with self._overview_lock:
                self._overview_cache[cache_key] = (result, time.monotonic() + 60.0)
        return result

    def get_installs_history(
        self,
        range_key: InstallHistoryRange = "30d",
        *,
        now_ms: Optional[int] = None,
        force_refresh: bool = False,
    ) -> Dict[str, Any]:
        from firestore_telemetry import record_firestore_op

        cache_ttl = max(30.0, float(os.environ.get("LATERBOX_ANALYTICS_OVERVIEW_CACHE_TTL_SEC", "600.0") or 600.0))
        cache_key = f"installs:{range_key}"

        def _get_cached_installs() -> Optional[Dict[str, Any]]:
            now_mono = time.monotonic()
            with self._overview_lock:
                cached = self._overview_cache.get(cache_key)
                if cached is not None:
                    payload, exp = cached
                    if now_mono < exp:
                        return payload
                    self._overview_cache.pop(cache_key, None)
            return None

        if now_ms is None and not force_refresh:
            hit = _get_cached_installs()
            if hit is not None:
                return dict(hit)

            def _coalesced_installs() -> Dict[str, Any]:
                inner_hit = _get_cached_installs()
                if inner_hit is not None:
                    return inner_hit
                return self._load_installs_history_uncached(
                    range_key=range_key,
                    cache_ttl=cache_ttl,
                    cache_key=cache_key,
                    now_ms=None,
                )

            return dict(self._overview_flight.do(cache_key, _coalesced_installs))

        return self._load_installs_history_uncached(
            range_key=range_key,
            cache_ttl=cache_ttl,
            cache_key=cache_key,
            now_ms=now_ms,
        )

    def _load_installs_history_uncached(
        self,
        *,
        range_key: InstallHistoryRange,
        cache_ttl: float,
        cache_key: str,
        now_ms: Optional[int],
    ) -> Dict[str, Any]:
        from firestore_telemetry import record_firestore_op

        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        end_date = now_dt.date()
        retention_cutoff = current_ms - RETENTION_WINDOW_MS

        try:
            db = self._db()
            daily_col = db.collection(f"{self._prefix}_analytics_daily")
            installs_col = db.collection(f"{self._prefix}_analytics_installs")
            meta_ref = db.collection(f"{self._prefix}_analytics_meta").document("lifetime_counters")

            counts_by_day: Dict[str, int] = {}

            # 1. Read permanent daily newInstalls rollups
            if range_key in ("7d", "30d", "90d"):
                days_back = 6 if range_key == "7d" else (29 if range_key == "30d" else 89)
                day_keys = [
                    (end_date - timedelta(days=offset)).strftime("%Y-%m-%d")
                    for offset in range(days_back, -1, -1)
                ]
                refs = [daily_col.document(dk) for dk in day_keys]
                if refs:
                    self._fs_reads += len(refs)
                    record_firestore_op(
                        repository="analytics",
                        collection="analytics_daily",
                        op_type="batch_read",
                        count=len(refs),
                    )
                    for snap in self._fs_get_all_with_timeout(db, refs):
                        if getattr(snap, "exists", False):
                            d = snap.to_dict() or {}
                            val = int(d.get("newInstalls", 0) or 0)
                            if val > 0:
                                counts_by_day[snap.id] = val
            else:
                # "all": bounded stream over daily rollup docs (no expireAt)
                streamed_daily = 0
                for snap in self._bounded_stream(daily_col, 730, order_by="__name__", descending=True):
                    self._fs_reads += 1
                    streamed_daily += 1
                    d = snap.to_dict() or {}
                    val = int(d.get("newInstalls", 0) or 0)
                    if val > 0:
                        counts_by_day[snap.id] = val
                if streamed_daily > 0:
                    record_firestore_op(
                        repository="analytics",
                        collection="analytics_daily",
                        op_type="query",
                        count=streamed_daily,
                    )

            # 2. Overlay recent firstSeenAtMs backfill (recorded since 2026-12-12) using max()
            #    so existing installs appear immediately without double-counting once daily docs populate.
            first_seen_overlay: Dict[str, int] = {}
            install_docs, _ = self._load_installs_snapshot(
                installs_col,
                retention_cutoff=retention_cutoff,
                now_dt=now_dt,
                cache_ttl=cache_ttl,
                now_ms=now_ms,
                force_refresh=False,
            )
            for doc in install_docs:
                raw_fs = doc.get("firstSeenAtMs")
                if raw_fs is None:
                    continue
                fs_ms = int(raw_fs or 0)
                if fs_ms <= 0:
                    continue
                dk = _day_key(fs_ms)
                first_seen_overlay[dk] = first_seen_overlay.get(dk, 0) + 1
            for dk, cnt in first_seen_overlay.items():
                counts_by_day[dk] = max(counts_by_day.get(dk, 0), cnt)

            # 3. Read permanent lifetime counter (1 read)
            lifetime_installs: Optional[int] = None
            lifetime_exact = False
            try:
                self._fs_reads += 1
                record_firestore_op(
                    repository="analytics",
                    collection="analytics_meta",
                    op_type="point_read",
                    count=1,
                )
                meta_snap = self._fs_get_with_timeout(meta_ref)
                if getattr(meta_snap, "exists", False):
                    meta_dict = meta_snap.to_dict() or {}
                    if meta_dict.get("seededAtMs") is not None:
                        tracked_sum = sum(max(0, int(c or 0)) for c in counts_by_day.values())
                        lifetime_installs = max(int(meta_dict.get("totalInstalls", 0) or 0), tracked_sum)
                        lifetime_exact = True
            except Exception as exc:
                logger.debug("lifetime_counters read failed in get_installs_history: %s", type(exc).__name__)

            result = _format_installs_history_response(
                range_key=range_key,
                now_dt=now_dt,
                counts_by_day=counts_by_day,
                lifetime_installs=lifetime_installs,
                lifetime_installs_exact=lifetime_exact,
            )
            if now_ms is None:
                with self._overview_lock:
                    self._overview_cache[cache_key] = (result, time.monotonic() + cache_ttl)
                    self._stale_overview_cache[cache_key] = result
            return result
        except Exception as exc:
            name = type(exc).__name__
            is_quota = name in ("ResourceExhausted", "TooManyRequests") or "quota" in str(exc).lower()
            if is_quota:
                self._fs_quota_errors += 1
                self._reset_db_client()
                if now_ms is None:
                    with self._overview_lock:
                        stale = self._stale_overview_cache.get(cache_key)
                        if stale is not None:
                            stale_copy = dict(stale)
                            stale_copy["stale"] = True
                            self._overview_cache[cache_key] = (stale_copy, time.monotonic() + 60.0)
                            return stale_copy
            raise


_repo_lock = threading.Lock()
_analytics_repository: Optional[AnalyticsRepositoryProtocol] = None


def set_analytics_repository_for_testing(repo: Optional[AnalyticsRepositoryProtocol]) -> None:
    global _analytics_repository
    with _repo_lock:
        _analytics_repository = repo


def get_analytics_repository() -> AnalyticsRepositoryProtocol:
    global _analytics_repository
    from storage.sqlite_firestore import is_sqlite_backend_enabled

    with _repo_lock:
        if _analytics_repository is not None:
            return _analytics_repository
        if is_sqlite_backend_enabled():
            _analytics_repository = FirestoreAnalyticsRepository()
            return _analytics_repository
        has_creds = bool(
            os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
            or (
                os.environ.get("FIREBASE_PROJECT_ID", "").strip()
                and os.environ.get("FIREBASE_CLIENT_EMAIL", "").strip()
                and os.environ.get("FIREBASE_PRIVATE_KEY", "").strip()
            )
        )
        if has_creds and _get_fb_firestore() is not None:
            _analytics_repository = FirestoreAnalyticsRepository()
        else:
            _analytics_repository = InMemoryAnalyticsRepository()
        return _analytics_repository
