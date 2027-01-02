"""Bounded historical storage and distributed refresh locking for Laterbox System Status.

Firestore layout (zero full-collection scans):
- `{prefix}_system_status_meta/latest`:
    Latest check snapshot, per-service failure streaks (anti-flapping), recent incidents (capped at 40),
    and distributed refresh lock (`refreshLockUntilMs`, `lastRefreshAtMs`).
- `{prefix}_system_status_days/{YYYY-MM-DD}`:
    Compact 5-minute slot map (`slots`) for that UTC day with 35-day `expireAt` TTL.
    24h overview reads at most 2 day docs; 7d reads 7; 30d reads 30 via `db.get_all()`.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Protocol, Tuple

from status_monitoring.models import (
    CODE_TO_STATUS,
    FIRESTORE_TTL_DAYS,
    FORCE_REFRESH_COOLDOWN_MS,
    MIN_REFRESH_COOLDOWN_MS,
    MONITORING_INTERVAL_MS,
    STALE_GRACE_MS,
    get_monitoring_interval_ms,
    REFRESH_LOCK_LEASE_MS,
    RETENTION_DAYS,
    SERVICE_DEF_BY_ID,
    SERVICE_DEFINITIONS,
    STATUS_TO_CODE,
    PlatformStatus,
    ServiceCheckResult,
    ServiceStatus,
    StatusCheckRun,
    StatusIncidentRecord,
    StatusRange,
    TimelineSegment,
    compute_overall_platform_status,
    sanitize_diagnostic,
    worst_service_status,
)

logger = logging.getLogger("laterbox_status_repo")

MAX_STORED_INCIDENTS = 40


class StatusStorageThrottled(RuntimeError):
    def __init__(self, retry_after: int):
        super().__init__("System status storage is temporarily throttled.")
        self.retry_after = retry_after


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


def _iso_from_ms(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def _day_str_from_ms(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")


def _slot_index_from_ms(ts_ms: int) -> str:
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    minute_of_day = dt.hour * 60 + dt.minute
    return str(minute_of_day // 5)


def _range_geometry(range_key: StatusRange, now_ms: int) -> Tuple[int, int, int]:
    """Returns (segment_count, bucket_ms, aligned_end_ms) for 24h / 7d / 30d."""
    if range_key == "24h":
        bucket_ms = 30 * 60 * 1000  # 30 minutes
        count = 48
    elif range_key == "7d":
        bucket_ms = 3 * 60 * 60 * 1000  # 3 hours
        count = 56
    else:
        bucket_ms = 12 * 60 * 60 * 1000  # 12 hours
        count = 60
    # Align end to next bucket boundary so current interval contains now_ms
    aligned_end_ms = ((now_ms // bucket_ms) + 1) * bucket_ms
    return count, bucket_ms, aligned_end_ms


def _encode_run_slot(run: StatusCheckRun) -> Dict[str, Any]:
    """Compact wire representation for daily Firestore doc (~500 bytes per 5m slot)."""
    svcs: Dict[str, Any] = {}
    for sid, res in run.services.items():
        entry: Dict[str, Any] = {
            "s": STATUS_TO_CODE.get(res.status, "unk"),
        }
        if res.latencyMs is not None:
            entry["l"] = int(res.latencyMs)
        if res.successRatePercent is not None:
            entry["sr"] = round(float(res.successRatePercent), 1)
        if res.diagnostic:
            entry["d"] = sanitize_diagnostic(res.diagnostic, max_len=140)
        if res.monitoringError:
            entry["me"] = True
        svcs[sid] = entry
    return {
        "ts": run.checkedAtMs,
        "ov": run.overallStatus,
        "ma": bool(run.maintenanceActive),
        "mm": run.maintenanceMode,
        "sv": svcs,
    }


def _platform_to_segment_status(ov: str) -> ServiceStatus:
    if ov == "operational":
        return "operational"
    if ov == "degraded":
        return "degraded"
    if ov in ("partial_outage", "major_outage", "outage"):
        return "outage"
    if ov == "maintenance":
        return "maintenance"
    return "unknown"


def _build_timeline_from_slots(
    slots: List[Dict[str, Any]],
    *,
    range_key: StatusRange,
    now_ms: int,
    service_id: Optional[str] = None,
) -> Tuple[List[TimelineSegment], Optional[float], float, int]:
    """
    Aggregates compact slots into fixed-width TimelineSegments.
    - Missing intervals are ALWAYS 'unknown' (never 'operational').
    - Each interval takes the worst observed status.
    - Uptime % is operational_segments / observed_segments (None if observed == 0).
    """
    seg_count, bucket_ms, aligned_end_ms = _range_geometry(range_key, now_ms)
    window_start_ms = aligned_end_ms - (seg_count * bucket_ms)

    buckets: List[Dict[str, Any]] = [
        {
            "status": "unknown",
            "samples": 0,
            "lat_sum": 0,
            "lat_cnt": 0,
            "min_sr": None,
            "diag": "",
            "diag_sev": -1,
            "mon_err": False,
        }
        for _ in range(seg_count)
    ]

    for slot in sorted(slots, key=lambda s: int(s.get("ts", 0) or 0)):
        ts = int(slot.get("ts", 0) or 0)
        if ts < window_start_ms or ts >= aligned_end_ms:
            continue
        idx = (ts - window_start_ms) // bucket_ms
        if idx < 0 or idx >= seg_count:
            continue
        b = buckets[idx]

        if service_id is None:
            st = _platform_to_segment_status(str(slot.get("ov", "unknown")))
            lat = None
            sr = None
            diag = ""
            mon_err = False
            sv_map = slot.get("sv") if isinstance(slot.get("sv"), dict) else {}
            if sv_map:
                # Pick worst service diagnostic for platform tooltip context
                worst_diag = ""
                worst_sev = -1
                lat_vals: List[int] = []
                for sid, sdata in sv_map.items():
                    if not isinstance(sdata, dict):
                        continue
                    sst = CODE_TO_STATUS.get(str(sdata.get("s", "unk")), "unknown")
                    if sdata.get("me"):
                        mon_err = True
                    if sdata.get("l") is not None:
                        lat_vals.append(int(sdata["l"]))
                    sev_rank = {"unknown": 0, "operational": 1, "maintenance": 2, "degraded": 3, "outage": 4}.get(sst, 0)
                    if sev_rank > worst_sev and sdata.get("d"):
                        worst_sev = sev_rank
                        sname = SERVICE_DEF_BY_ID[sid].name if sid in SERVICE_DEF_BY_ID else sid
                        worst_diag = f"{sname}: {sdata['d']}"
                if lat_vals:
                    lat = round(sum(lat_vals) / len(lat_vals))
                diag = worst_diag
        else:
            sv_map = slot.get("sv") if isinstance(slot.get("sv"), dict) else {}
            sdata = sv_map.get(service_id)
            if not isinstance(sdata, dict):
                continue
            st = CODE_TO_STATUS.get(str(sdata.get("s", "unk")), "unknown")
            lat = int(sdata["l"]) if sdata.get("l") is not None else None
            sr = float(sdata["sr"]) if sdata.get("sr") is not None else None
            diag = str(sdata.get("d") or "")
            mon_err = bool(sdata.get("me", False))

        b["samples"] += 1
        b["status"] = worst_service_status(b["status"], st)
        if lat is not None:
            b["lat_sum"] += lat
            b["lat_cnt"] += 1
        if sr is not None:
            b["min_sr"] = sr if b["min_sr"] is None else min(b["min_sr"], sr)
        if mon_err:
            b["mon_err"] = True
        sev_rank = {"unknown": 0, "operational": 1, "maintenance": 2, "degraded": 3, "outage": 4}.get(st, 0)
        if diag and sev_rank >= b["diag_sev"]:
            b["diag_sev"] = sev_rank
            b["diag"] = diag

    segments: List[TimelineSegment] = []
    observed = 0
    operational = 0
    for i, b in enumerate(buckets):
        s_ms = window_start_ms + (i * bucket_ms)
        e_ms = s_ms + bucket_ms
        st: ServiceStatus = b["status"]
        if st != "unknown":
            observed += 1
            if st == "operational":
                operational += 1
        avg_lat = round(b["lat_sum"] / b["lat_cnt"]) if b["lat_cnt"] > 0 else None
        segments.append(
            TimelineSegment(
                startMs=s_ms,
                endMs=e_ms,
                startIso=_iso_from_ms(s_ms),
                endIso=_iso_from_ms(e_ms),
                status=st,
                sampleCount=b["samples"],
                avgLatencyMs=avg_lat,
                minSuccessRatePercent=b["min_sr"],
                diagnostic=b["diag"],
                monitoringError=b["mon_err"],
            )
        )

    uptime_pct = round((operational / observed) * 100.0, 2) if observed > 0 else None
    coverage_pct = round((observed / seg_count) * 100.0, 1) if seg_count > 0 else 0.0
    return segments, uptime_pct, coverage_pct, observed


def _update_incidents(
    existing: List[Dict[str, Any]],
    run: StatusCheckRun,
) -> List[Dict[str, Any]]:
    """Opens, updates, or resolves service incidents based on the latest check run."""
    incidents = [dict(item) for item in existing]
    by_open_svc: Dict[str, int] = {}
    for idx, inc in enumerate(incidents):
        if inc.get("status") == "ongoing" and inc.get("serviceId"):
            by_open_svc[str(inc["serviceId"])] = idx

    for sid, res in run.services.items():
        sdef = SERVICE_DEF_BY_ID.get(sid)
        sname = sdef.name if sdef else sid
        open_idx = by_open_svc.get(sid)

        if res.status in ("degraded", "outage", "maintenance"):
            if open_idx is not None:
                inc = incidents[open_idx]
                # Escalate severity if needed
                rank = {"maintenance": 1, "degraded": 2, "outage": 3}
                if rank.get(res.status, 0) > rank.get(str(inc.get("severity", "degraded")), 0):
                    inc["severity"] = res.status
                if res.diagnostic:
                    inc["summary"] = sanitize_diagnostic(res.diagnostic)
                if res.failureCategory:
                    inc["failureCategory"] = res.failureCategory
            else:
                new_inc = StatusIncidentRecord(
                    id=f"inc_{sid}_{run.checkedAtMs}",
                    serviceId=sid,
                    serviceName=sname,
                    severity=res.status,
                    status="ongoing",
                    startedAtIso=run.checkedAtIso,
                    startedAtMs=run.checkedAtMs,
                    summary=sanitize_diagnostic(res.diagnostic) or f"{sname} reported {res.status}.",
                    failureCategory=res.failureCategory,
                ).model_dump()
                incidents.insert(0, new_inc)
                # Rebuild index map since we inserted at 0
                by_open_svc = {
                    str(inc["serviceId"]): i
                    for i, inc in enumerate(incidents)
                    if inc.get("status") == "ongoing" and inc.get("serviceId")
                }
        elif res.status == "operational" and open_idx is not None:
            inc = incidents[open_idx]
            started_ms = int(inc.get("startedAtMs", run.checkedAtMs) or run.checkedAtMs)
            inc["status"] = "resolved"
            inc["resolvedAtMs"] = run.checkedAtMs
            inc["resolvedAtIso"] = run.checkedAtIso
            inc["durationSeconds"] = max(0, (run.checkedAtMs - started_ms) // 1000)
        elif res.status == "unknown" and open_idx is not None:
            inc = incidents[open_idx]
            started_ms = int(inc.get("startedAtMs", run.checkedAtMs) or run.checkedAtMs)
            if (run.checkedAtMs - started_ms) > 4 * 3_600_000:
                inc["status"] = "resolved"
                inc["resolvedAtMs"] = run.checkedAtMs
                inc["resolvedAtIso"] = run.checkedAtIso
                inc["durationSeconds"] = max(0, (run.checkedAtMs - started_ms) // 1000)
                inc["summary"] = sanitize_diagnostic(
                    f"{inc.get('summary') or ''} (auto-closed after >4h with no telemetry)"
                )

    # Prune resolved incidents older than 45d and always retain ongoing incidents before applying cap.
    prune_cutoff_ms = run.checkedAtMs - 45 * 86_400_000
    kept = [
        inc for inc in incidents
        if inc.get("status") == "ongoing"
        or int(inc.get("resolvedAtMs") or inc.get("startedAtMs") or 0) >= prune_cutoff_ms
    ]
    ongoing = sorted(
        [inc for inc in kept if inc.get("status") == "ongoing"],
        key=lambda x: int(x.get("startedAtMs", 0) or 0),
        reverse=True,
    )
    resolved = sorted(
        [inc for inc in kept if inc.get("status") != "ongoing"],
        key=lambda x: int(x.get("startedAtMs", 0) or 0),
        reverse=True,
    )
    combined = ongoing + resolved[: max(0, MAX_STORED_INCIDENTS - len(ongoing))]
    combined.sort(key=lambda x: int(x.get("startedAtMs", 0) or 0), reverse=True)
    return combined


class StatusRepositoryProtocol(Protocol):
    def get_failure_streaks(self) -> Optional[Dict[str, int]]: ...
    def get_previous_statuses(self) -> Dict[str, ServiceStatus]: ...
    def try_acquire_refresh_lock(
        self, *, now_ms: Optional[int] = None, force: bool = False
    ) -> Tuple[bool, Optional[str]]: ...
    def release_refresh_lock(self) -> None: ...
    def record_check_run(self, run: StatusCheckRun) -> None: ...
    def get_overview(
        self, range_key: StatusRange = "24h", *, now_ms: Optional[int] = None
    ) -> Dict[str, Any]: ...


def _assemble_overview_response(
    *,
    range_key: StatusRange,
    now_ms: int,
    latest_run: Optional[StatusCheckRun],
    slots: List[Dict[str, Any]],
    incidents: List[Dict[str, Any]],
    last_refresh_at_ms: int,
) -> Dict[str, Any]:
    platform_timeline, platform_uptime, platform_coverage, platform_observed = _build_timeline_from_slots(
        slots, range_key=range_key, now_ms=now_ms, service_id=None
    )

    latest_services = latest_run.services if latest_run else {}
    service_views: List[Dict[str, Any]] = []
    counts = {
        "operational": 0,
        "degraded": 0,
        "outage": 0,
        "maintenance": 0,
        "unknown": 0,
    }

    for sdef in SERVICE_DEFINITIONS:
        res = latest_services.get(sdef.id)
        cur_status: ServiceStatus = res.status if res is not None else "unknown"
        counts[cur_status] = counts.get(cur_status, 0) + 1
        svc_timeline, svc_uptime, svc_coverage, svc_observed = _build_timeline_from_slots(
            slots, range_key=range_key, now_ms=now_ms, service_id=sdef.id
        )
        service_views.append(
            {
                "id": sdef.id,
                "name": sdef.name,
                "category": sdef.category,
                "criticality": sdef.criticality,
                "description": sdef.description,
                "signalSources": list(sdef.signalSources),
                "limitations": sdef.limitations,
                "currentStatus": cur_status,
                "lastCheckedAtIso": _iso_from_ms(res.checkedAtMs) if res is not None else None,
                "latencyMs": res.latencyMs if res is not None else None,
                "successRatePercent": res.successRatePercent if res is not None else None,
                "sampleCount": res.sampleCount if res is not None else None,
                "diagnostic": res.diagnostic if res is not None else "No monitoring check recorded yet.",
                "failureCategory": res.failureCategory if res is not None else None,
                "source": res.source if res is not None else "unobserved",
                "monitoringError": res.monitoringError if res is not None else False,
                "dampened": res.dampened if res is not None else False,
                "uptimePercent": svc_uptime,
                "coveragePercent": svc_coverage,
                "observedSegments": svc_observed,
                "totalSegments": len(svc_timeline),
                "timeline": [seg.model_dump() for seg in svc_timeline],
            }
        )

    interval_ms = get_monitoring_interval_ms()
    last_checked_ms = latest_run.checkedAtMs if latest_run else 0
    is_stale = latest_run is None or (now_ms - last_checked_ms) > (interval_ms + STALE_GRACE_MS)
    overall_status: PlatformStatus = (
        latest_run.overallStatus
        if latest_run is not None
        else "unknown"
    )
    if latest_run is not None and (now_ms - last_checked_ms) > max(interval_ms * 3, 45 * 60 * 1000):
        # Data significantly older than expected cadence is too stale to assert live operational health
        overall_status = "unknown"

    ongoing_incidents = [inc for inc in incidents if inc.get("status") == "ongoing"]
    critical_incident = next(
        (inc for inc in ongoing_incidents if inc.get("severity") == "outage"),
        ongoing_incidents[0] if ongoing_incidents else None,
    )

    next_allowed_ms = (
        last_refresh_at_ms + FORCE_REFRESH_COOLDOWN_MS if last_refresh_at_ms > 0 else now_ms
    )

    from status_monitoring.alerts import get_alerting_status_summary

    catalog_freshness: Dict[str, Any] = {
        "lastCompletedAtIso": None,
        "lastStatus": "UNKNOWN",
        "totalRecords": None,
    }
    try:
        from ei.v3_repository import get_ei_v3_repository

        ei_repo = get_ei_v3_repository()
        sync_state = ei_repo.get_catalog_sync_state()
        stats = ei_repo.get_catalog_index_stats(sync_state=sync_state, cached_only=True)
        raw_total_records = int(getattr(stats, "totalRecords", 0) or 0)
        last_comp = int(
            getattr(sync_state, "lastSuccessfulSyncAtMs", 0)
            or getattr(sync_state, "lastCompletedAtMs", 0)
            or 0
        )
        sync_status_val = str(
            getattr(sync_state, "status", None)
            or getattr(sync_state, "lastStatus", None)
            or "IDLE"
        )
        catalog_freshness = {
            "lastCompletedAtIso": _iso_from_ms(last_comp) if last_comp > 0 else None,
            "lastStatus": sync_status_val,
            "totalRecords": raw_total_records if raw_total_records > 0 else None,
        }
    except Exception:
        pass

    return {
        "range": range_key,
        "generatedAt": _iso_from_ms(now_ms),
        "overallStatus": overall_status,
        "maintenanceActive": latest_run.maintenanceActive if latest_run else False,
        "maintenanceMode": latest_run.maintenanceMode if latest_run else "none",
        "lastCheckedAtIso": latest_run.checkedAtIso if latest_run else None,
        "lastCheckedAtMs": last_checked_ms or None,
        "isStale": is_stale,
        "monitoringIntervalSeconds": interval_ms // 1000,
        "retentionDays": RETENTION_DAYS,
        "nextRefreshAllowedAtIso": _iso_from_ms(next_allowed_ms),
        "summaryCounts": counts,
        "totalServices": len(SERVICE_DEFINITIONS),
        "platformUptimePercent": platform_uptime,
        "platformCoveragePercent": platform_coverage,
        "platformObservedSegments": platform_observed,
        "platformTotalSegments": len(platform_timeline),
        "platformTimeline": [seg.model_dump() for seg in platform_timeline],
        "services": service_views,
        "currentCriticalIncident": critical_incident,
        "incidents": incidents[:25],
        "alerting": get_alerting_status_summary(),
        "catalogFreshness": catalog_freshness,
        "severityRules": (
            f"Full maintenance -> Maintenance. No verified checks or data >{max(interval_ms * 3, 45 * 60 * 1000) // 60_000}m stale -> Unknown. "
            "Critical service outage (Core API, Firestore, Auth) or 2+ primary outages -> Major Outage. "
            "Single primary outage (Streaming, Catalogue, Search) -> Partial Outage. "
            "Any degraded service or secondary outage -> Degraded. Otherwise -> Operational."
        ),
    }


class InMemoryStatusRepository:
    """Thread-safe in-memory status repository for unit tests and local dev."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest_run: Optional[StatusCheckRun] = None
        self._streaks: Dict[str, int] = {}
        self._incidents: List[Dict[str, Any]] = []
        self._days: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._refresh_lock_until_ms: int = 0
        self._last_refresh_at_ms: int = 0
        self._alerted_outage_ids: set[str] = set()

    def get_alerted_outage_ids(self, *, bypass_cache: bool = False) -> set[str]:
        with self._lock:
            return set(self._alerted_outage_ids)

    def set_alerted_outage_ids(self, ids: set[str]) -> None:
        with self._lock:
            self._alerted_outage_ids = {str(x) for x in ids if x}

    def get_failure_streaks(self, *, bypass_cache: bool = False) -> Dict[str, int]:
        with self._lock:
            return dict(self._streaks)

    def get_previous_statuses(self, *, bypass_cache: bool = False) -> Dict[str, ServiceStatus]:
        with self._lock:
            if not self._latest_run:
                return {}
            return {sid: res.status for sid, res in self._latest_run.services.items()}

    def try_acquire_refresh_lock(
        self, *, now_ms: Optional[int] = None, force: bool = False
    ) -> Tuple[bool, Optional[str]]:
        cur = now_ms if now_ms is not None else _utc_now_ms()
        cooldown = FORCE_REFRESH_COOLDOWN_MS if force else MIN_REFRESH_COOLDOWN_MS
        with self._lock:
            if self._refresh_lock_until_ms > cur:
                return (False, "locked")
            if self._last_refresh_at_ms > 0 and (cur - self._last_refresh_at_ms) < cooldown:
                return (False, "cooldown")
            self._refresh_lock_until_ms = cur + REFRESH_LOCK_LEASE_MS
            return (True, None)

    def release_refresh_lock(self) -> None:
        with self._lock:
            self._refresh_lock_until_ms = 0

    def record_check_run(self, run: StatusCheckRun, *, release_lock: bool = True) -> None:
        day = _day_str_from_ms(run.checkedAtMs)
        slot_key = _slot_index_from_ms(run.checkedAtMs)
        encoded = _encode_run_slot(run)
        cutoff_day = (
            datetime.fromtimestamp(run.checkedAtMs / 1000.0, tz=timezone.utc)
            - timedelta(days=RETENTION_DAYS + 1)
        ).strftime("%Y-%m-%d")

        with self._lock:
            self._latest_run = run
            self._streaks = {sid: res.failureStreak for sid, res in run.services.items()}
            self._incidents = _update_incidents(self._incidents, run)
            day_bucket = self._days.setdefault(day, {})
            prev_slot = day_bucket.get(slot_key)
            if isinstance(prev_slot, dict):
                prev_ov = _platform_to_segment_status(str(prev_slot.get("ov", "unknown")))
                curr_ov = _platform_to_segment_status(str(encoded.get("ov", "unknown")))
                merged_sv = dict(prev_slot.get("sv") or {})
                for sid, sdata in (encoded.get("sv") or {}).items():
                    ps = merged_sv.get(sid)
                    if isinstance(ps, dict):
                        pst = CODE_TO_STATUS.get(str(ps.get("s", "unk")), "unknown")
                        cst = CODE_TO_STATUS.get(str(sdata.get("s", "unk")), "unknown")
                        merged_sv[sid] = sdata if worst_service_status(pst, cst) == cst and cst != pst else (ps if worst_service_status(pst, cst) == pst and cst != pst else sdata)
                    else:
                        merged_sv[sid] = sdata
                merged_ov = encoded["ov"] if worst_service_status(prev_ov, curr_ov) == curr_ov else prev_slot["ov"]
                day_bucket[slot_key] = {**encoded, "ov": merged_ov, "sv": merged_sv}
            else:
                day_bucket[slot_key] = encoded
            for old_day in [d for d in self._days if d < cutoff_day]:
                del self._days[old_day]
            self._last_refresh_at_ms = run.checkedAtMs
            if release_lock:
                self._refresh_lock_until_ms = 0

    def get_overview(
        self, range_key: StatusRange = "24h", *, now_ms: Optional[int] = None
    ) -> Dict[str, Any]:
        cur = now_ms if now_ms is not None else _utc_now_ms()
        days_needed = 2 if range_key == "24h" else (8 if range_key == "7d" else 31)
        now_dt = datetime.fromtimestamp(cur / 1000.0, tz=timezone.utc)
        target_days = [(now_dt - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days_needed)]

        with self._lock:
            slots: List[Dict[str, Any]] = []
            for d in target_days:
                day_slots = self._days.get(d)
                if day_slots:
                    slots.extend(day_slots.values())
            return _assemble_overview_response(
                range_key=range_key,
                now_ms=cur,
                latest_run=self._latest_run,
                slots=slots,
                incidents=list(self._incidents),
                last_refresh_at_ms=self._last_refresh_at_ms,
            )


def get_status_firestore_client() -> Optional[Any]:
    """Returns the configured Firestore client (reusing config service's REST-transport client)."""
    try:
        from config.service import get_config_repository

        cfg_repo = get_config_repository()
        db_fn = getattr(cfg_repo, "_db", None)
        if callable(db_fn):
            return db_fn()
    except Exception:
        pass
    try:
        from config.auth import get_firebase_app
        from config.repository import FirestoreConfigRepository, _get_fb_firestore

        fb_firestore = _get_fb_firestore()
        if fb_firestore is None:
            return None
        app = get_firebase_app()
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        client = (
            fb_firestore.client(app=app, database_id=database_id)
            if database_id
            else fb_firestore.client(app=app)
        )
        return FirestoreConfigRepository._configure_rest_transport(client)
    except Exception:
        return None


class FirestoreStatusRepository:
    """Bounded Firestore implementation using 1 meta doc + 1 doc per UTC day."""

    def __init__(self, prefix: Optional[str] = None, db_override: Any = None) -> None:
        self._prefix = (
            prefix
            or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox").strip()
            or "laterbox"
        )
        self._db_override = db_override
        self._cached_db: Optional[Any] = None
        self._lock = threading.Lock()
        self._local_lock_until_ms: int = 0
        self._cached_meta: Optional[Dict[str, Any]] = None
        self._cached_meta_exp: float = 0.0
        self._cached_overview: Dict[str, Tuple[Dict[str, Any], float]] = {}
        self._stale_overview: Dict[str, Tuple[Dict[str, Any], float]] = {}
        self._last_seen_remote_refresh_ms: int = 0
        self._cache_gen: int = 0

    def get_alerted_outage_ids(self, *, bypass_cache: bool = False) -> Optional[set[str]]:
        try:
            meta = self._read_meta(bypass_cache=bypass_cache)
            raw = meta.get("alertedOutageServiceIds")
            if isinstance(raw, list):
                return {str(x) for x in raw if x}
            return set()
        except Exception as exc:
            logger.debug("Failed reading alertedOutageServiceIds: %s", type(exc).__name__)
            return None

    def set_alerted_outage_ids(self, ids: set[str]) -> None:
        clean = sorted({str(x) for x in ids if x})
        try:
            db = self._db()
            self._meta_ref(db).set({"alertedOutageServiceIds": clean}, merge=True)
            with self._lock:
                self._cache_gen += 1
                if self._cached_meta is not None:
                    self._cached_meta = {**self._cached_meta, "alertedOutageServiceIds": clean}
        except Exception as exc:
            logger.debug("Failed persisting alertedOutageServiceIds: %s", type(exc).__name__)

    def _db(self) -> Any:
        if self._db_override is not None:
            return self._db_override
        from storage.sqlite_firestore import get_sqlite_firestore_client, is_sqlite_backend_enabled

        if is_sqlite_backend_enabled():
            return get_sqlite_firestore_client()
        if self._cached_db is not None:
            return self._cached_db
        client = get_status_firestore_client()
        if client is None:
            raise RuntimeError("Firestore client is unavailable.")
        self._cached_db = client
        return client

    def _meta_ref(self, db: Any):
        return db.collection(f"{self._prefix}_system_status_meta").document("latest")

    def _day_ref(self, db: Any, day_str: str):
        return db.collection(f"{self._prefix}_system_status_days").document(day_str)

    def _read_meta(self, *, bypass_cache: bool = False) -> Dict[str, Any]:
        from firestore_telemetry import record_firestore_op

        now_mono = time.monotonic()
        with self._lock:
            if not bypass_cache and self._cached_meta is not None and now_mono < self._cached_meta_exp:
                return dict(self._cached_meta)
            gen = self._cache_gen
        db = self._db()
        from config.repository import firestore_get_with_timeout

        snap = firestore_get_with_timeout(self._meta_ref(db), timeout=10.0)
        record_firestore_op(repository="status", collection="system_status_meta", op_type="point_read", count=1)
        data = (snap.to_dict() or {}) if getattr(snap, "exists", False) else {}
        with self._lock:
            if self._cache_gen == gen:
                self._cached_meta = dict(data)
                self._cached_meta_exp = time.monotonic() + 30.0
        return data

    def get_failure_streaks(self, *, bypass_cache: bool = False) -> Optional[Dict[str, int]]:
        try:
            meta = self._read_meta(bypass_cache=bypass_cache)
            raw = meta.get("streaks")
            if isinstance(raw, dict):
                return {str(k): int(v or 0) for k, v in raw.items()}
            return {}
        except Exception as exc:
            logger.debug("Failed reading status failure streaks: %s", type(exc).__name__)
            return None

    def get_previous_statuses(self, *, bypass_cache: bool = False) -> Dict[str, ServiceStatus]:
        try:
            meta = self._read_meta(bypass_cache=bypass_cache)
            raw_latest = meta.get("latestRun")
            if isinstance(raw_latest, dict):
                svcs = raw_latest.get("services")
                if isinstance(svcs, dict):
                    out: Dict[str, ServiceStatus] = {}
                    for sid, sdata in svcs.items():
                        if isinstance(sdata, dict) and sdata.get("status"):
                            out[str(sid)] = sdata["status"]
                    return out
        except Exception as exc:
            logger.debug("Failed reading previous statuses: %s", type(exc).__name__)
        return {}

    def try_acquire_refresh_lock(
        self, *, now_ms: Optional[int] = None, force: bool = False
    ) -> Tuple[bool, Optional[str]]:
        from firestore_telemetry import record_firestore_op

        cur = now_ms if now_ms is not None else _utc_now_ms()
        cooldown = FORCE_REFRESH_COOLDOWN_MS if force else MIN_REFRESH_COOLDOWN_MS

        with self._lock:
            if self._local_lock_until_ms > cur:
                return (False, "locked")
            self._local_lock_until_ms = cur + REFRESH_LOCK_LEASE_MS

        try:
            db = self._db()
            meta_ref = self._meta_ref(db)
            if hasattr(db, "transaction"):
                from config.repository import _get_fb_firestore

                fb_fs = _get_fb_firestore()
                txn = db.transaction()

                def _acquire_in_txn(t: Any) -> Tuple[bool, Optional[str], int, int]:
                    snap = meta_ref.get(transaction=t)
                    m = (snap.to_dict() or {}) if getattr(snap, "exists", False) else {}
                    r_lock = int(m.get("refreshLockUntilMs", 0) or 0)
                    r_last = int(m.get("lastRefreshAtMs", 0) or 0)
                    if r_lock > cur:
                        return (False, "locked", r_lock, r_last)
                    if r_last > 0 and (cur - r_last) < cooldown:
                        return (False, "cooldown", r_lock, r_last)
                    t.set(meta_ref, {"refreshLockUntilMs": cur + REFRESH_LOCK_LEASE_MS}, merge=True)
                    return (True, None, cur + REFRESH_LOCK_LEASE_MS, r_last)

                if fb_fs is not None and hasattr(txn, "_max_attempts"):
                    @fb_fs.transactional
                    def _wrapped(t: Any) -> Tuple[bool, Optional[str], int, int]:
                        return _acquire_in_txn(t)

                    ok, reason, r_lock, r_last = _wrapped(txn)
                elif hasattr(txn, "run") and callable(txn.run):
                    ok, reason, r_lock, r_last = txn.run(_acquire_in_txn)
                else:
                    ok, reason, r_lock, r_last = _acquire_in_txn(txn)
                record_firestore_op(repository="status", collection="system_status_meta", op_type="point_read", count=1)
                if not ok:
                    with self._lock:
                        self._local_lock_until_ms = r_lock if reason == "locked" else 0
                        if r_last > self._last_seen_remote_refresh_ms:
                            self._last_seen_remote_refresh_ms = r_last
                            self._cache_gen += 1
                            self._cached_meta = None
                            self._cached_overview.clear()
                            self._stale_overview.clear()
                    return (False, reason)
                record_firestore_op(repository="status", collection="system_status_meta", op_type="write", count=1)
                return (True, None)

            meta = self._read_meta(bypass_cache=True)
            remote_lock_until = int(meta.get("refreshLockUntilMs", 0) or 0)
            last_refresh = int(meta.get("lastRefreshAtMs", 0) or 0)

            if remote_lock_until > cur:
                with self._lock:
                    self._local_lock_until_ms = remote_lock_until
                    if last_refresh > self._last_seen_remote_refresh_ms:
                        self._last_seen_remote_refresh_ms = last_refresh
                        self._cache_gen += 1
                        self._cached_meta = None
                        self._cached_overview.clear()
                        self._stale_overview.clear()
                return (False, "locked")
            if last_refresh > 0 and (cur - last_refresh) < cooldown:
                with self._lock:
                    self._local_lock_until_ms = 0
                    if last_refresh > self._last_seen_remote_refresh_ms:
                        self._last_seen_remote_refresh_ms = last_refresh
                        self._cache_gen += 1
                        self._cached_meta = None
                        self._cached_overview.clear()
                        self._stale_overview.clear()
                return (False, "cooldown")

            meta_ref.set({"refreshLockUntilMs": cur + REFRESH_LOCK_LEASE_MS}, merge=True)
            record_firestore_op(repository="status", collection="system_status_meta", op_type="write", count=1)
            return (True, None)
        except Exception as exc:
            with self._lock:
                self._local_lock_until_ms = 0
            logger.warning("Failed acquiring status refresh lock: %s", type(exc).__name__)
            return (False, "lock_error")

    def release_refresh_lock(self) -> None:
        with self._lock:
            self._local_lock_until_ms = 0
        try:
            db = self._db()
            self._meta_ref(db).set({"refreshLockUntilMs": 0}, merge=True)
            from firestore_telemetry import record_firestore_op
            record_firestore_op(repository="status_monitoring", collection="system_status_meta", op_type="write", count=1)
        except Exception:
            pass

    def record_check_run(self, run: StatusCheckRun, *, release_lock: bool = True) -> None:
        from firestore_telemetry import record_firestore_op

        db = self._db()
        day = _day_str_from_ms(run.checkedAtMs)
        slot_key = _slot_index_from_ms(run.checkedAtMs)
        encoded = _encode_run_slot(run)
        expire_dt = datetime.fromtimestamp(
            (run.checkedAtMs + FIRESTORE_TTL_DAYS * 86_400_000) / 1000.0, tz=timezone.utc
        )

        meta = self._read_meta(bypass_cache=True)
        existing_incidents = meta.get("incidents") if isinstance(meta.get("incidents"), list) else []
        updated_incidents = _update_incidents(existing_incidents, run)
        next_streaks = {sid: res.failureStreak for sid, res in run.services.items()}
        existing_alerted = meta.get("alertedOutageServiceIds") if isinstance(meta.get("alertedOutageServiceIds"), list) else []

        # Preserve worst status inside the same 5-minute UTC slot
        day_ref = self._day_ref(db, day)
        try:
            day_snap = day_ref.get()
            if getattr(day_snap, "exists", False):
                prev_slot = ((day_snap.to_dict() or {}).get("slots") or {}).get(slot_key)
                if isinstance(prev_slot, dict):
                    prev_ov = _platform_to_segment_status(str(prev_slot.get("ov", "unknown")))
                    curr_ov = _platform_to_segment_status(str(encoded.get("ov", "unknown")))
                    merged_sv = dict(prev_slot.get("sv") or {})
                    for sid, sdata in (encoded.get("sv") or {}).items():
                        ps = merged_sv.get(sid)
                        if isinstance(ps, dict):
                            pst = CODE_TO_STATUS.get(str(ps.get("s", "unk")), "unknown")
                            cst = CODE_TO_STATUS.get(str(sdata.get("s", "unk")), "unknown")
                            merged_sv[sid] = ps if (worst_service_status(pst, cst) == pst and cst != pst) else sdata
                        else:
                            merged_sv[sid] = sdata
                    merged_ov = encoded["ov"] if worst_service_status(prev_ov, curr_ov) == curr_ov else prev_slot["ov"]
                    encoded = {**encoded, "ov": merged_ov, "sv": merged_sv}
        except Exception:
            pass

        new_meta: Dict[str, Any] = {
            "latestRun": run.model_dump(mode="json"),
            "streaks": next_streaks,
            "incidents": updated_incidents,
            "lastRefreshAtMs": run.checkedAtMs,
        }
        if release_lock:
            new_meta["refreshLockUntilMs"] = 0
        if "alertedOutageServiceIds" not in meta:
            new_meta["alertedOutageServiceIds"] = existing_alerted
        day_payload = {
            "date": day,
            "expireAt": expire_dt,
            "updatedAtMs": run.checkedAtMs,
            "slots": {slot_key: encoded},
        }

        if hasattr(db, "batch"):
            batch = db.batch()
            batch.set(self._meta_ref(db), new_meta, merge=True)
            batch.set(day_ref, day_payload, merge=True)
            batch.commit()
        else:
            self._meta_ref(db).set(new_meta, merge=True)
            day_ref.set(day_payload, merge=True)

        merged_cache_meta = {**meta, **new_meta}
        record_firestore_op(repository="status", collection="system_status_write", op_type="write", count=2)
        with self._lock:
            if release_lock:
                self._local_lock_until_ms = 0
            self._last_seen_remote_refresh_ms = max(self._last_seen_remote_refresh_ms, run.checkedAtMs)
            self._cache_gen += 1
            self._cached_meta = merged_cache_meta
            self._cached_meta_exp = time.monotonic() + 30.0
            self._cached_overview.clear()
            self._stale_overview.clear()

    def get_overview(
        self, range_key: StatusRange = "24h", *, now_ms: Optional[int] = None
    ) -> Dict[str, Any]:
        from firestore_telemetry import (
            get_firestore_quota_retry_after,
            is_firestore_quota_error,
            record_firestore_op,
            trip_firestore_quota_breaker,
        )
        from storage.sqlite_firestore import is_sqlite_backend_enabled

        stale_fallback: Optional[Dict[str, Any]] = None
        with self._lock:
            gen = self._cache_gen
            if now_ms is None:
                now_mono = time.monotonic()
                cached = self._cached_overview.get(range_key)
                if cached is not None and now_mono < cached[1]:
                    return cached[0]
                stale_entry = self._stale_overview.get(range_key)
                if stale_entry is not None and now_mono < stale_entry[1]:
                    stale_fallback = stale_entry[0]

        cur = now_ms if now_ms is not None else _utc_now_ms()
        try:
            db = self._db()
            retry_after = 0 if is_sqlite_backend_enabled() else get_firestore_quota_retry_after(record_short_circuit=True)
            if retry_after > 0:
                if stale_fallback is not None:
                    return {**stale_fallback, "isStale": True, "degraded": True}
                raise StatusStorageThrottled(retry_after)
            meta = self._read_meta()

            latest_run: Optional[StatusCheckRun] = None
            raw_latest = meta.get("latestRun")
            if isinstance(raw_latest, dict):
                try:
                    latest_run = StatusCheckRun.model_validate(raw_latest)
                except Exception:
                    latest_run = None

            incidents = meta.get("incidents") if isinstance(meta.get("incidents"), list) else []
            last_refresh_at_ms = int(meta.get("lastRefreshAtMs", 0) or 0)

            days_needed = 2 if range_key == "24h" else (8 if range_key == "7d" else 31)
            now_dt = datetime.fromtimestamp(cur / 1000.0, tz=timezone.utc)
            target_days = [(now_dt - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days_needed)]
            refs = [self._day_ref(db, d) for d in target_days]

            slots: List[Dict[str, Any]] = []
            if refs:
                if hasattr(db, "get_all"):
                    try:
                        snaps = list(db.get_all(refs, timeout=10.0))
                    except TypeError:
                        snaps = list(db.get_all(refs))
                else:
                    def _get_one(r: Any) -> Any:
                        try:
                            return r.get(timeout=10.0)
                        except TypeError:
                            return r.get()

                    snaps = [_get_one(r) for r in refs]
                record_firestore_op(repository="status", collection="system_status_days", op_type="batch_read", count=len(refs))
                for snap in snaps:
                    if getattr(snap, "exists", False):
                        doc = snap.to_dict() or {}
                        day_slots = doc.get("slots")
                        if isinstance(day_slots, dict):
                            for v in day_slots.values():
                                if isinstance(v, dict):
                                    slots.append(v)
        except Exception as exc:
            if is_firestore_quota_error(exc):
                trip_firestore_quota_breaker(repository="status", collection="system_status")
            if stale_fallback is not None:
                logger.warning(
                    "Serving stale system status overview for %s after %s",
                    range_key,
                    type(exc).__name__,
                )
                return {**stale_fallback, "isStale": True, "degraded": True}
            raise

        result = _assemble_overview_response(
            range_key=range_key,
            now_ms=cur,
            latest_run=latest_run,
            slots=slots,
            incidents=incidents,
            last_refresh_at_ms=last_refresh_at_ms,
        )
        if now_ms is None:
            now_done = time.monotonic()
            with self._lock:
                if self._cache_gen == gen:
                    self._cached_overview[range_key] = (result, now_done + 30.0)
                    self._stale_overview[range_key] = (result, now_done + 1800.0)
        return result


_repo_lock = threading.Lock()
_status_repo: Optional[StatusRepositoryProtocol] = None


def set_status_repository_for_testing(repo: Optional[StatusRepositoryProtocol]) -> None:
    global _status_repo
    with _repo_lock:
        _status_repo = repo


def get_status_repository() -> StatusRepositoryProtocol:
    global _status_repo
    from storage.sqlite_firestore import is_sqlite_backend_enabled

    with _repo_lock:
        if _status_repo is not None:
            return _status_repo
        if is_sqlite_backend_enabled():
            _status_repo = FirestoreStatusRepository()
            return _status_repo
        client = get_status_firestore_client()
        if client is not None:
            _status_repo = FirestoreStatusRepository()
            return _status_repo
        _status_repo = InMemoryStatusRepository()
        return _status_repo
