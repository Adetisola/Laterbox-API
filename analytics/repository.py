"""Analytics storage, rollup aggregation, 5-minute live session tracking, and overview queries."""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Protocol

from analytics.models import (
    ALLOWED_FEATURE_IDS,
    ALLOWED_SCREEN_IDS,
    LIVE_SESSION_WINDOW_MS,
    RETENTION_DAYS,
    AnalyticsEventInput,
    AnalyticsRange,
)
from config.auth import get_firebase_app

try:
    from firebase_admin import firestore as fb_firestore
except Exception:  # pragma: no cover
    fb_firestore = None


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


class AnalyticsRepositoryProtocol(Protocol):
    def ingest_events(self, events: List[AnalyticsEventInput], *, now_ms: Optional[int] = None) -> Dict[str, Any]: ...
    def get_overview(self, range_key: AnalyticsRange = "7d", *, now_ms: Optional[int] = None) -> Dict[str, Any]: ...


class InMemoryAnalyticsRepository:
    """Thread-safe analytics repository with exact same semantics as Firestore backend for dev/test."""

    def __init__(self, clock_ms: Callable[[], int] = _utc_now_ms) -> None:
        self._lock = threading.Lock()
        self._clock_ms = clock_ms
        self._seen_event_ids: deque[str] = deque(maxlen=50000)
        self._seen_set: set[str] = set()
        self._daily: Dict[str, Dict[str, Any]] = {}
        self._hourly: Dict[str, Dict[str, Any]] = {}
        self._live_sessions: Dict[str, Dict[str, Any]] = {}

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
        stale_session_cutoff = now_ms - (LIVE_SESSION_WINDOW_MS * 6)
        for sid in [k for k, v in self._live_sessions.items() if v.get("lastHeartbeatAtMs", 0) < stale_session_cutoff]:
            del self._live_sessions[sid]

    def ingest_events(self, events: List[AnalyticsEventInput], *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        accepted = 0
        duplicates = 0
        live_updated = 0

        with self._lock:
            self._prune_old_buckets(current_ms)
            for ev in events:
                if not self._remember_event_id(ev.eventId):
                    duplicates += 1
                    continue
                effective_ts = _normalize_event_ts(ev.timestampMs, current_ms)
                if effective_ts is None:
                    continue
                accepted += 1

                day = _day_key(effective_ts)
                d_bucket = self._daily.setdefault(
                    day,
                    {
                        "eventsCount": 0,
                        "sessionsStarted": 0,
                        "screenViews": 0,
                        "featureUses": 0,
                        "screens": {},
                        "features": {},
                        "versionInstalls": {},
                        "installs": set(),
                    },
                )
                d_bucket["eventsCount"] += 1
                d_bucket["installs"].add(ev.installId)

                hour = _hour_key(effective_ts)
                h_bucket = self._hourly.setdefault(
                    hour,
                    {"eventsCount": 0, "sessionsStarted": 0, "screenViews": 0, "featureUses": 0},
                )
                h_bucket["eventsCount"] += 1

                v_key = _version_key(ev.versionName, ev.versionCode)
                d_bucket["versionInstalls"].setdefault(v_key, set()).add(ev.installId)

                if ev.eventType == "app_session_started":
                    d_bucket["sessionsStarted"] += 1
                    h_bucket["sessionsStarted"] += 1
                elif ev.eventType == "screen_viewed" and ev.screenId:
                    d_bucket["screenViews"] += 1
                    h_bucket["screenViews"] += 1
                    d_bucket["screens"][ev.screenId] = d_bucket["screens"].get(ev.screenId, 0) + 1
                elif ev.eventType == "feature_used" and ev.featureId:
                    d_bucket["featureUses"] += 1
                    h_bucket["featureUses"] += 1
                    d_bucket["features"][ev.featureId] = d_bucket["features"].get(ev.featureId, 0) + 1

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
                        }

        return {
            "acceptedCount": accepted,
            "skippedDuplicates": duplicates,
            "liveUpdated": live_updated,
        }

    def get_overview(self, range_key: AnalyticsRange = "7d", *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else self._clock_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)

        with self._lock:
            live_cutoff = current_ms - LIVE_SESSION_WINDOW_MS
            active_live_list = [
                s
                for s in self._live_sessions.values()
                if not s.get("ended") and int(s.get("lastHeartbeatAtMs", 0)) >= live_cutoff
            ]
            live_sessions = len(active_live_list)
            live_installs = len({str(s.get("installId") or "") for s in active_live_list if s.get("installId")})

            days_30 = [
                (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
                for offset in reversed(range(30))
            ]
            dau_set: set[str] = set()
            wau_set: set[str] = set()
            mau_set: set[str] = set()
            for idx, day in enumerate(days_30):
                b = self._daily.get(day)
                if not b:
                    continue
                inst = b["installs"]
                mau_set.update(inst)
                if idx >= 23:
                    wau_set.update(inst)
                if idx == 29:
                    dau_set.update(inst)

            days_count = 1 if range_key == "24h" else (7 if range_key == "7d" else 30)
            target_days = [
                (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
                for offset in reversed(range(days_count))
            ]

            total_events = 0
            total_sessions = 0
            total_screens = 0
            total_features = 0
            screen_totals: Dict[str, int] = {}
            feature_totals: Dict[str, int] = {}
            version_install_sets: Dict[str, set[str]] = {}
            installs_union: set[str] = set()

            for day in target_days:
                b = self._daily.get(day)
                if not b:
                    continue
                total_events += b["eventsCount"]
                total_sessions += b["sessionsStarted"]
                total_screens += b["screenViews"]
                total_features += b["featureUses"]
                installs_union.update(b["installs"])
                for k, v in b["screens"].items():
                    screen_totals[k] = screen_totals.get(k, 0) + v
                for k, v in b["features"].items():
                    feature_totals[k] = feature_totals.get(k, 0) + v
                for k, inst_set in b["versionInstalls"].items():
                    version_install_sets.setdefault(k, set()).update(inst_set)

            version_totals = {k: len(v) for k, v in version_install_sets.items() if v}

            trend: List[Dict[str, Any]] = []
            if range_key == "24h":
                for offset in reversed(range(24)):
                    dt = now_dt - timedelta(hours=offset)
                    hk = dt.strftime("%Y-%m-%dT%H")
                    hb = self._hourly.get(hk, {})
                    trend.append(
                        {
                            "bucketLabel": dt.strftime("%H:00"),
                            "timestampIso": dt.strftime("%Y-%m-%dT%H:00:00Z"),
                            "eventsCount": int(hb.get("eventsCount", 0)),
                            "sessionsStarted": int(hb.get("sessionsStarted", 0)),
                            "screenViews": int(hb.get("screenViews", 0)),
                            "featureUses": int(hb.get("featureUses", 0)),
                        }
                    )
            else:
                for day in target_days:
                    db = self._daily.get(day, {})
                    trend.append(
                        {
                            "bucketLabel": day[5:],
                            "timestampIso": f"{day}T00:00:00Z",
                            "eventsCount": int(db.get("eventsCount", 0)),
                            "sessionsStarted": int(db.get("sessionsStarted", 0)),
                            "screenViews": int(db.get("screenViews", 0)),
                            "featureUses": int(db.get("featureUses", 0)),
                        }
                    )

        return _format_overview_response(
            range_key=range_key,
            now_dt=now_dt,
            live_active_sessions=live_sessions,
            live_active_installs=live_installs,
            active_installs=len(installs_union),
            dau=len(dau_set),
            wau=len(wau_set),
            mau=len(mau_set),
            total_sessions=total_sessions,
            total_events=total_events,
            total_screen_views=total_screens,
            total_feature_uses=total_features,
            screen_totals=screen_totals,
            feature_totals=feature_totals,
            version_totals=version_totals,
            trend=trend,
        )


def _format_overview_response(
    *,
    range_key: AnalyticsRange,
    now_dt: datetime,
    live_active_sessions: int,
    live_active_installs: int,
    active_installs: int,
    dau: int,
    wau: int,
    mau: int,
    total_sessions: int,
    total_events: int,
    total_screen_views: int,
    total_feature_uses: int,
    screen_totals: Dict[str, int],
    feature_totals: Dict[str, int],
    version_totals: Dict[str, int],
    trend: List[Dict[str, Any]],
) -> Dict[str, Any]:
    top_screens = [
        {"id": sid, "label": ALLOWED_SCREEN_IDS.get(sid, sid), "count": cnt}
        for sid, cnt in sorted(screen_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    top_features = [
        {"id": fid, "label": ALLOWED_FEATURE_IDS.get(fid, fid), "count": cnt}
        for fid, cnt in sorted(feature_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]
    total_ver_installs = sum(version_totals.values()) or 1
    version_distribution = [
        {
            "label": label,
            "count": cnt,
            "sharePercent": round((cnt / total_ver_installs) * 100.0, 1),
        }
        for label, cnt in sorted(version_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]
    return {
        "range": range_key,
        "generatedAt": now_dt.isoformat().replace("+00:00", "Z"),
        "liveWindowMinutes": LIVE_SESSION_WINDOW_MS // 60000,
        "retentionDays": RETENTION_DAYS,
        "kpis": {
            "liveActiveSessions": live_active_sessions,
            "liveActiveInstalls": live_active_installs,
            "activeInstalls": active_installs,
            "dau": dau,
            "wau": wau,
            "mau": mau,
            "totalSessions": total_sessions,
            "totalEvents": total_events,
            "totalScreenViews": total_screen_views,
            "totalFeatureUses": total_feature_uses,
        },
        "trend": trend,
        "topScreens": top_screens,
        "topFeatures": top_features,
        "versionDistribution": version_distribution,
    }


class FirestoreAnalyticsRepository:
    """Firestore-backed aggregated analytics store reusing configured prefix & Firebase Admin SDK."""

    def __init__(self, prefix: Optional[str] = None) -> None:
        self._prefix = (prefix or os.environ.get("LATERBOX_FIRESTORE_COLLECTION_PREFIX", "laterbox")).strip() or "laterbox"
        self._dedupe_lock = threading.Lock()
        self._seen_event_ids: deque[str] = deque(maxlen=10000)
        self._seen_set: set[str] = set()

    def _db(self) -> Any:
        app = get_firebase_app()
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        if database_id:
            return fb_firestore.client(app=app, database_id=database_id)
        return fb_firestore.client(app=app)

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
        txn = db.transaction()
        if fb_firestore is not None and hasattr(txn, "_max_attempts"):
            @fb_firestore.transactional
            def _wrapped(transaction: Any) -> Any:
                return fn(transaction)

            return _wrapped(txn)
        if hasattr(txn, "run") and callable(txn.run):
            return txn.run(fn)
        return fn(txn)

    def _build_daily_increment_payload(self, ev: AnalyticsEventInput, effective_ts: int) -> Dict[str, Any]:
        day = _day_key(effective_ts)
        hr = datetime.fromtimestamp(effective_ts / 1000.0, tz=timezone.utc).strftime("%H")
        inc = fb_firestore.Increment if fb_firestore is not None else (lambda v: v)
        payload: Dict[str, Any] = {
            "day": day,
            "eventsCount": inc(1),
            f"hourly.{hr}.eventsCount": inc(1),
        }
        if ev.eventType == "app_session_started":
            payload["sessionsStarted"] = inc(1)
            payload[f"hourly.{hr}.sessionsStarted"] = inc(1)
        elif ev.eventType == "screen_viewed" and ev.screenId:
            payload["screenViews"] = inc(1)
            payload[f"hourly.{hr}.screenViews"] = inc(1)
            payload[f"screens.{ev.screenId}"] = inc(1)
        elif ev.eventType == "feature_used" and ev.featureId:
            payload["featureUses"] = inc(1)
            payload[f"hourly.{hr}.featureUses"] = inc(1)
            payload[f"features.{ev.featureId}"] = inc(1)
        return payload

    def ingest_events(self, events: List[AnalyticsEventInput], *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        db = self._db()
        events_col = db.collection(f"{self._prefix}_analytics_events")
        daily_col = db.collection(f"{self._prefix}_analytics_daily")
        installs_col = db.collection(f"{self._prefix}_analytics_installs")
        live_col = db.collection(f"{self._prefix}_analytics_live_sessions")

        accepted = 0
        duplicates = 0
        live_updated = 0

        for ev in events:
            effective_ts = _normalize_event_ts(ev.timestampMs, current_ms)
            if effective_ts is None:
                continue
            if self._is_event_id_seen_local(ev.eventId):
                duplicates += 1
                continue

            day = _day_key(effective_ts)
            expire_dt = datetime.fromtimestamp((effective_ts + RETENTION_WINDOW_MS) / 1000.0, tz=timezone.utc)
            ev_ref = events_col.document(ev.eventId)
            daily_ref = daily_col.document(day)
            inst_ref = installs_col.document(ev.installId)
            is_live_candidate = (
                not ev.isOfflineReplay
                and (current_ms - effective_ts) <= LIVE_SESSION_WINDOW_MS
                and ev.eventType in (
                    "app_session_started",
                    "app_session_heartbeat",
                    "screen_viewed",
                    "feature_used",
                    "app_session_ended",
                )
            )
            sess_ref = live_col.document(ev.sessionId) if is_live_candidate else None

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

                existing_inst = inst_snap.to_dict() if getattr(inst_snap, "exists", False) else {}
                prev_last_seen = int(existing_inst.get("lastSeenAtMs", 0) or 0)
                if not existing_inst or prev_last_seen <= effective_ts:
                    transaction.set(
                        inst_ref,
                        {
                            "installId": ev.installId,
                            "lastSeenAtMs": effective_ts,
                            "lastDay": day,
                            "versionLabel": _version_key(ev.versionName, ev.versionCode),
                            "versionName": ev.versionName,
                            "versionCode": ev.versionCode,
                            "expireAt": expire_dt,
                        },
                        merge=True,
                    )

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
            if did_live_update:
                live_updated += 1

        return {
            "acceptedCount": accepted,
            "skippedDuplicates": duplicates,
            "liveUpdated": live_updated,
        }

    def get_overview(self, range_key: AnalyticsRange = "7d", *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        now_dt = datetime.fromtimestamp(current_ms / 1000.0, tz=timezone.utc)
        db = self._db()
        daily_col = db.collection(f"{self._prefix}_analytics_daily")
        installs_col = db.collection(f"{self._prefix}_analytics_installs")
        live_col = db.collection(f"{self._prefix}_analytics_live_sessions")

        live_cutoff = current_ms - LIVE_SESSION_WINDOW_MS
        live_sessions = 0
        live_installs_set: set[str] = set()
        for snap in live_col.where("lastHeartbeatAtMs", ">=", live_cutoff).stream():
            doc = snap.to_dict() or {}
            if not doc.get("ended"):
                live_sessions += 1
                if doc.get("installId"):
                    live_installs_set.add(str(doc["installId"]))

        cutoff_30d = current_ms - (30 * 24 * 60 * 60 * 1000)
        cutoff_7d = current_ms - (7 * 24 * 60 * 60 * 1000)
        cutoff_24h = current_ms - (24 * 60 * 60 * 1000)
        range_cutoff = cutoff_24h if range_key == "24h" else (cutoff_7d if range_key == "7d" else cutoff_30d)

        dau_count = 0
        wau_count = 0
        mau_count = 0
        range_installs_count = 0
        version_totals: Dict[str, int] = {}

        for snap in installs_col.where("lastSeenAtMs", ">=", cutoff_30d).stream():
            doc = snap.to_dict() or {}
            last_seen = int(doc.get("lastSeenAtMs", 0) or 0)
            mau_count += 1
            if last_seen >= cutoff_7d:
                wau_count += 1
            if last_seen >= cutoff_24h:
                dau_count += 1
            if last_seen >= range_cutoff:
                range_installs_count += 1
                v_label = str(doc.get("versionLabel") or "").strip()
                if v_label:
                    version_totals[v_label] = version_totals.get(v_label, 0) + 1

        days_count = 1 if range_key == "24h" else (7 if range_key == "7d" else 30)
        target_days = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in reversed(range(days_count))
        ]
        docs_by_day: Dict[str, Dict[str, Any]] = {}
        refs = [daily_col.document(d) for d in target_days]
        for snap in db.get_all(refs):
            if snap.exists:
                docs_by_day[snap.id] = snap.to_dict() or {}

        total_events = 0
        total_sessions = 0
        total_screens = 0
        total_features = 0
        screen_totals: Dict[str, int] = {}
        feature_totals: Dict[str, int] = {}

        for day in target_days:
            b = docs_by_day.get(day)
            if not b:
                continue
            total_events += int(b.get("eventsCount", 0))
            total_sessions += int(b.get("sessionsStarted", 0))
            total_screens += int(b.get("screenViews", 0))
            total_features += int(b.get("featureUses", 0))
            for k, v in (b.get("screens") or {}).items():
                screen_totals[k] = screen_totals.get(k, 0) + int(v)
            for k, v in (b.get("features") or {}).items():
                feature_totals[k] = feature_totals.get(k, 0) + int(v)

        trend: List[Dict[str, Any]] = []
        if range_key == "24h":
            for offset in reversed(range(24)):
                dt = now_dt - timedelta(hours=offset)
                d_str = dt.strftime("%Y-%m-%d")
                h_str = dt.strftime("%H")
                hb = ((docs_by_day.get(d_str) or {}).get("hourly") or {}).get(h_str) or {}
                trend.append(
                    {
                        "bucketLabel": dt.strftime("%H:00"),
                        "timestampIso": dt.strftime("%Y-%m-%dT%H:00:00Z"),
                        "eventsCount": int(hb.get("eventsCount", 0)),
                        "sessionsStarted": int(hb.get("sessionsStarted", 0)),
                        "screenViews": int(hb.get("screenViews", 0)),
                        "featureUses": int(hb.get("featureUses", 0)),
                    }
                )
        else:
            for day in target_days:
                db_doc = docs_by_day.get(day) or {}
                trend.append(
                    {
                        "bucketLabel": day[5:],
                        "timestampIso": f"{day}T00:00:00Z",
                        "eventsCount": int(db_doc.get("eventsCount", 0)),
                        "sessionsStarted": int(db_doc.get("sessionsStarted", 0)),
                        "screenViews": int(db_doc.get("screenViews", 0)),
                        "featureUses": int(db_doc.get("featureUses", 0)),
                    }
                )

        return _format_overview_response(
            range_key=range_key,
            now_dt=now_dt,
            live_active_sessions=live_sessions,
            live_active_installs=len(live_installs_set),
            active_installs=range_installs_count,
            dau=dau_count,
            wau=wau_count,
            mau=mau_count,
            total_sessions=total_sessions,
            total_events=total_events,
            total_screen_views=total_screens,
            total_feature_uses=total_features,
            screen_totals=screen_totals,
            feature_totals=feature_totals,
            version_totals=version_totals,
            trend=trend,
        )


_repo_lock = threading.Lock()
_analytics_repository: Optional[AnalyticsRepositoryProtocol] = None


def set_analytics_repository_for_testing(repo: Optional[AnalyticsRepositoryProtocol]) -> None:
    global _analytics_repository
    with _repo_lock:
        _analytics_repository = repo


def get_analytics_repository() -> AnalyticsRepositoryProtocol:
    global _analytics_repository
    with _repo_lock:
        if _analytics_repository is not None:
            return _analytics_repository
        has_creds = bool(
            os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON", "").strip()
            or (
                os.environ.get("FIREBASE_PROJECT_ID", "").strip()
                and os.environ.get("FIREBASE_CLIENT_EMAIL", "").strip()
                and os.environ.get("FIREBASE_PRIVATE_KEY", "").strip()
            )
        )
        if has_creds and fb_firestore is not None:
            _analytics_repository = FirestoreAnalyticsRepository()
        else:
            _analytics_repository = InMemoryAnalyticsRepository()
        return _analytics_repository
