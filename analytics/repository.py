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
        self._seen_event_ids: deque[str] = deque(maxlen=5000)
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
                accepted += 1

                day = _day_key(ev.timestampMs)
                d_bucket = self._daily.setdefault(
                    day,
                    {
                        "eventsCount": 0,
                        "sessionsStarted": 0,
                        "screenViews": 0,
                        "featureUses": 0,
                        "screens": {},
                        "features": {},
                        "versions": {},
                        "installs": set(),
                    },
                )
                d_bucket["eventsCount"] += 1
                d_bucket["installs"].add(ev.installId)

                hour = _hour_key(ev.timestampMs)
                h_bucket = self._hourly.setdefault(
                    hour,
                    {"eventsCount": 0, "sessionsStarted": 0, "screenViews": 0, "featureUses": 0},
                )
                h_bucket["eventsCount"] += 1

                v_key = _version_key(ev.versionName, ev.versionCode)
                if ev.eventType in ("app_session_started", "application_version_seen"):
                    d_bucket["versions"][v_key] = d_bucket["versions"].get(v_key, 0) + 1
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

                # Live active session updates ONLY for real-time events inside recent active window
                if not ev.isOfflineReplay and (current_ms - ev.timestampMs) <= LIVE_SESSION_WINDOW_MS:
                    if ev.eventType in (
                        "app_session_started",
                        "app_session_heartbeat",
                        "screen_viewed",
                        "feature_used",
                    ):
                        live_updated += 1
                        self._live_sessions[ev.sessionId] = {
                            "sessionId": ev.sessionId,
                            "installId": ev.installId,
                            "versionName": ev.versionName,
                            "versionCode": ev.versionCode,
                            "lastHeartbeatAtMs": max(
                                ev.timestampMs,
                                int(self._live_sessions.get(ev.sessionId, {}).get("lastHeartbeatAtMs", 0)),
                            ),
                            "ended": False,
                        }
                    elif ev.eventType == "app_session_ended":
                        if ev.sessionId in self._live_sessions:
                            self._live_sessions[ev.sessionId]["ended"] = True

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
            live_sessions = sum(
                1
                for s in self._live_sessions.values()
                if not s.get("ended") and int(s.get("lastHeartbeatAtMs", 0)) >= live_cutoff
            )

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
            version_totals: Dict[str, int] = {}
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
                for k, v in b["versions"].items():
                    version_totals[k] = version_totals.get(k, 0) + v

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
            active_installs=len(installs_union),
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
    active_installs: int,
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
    total_ver_hits = sum(version_totals.values()) or 1
    version_distribution = [
        {
            "label": label,
            "count": cnt,
            "sharePercent": round((cnt / total_ver_hits) * 100.0, 1),
        }
        for label, cnt in sorted(version_totals.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
    ]
    return {
        "range": range_key,
        "generatedAt": now_dt.isoformat().replace("+00:00", "Z"),
        "liveWindowMinutes": LIVE_SESSION_WINDOW_MS // 60000,
        "kpis": {
            "liveActiveSessions": live_active_sessions,
            "activeInstalls": active_installs,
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
        self._seen_event_ids: deque[str] = deque(maxlen=5000)
        self._seen_set: set[str] = set()

    def _db(self) -> Any:
        app = get_firebase_app()
        database_id = os.environ.get("LATERBOX_FIRESTORE_DATABASE_ID", "").strip()
        if database_id:
            return fb_firestore.client(app=app, database_id=database_id)
        return fb_firestore.client(app=app)

    def _remember_event_id(self, event_id: str) -> bool:
        with self._dedupe_lock:
            if event_id in self._seen_set:
                return False
            if len(self._seen_event_ids) == self._seen_event_ids.maxlen:
                oldest = self._seen_event_ids.popleft()
                self._seen_set.discard(oldest)
            self._seen_event_ids.append(event_id)
            self._seen_set.add(event_id)
            return True

    def ingest_events(self, events: List[AnalyticsEventInput], *, now_ms: Optional[int] = None) -> Dict[str, Any]:
        current_ms = now_ms if now_ms is not None else _utc_now_ms()
        db = self._db()
        daily_col = db.collection(f"{self._prefix}_analytics_daily")
        live_col = db.collection(f"{self._prefix}_analytics_live_sessions")

        accepted = 0
        duplicates = 0
        live_updated = 0
        daily_updates: Dict[str, Dict[str, Any]] = {}

        for ev in events:
            if not self._remember_event_id(ev.eventId):
                duplicates += 1
                continue
            accepted += 1
            day = _day_key(ev.timestampMs)
            du = daily_updates.setdefault(
                day,
                {
                    "eventsCount": 0,
                    "sessionsStarted": 0,
                    "screenViews": 0,
                    "featureUses": 0,
                    "screens": {},
                    "features": {},
                    "versions": {},
                    "installs": set(),
                    "hourly": {},
                },
            )
            du["eventsCount"] += 1
            du["installs"].add(ev.installId)
            hr = datetime.fromtimestamp(ev.timestampMs / 1000.0, tz=timezone.utc).strftime("%H")
            hr_bucket = du["hourly"].setdefault(hr, {"eventsCount": 0, "sessionsStarted": 0, "screenViews": 0, "featureUses": 0})
            hr_bucket["eventsCount"] += 1

            v_key = _version_key(ev.versionName, ev.versionCode).replace(".", "_")
            if ev.eventType in ("app_session_started", "application_version_seen"):
                du["versions"][v_key] = du["versions"].get(v_key, 0) + 1
            if ev.eventType == "app_session_started":
                du["sessionsStarted"] += 1
                hr_bucket["sessionsStarted"] += 1
            elif ev.eventType == "screen_viewed" and ev.screenId:
                du["screenViews"] += 1
                hr_bucket["screenViews"] += 1
                du["screens"][ev.screenId] = du["screens"].get(ev.screenId, 0) + 1
            elif ev.eventType == "feature_used" and ev.featureId:
                du["featureUses"] += 1
                hr_bucket["featureUses"] += 1
                du["features"][ev.featureId] = du["features"].get(ev.featureId, 0) + 1

            if not ev.isOfflineReplay and (current_ms - ev.timestampMs) <= LIVE_SESSION_WINDOW_MS:
                if ev.eventType in ("app_session_started", "app_session_heartbeat", "screen_viewed", "feature_used"):
                    live_updated += 1
                    live_col.document(ev.sessionId).set(
                        {
                            "sessionId": ev.sessionId,
                            "installId": ev.installId,
                            "versionName": ev.versionName,
                            "versionCode": ev.versionCode,
                            "lastHeartbeatAtMs": ev.timestampMs,
                            "ended": False,
                        },
                        merge=True,
                    )
                elif ev.eventType == "app_session_ended":
                    live_col.document(ev.sessionId).set({"ended": True}, merge=True)

        for day, du in daily_updates.items():
            update_payload: Dict[str, Any] = {
                "day": day,
                "eventsCount": fb_firestore.Increment(du["eventsCount"]),
                "sessionsStarted": fb_firestore.Increment(du["sessionsStarted"]),
                "screenViews": fb_firestore.Increment(du["screenViews"]),
                "featureUses": fb_firestore.Increment(du["featureUses"]),
                "installCountApprox": fb_firestore.Increment(len(du["installs"])),
            }
            for k, v in du["screens"].items():
                update_payload[f"screens.{k}"] = fb_firestore.Increment(v)
            for k, v in du["features"].items():
                update_payload[f"features.{k}"] = fb_firestore.Increment(v)
            for k, v in du["versions"].items():
                update_payload[f"versions.{k}"] = fb_firestore.Increment(v)
            for hr, hb in du["hourly"].items():
                for fld, cnt in hb.items():
                    if cnt:
                        update_payload[f"hourly.{hr}.{fld}"] = fb_firestore.Increment(cnt)
            daily_col.document(day).set(update_payload, merge=True)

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
        live_col = db.collection(f"{self._prefix}_analytics_live_sessions")

        live_cutoff = current_ms - LIVE_SESSION_WINDOW_MS
        live_sessions = 0
        for snap in live_col.where("lastHeartbeatAtMs", ">=", live_cutoff).stream():
            doc = snap.to_dict() or {}
            if not doc.get("ended"):
                live_sessions += 1

        days_count = 1 if range_key == "24h" else (7 if range_key == "7d" else 30)
        target_days = [
            (now_dt - timedelta(days=offset)).strftime("%Y-%m-%d")
            for offset in reversed(range(days_count))
        ]
        # Fetch daily docs efficiently
        docs_by_day: Dict[str, Dict[str, Any]] = {}
        refs = [daily_col.document(d) for d in target_days]
        for snap in db.get_all(refs):
            if snap.exists:
                docs_by_day[snap.id] = snap.to_dict() or {}

        total_events = 0
        total_sessions = 0
        total_screens = 0
        total_features = 0
        total_installs_approx = 0
        screen_totals: Dict[str, int] = {}
        feature_totals: Dict[str, int] = {}
        version_totals: Dict[str, int] = {}

        for day in target_days:
            b = docs_by_day.get(day)
            if not b:
                continue
            total_events += int(b.get("eventsCount", 0))
            total_sessions += int(b.get("sessionsStarted", 0))
            total_screens += int(b.get("screenViews", 0))
            total_features += int(b.get("featureUses", 0))
            total_installs_approx += int(b.get("installCountApprox", 0))
            for k, v in (b.get("screens") or {}).items():
                screen_totals[k] = screen_totals.get(k, 0) + int(v)
            for k, v in (b.get("features") or {}).items():
                feature_totals[k] = feature_totals.get(k, 0) + int(v)
            for k, v in (b.get("versions") or {}).items():
                label = k.replace("_", ".")
                version_totals[label] = version_totals.get(label, 0) + int(v)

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
            active_installs=total_installs_approx,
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
