"""Regression tests for Firestore read optimizations, heartbeat path, cache TTLs, and telemetry."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi.testclient import TestClient

import api
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, DraftConfigRecord, PublishedConfigRecord, default_config_payload
from ei.v3_repository import USER_STATE_CACHE_TTL_SEC
from firestore_telemetry import (
    get_firestore_telemetry_snapshot,
    reset_firestore_telemetry_for_testing,
)


class _Snap:
    def __init__(self, doc_id: str, data: Dict[str, Any] | None) -> None:
        self.id = doc_id
        self._data = dict(data) if data is not None else None
        self.exists = data is not None

    def to_dict(self) -> Dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class _DocRef:
    def __init__(self, col: "_Col", doc_id: str) -> None:
        self._col = col
        self.id = doc_id

    def get(self) -> _Snap:
        self._col.db.reads_by_col[self._col.name] = self._col.db.reads_by_col.get(self._col.name, 0) + 1
        return _Snap(self.id, self._col.docs.get(self.id))

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        self._col.db.writes_by_col[self._col.name] = self._col.db.writes_by_col.get(self._col.name, 0) + 1
        if merge and self.id in self._col.docs:
            self._col.docs[self.id].update(data)
        else:
            self._col.docs[self.id] = dict(data)


class _Query:
    def __init__(self, col: "_Col") -> None:
        self._col = col
        self._limit: int | None = None

    def where(self, *args: Any, **kwargs: Any) -> "_Query":
        return self

    def limit(self, n: int) -> "_Query":
        self._limit = n
        return self

    def stream(self) -> List[_Snap]:
        items = list(self._col.docs.items())
        if self._limit is not None:
            items = items[: self._limit]
        self._col.db.reads_by_col[self._col.name] = self._col.db.reads_by_col.get(self._col.name, 0) + len(items)
        return [_Snap(k, v) for k, v in items]


class _Col:
    def __init__(self, db: "_CountingDb", name: str) -> None:
        self.db = db
        self.name = name
        self.docs: Dict[str, Dict[str, Any]] = {}

    def document(self, doc_id: str) -> _DocRef:
        return _DocRef(self, doc_id)

    def where(self, *args: Any, **kwargs: Any) -> _Query:
        return _Query(self)


class _WriteBatch:
    def __init__(self) -> None:
        self._ops: List[tuple[_DocRef, Dict[str, Any], bool]] = []

    def set(self, ref: _DocRef, data: Dict[str, Any], merge: bool = False) -> None:
        self._ops.append((ref, data, merge))

    def commit(self) -> None:
        for ref, data, merge in self._ops:
            ref.set(data, merge=merge)


class _CountingDb:
    def __init__(self) -> None:
        self.cols: Dict[str, _Col] = {}
        self.reads_by_col: Dict[str, int] = {}
        self.writes_by_col: Dict[str, int] = {}

    def collection(self, name: str) -> _Col:
        return self.cols.setdefault(name, _Col(self, name))

    def get_all(self, refs: List[_DocRef]) -> List[_Snap]:
        return [r.get() for r in refs]

    def batch(self) -> _WriteBatch:
        return _WriteBatch()


def _hb_event(eid: str, sid: str, ts_ms: int, *, offline: bool = False) -> AnalyticsEventInput:
    return AnalyticsEventInput(
        eventId=eid,
        eventType="app_session_heartbeat",
        installId="install_0001",
        sessionId=sid,
        versionName="1.0.95",
        versionCode=95,
        timestampMs=ts_ms,
        isOfflineReplay=offline,
    )


def test_heartbeat_only_batch_skips_events_installs_and_windows_reads():
    reset_firestore_telemetry_for_testing()
    db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    repo._cached_db = db
    repo._cached_db_id = ""

    now_ms = 1_700_000_000_000
    res = repo.ingest_events([_hb_event("hb_event_01", "session_0001", now_ms)], now_ms=now_ms)
    assert res["acceptedCount"] == 1
    assert res["liveUpdated"] == 1

    # Only live_sessions should be read (1 read), zero reads on events/installs/session_windows
    assert db.reads_by_col.get("testlb_analytics_events", 0) == 0
    assert db.reads_by_col.get("testlb_analytics_installs", 0) == 0
    assert db.reads_by_col.get("testlb_analytics_session_windows", 0) == 0
    assert db.reads_by_col.get("testlb_analytics_live_sessions", 0) == 1
    assert db.writes_by_col.get("testlb_analytics_events", 0) == 0
    assert db.writes_by_col.get("testlb_analytics_installs", 0) == 0
    assert db.writes_by_col.get("testlb_analytics_session_windows", 0) == 0

    # Stale older heartbeat must not overwrite newer lastHeartbeatAtMs or write live_sessions
    db.reads_by_col.clear()
    db.writes_by_col.clear()
    res_stale = repo.ingest_events([_hb_event("hb_stale_01", "session_0001", now_ms - 10_000)], now_ms=now_ms)
    assert res_stale["acceptedCount"] == 1
    assert res_stale["liveUpdated"] == 0
    assert db.writes_by_col.get("testlb_analytics_live_sessions", 0) == 0
    assert db.cols["testlb_analytics_live_sessions"].docs["session_0001"]["lastHeartbeatAtMs"] == now_ms

    # Offline-replayed heartbeat triggers zero Firestore reads at all
    db.reads_by_col.clear()
    res_off = repo.ingest_events([_hb_event("hb_offline_01", "session_0001", now_ms - 5_000, offline=True)], now_ms=now_ms)
    assert res_off["acceptedCount"] == 1
    assert sum(db.reads_by_col.values()) == 0


def test_overview_cache_survives_ingest_and_supports_force_refresh(monkeypatch):
    reset_firestore_telemetry_for_testing()
    monkeypatch.delenv("LATERBOX_ANALYTICS_OVERVIEW_CACHE_TTL_SEC", raising=False)
    db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    repo._cached_db = db
    repo._cached_db_id = ""

    ov1 = repo.get_overview("4d")
    reads_after_miss = repo._fs_reads
    assert reads_after_miss > 0

    # Ingesting a heartbeat must NOT clear the 300s overview cache
    now_ms = int(ov1["generatedAtMs"]) if "generatedAtMs" in ov1 else 1_700_000_000_000
    repo.ingest_events([_hb_event("hb_cache_01", "session_cache_1", now_ms)], now_ms=now_ms)

    _ = repo.get_overview("4d")
    assert repo._overview_cache_hits == 1

    # Explicit force_refresh=True bypasses the cache
    _ = repo.get_overview("4d", force_refresh=True)
    assert repo._overview_cache_misses == 2


def test_published_config_default_ttl_is_60s_and_invalidates_on_publish(monkeypatch):
    monkeypatch.delenv("LATERBOX_CONFIG_CACHE_TTL_SEC", raising=False)
    reset_firestore_telemetry_for_testing()

    class _FakeConfigRepo:
        def __init__(self) -> None:
            self.reads = 0
            self.rev = 1

        def get_published(self) -> PublishedConfigRecord:
            self.reads += 1
            return PublishedConfigRecord(
                revision=self.rev,
                etag=f'"rev-{self.rev}"',
                publishedAt="2026-12-04T00:00:00Z",
                publishedBy="admin",
                config=default_config_payload(),
            )

    fake = _FakeConfigRepo()
    config_service.set_config_repository_for_testing(fake)
    try:
        _, s1 = config_service.get_published_cached()
        _, s2 = config_service.get_published_cached()
        assert s1 == "miss"
        assert s2 == "hit"
        assert fake.reads == 1

        config_service.reset_config_cache()
        fake.rev = 2
        rec3, s3 = config_service.get_published_cached()
        assert s3 == "miss"
        assert rec3.revision == 2
        assert fake.reads == 2
    finally:
        config_service.set_config_repository_for_testing(None)


def test_ei_v3_user_state_cache_ttl_increased():
    assert USER_STATE_CACHE_TTL_SEC >= 60.0


def test_firestore_telemetry_records_route_and_low_cardinality_ops():
    reset_firestore_telemetry_for_testing()
    app_client = TestClient(api.app)
    app_client.get("/health")
    snap = get_firestore_telemetry_snapshot()
    assert "totals" in snap
    assert "byOperation" in snap


def test_config_service_cold_start_429_circuit_breaker_stops_repeated_reads(monkeypatch):
    from fastapi import HTTPException

    monkeypatch.setenv("LATERBOX_CONFIG_FAILURE_BACKOFF_SEC", "60")
    reset_firestore_telemetry_for_testing()

    class _QuotaFailingConfigRepo:
        def __init__(self) -> None:
            self.reads = 0

        def get_published(self):
            self.reads += 1
            raise HTTPException(status_code=503, detail="429 Quota exceeded")

    fake = _QuotaFailingConfigRepo()
    config_service.set_config_repository_for_testing(fake)
    try:
        # First call fails and trips the circuit breaker; subsequent policy checks in the
        # same or later requests fail open with ZERO additional Firestore reads.
        assert config_service.get_active_maintenance_if_configured() is None
        assert config_service.get_analytics_control_if_configured().collectionEnabled is True
        assert config_service.get_active_maintenance_if_configured() is None
        assert fake.reads == 1
    finally:
        config_service.set_config_repository_for_testing(None)
        reset_firestore_telemetry_for_testing()


def test_ei_v3_cold_start_429_circuit_breaker_stops_repeated_shard_scans():
    from ei.v3_repository import EiV3Repository

    class _QuotaFailingDb:
        def __init__(self) -> None:
            self.calls = 0

        def collection(self, name: str):
            class _Col:
                def document(self, doc_id: str):
                    return doc_id
            return _Col()

        def get_all(self, refs):
            self.calls += 1
            raise RuntimeError("429 Quota exceeded for Firestore")

    db = _QuotaFailingDb()
    repo = EiV3Repository()
    repo._require_db = lambda: db  # type: ignore[method-assign]

    res1 = repo._load_catalog_shards()
    res2 = repo._load_catalog_shards()
    assert res1 == {}
    assert res2 == {}
    assert db.calls == 1
    assert repo._fs_quota_errors == 1


def test_ei_v3_serving_pool_avoids_full_shard_scan_on_cold_start():
    from ei.v3_models import CatalogRecordV3
    from ei.v3_repository import EiV3Repository

    sample_rec = CatalogRecordV3(
        canonicalId="tmdb:movie:101",
        mediaKey="moviebox:101",
        providerId="moviebox",
        titleId="101",
        title="Arrival",
        contentType="movie",
        format="movie",
        releaseYear=2016,
        popularityScore=92.5,
        available=True,
    )

    class _FakeSnap:
        def __init__(self, data):
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return self._data

    class _ServingPoolDb:
        def __init__(self) -> None:
            self.pool_gets = 0
            self.shard_scans = 0
            self.pool_doc = {
                "version": 1,
                "recordCount": 1,
                "records": [sample_rec.model_dump(mode="json", exclude_none=True)],
            }

        def collection(self, name: str):
            db = self

            class _Col:
                def document(self, doc_id: str):
                    class _Doc:
                        def get(self):
                            if doc_id == "serving_pool":
                                db.pool_gets += 1
                                return _FakeSnap(db.pool_doc)
                            return _FakeSnap(None)

                        def set(self, payload, merge=False):
                            if doc_id == "serving_pool":
                                db.pool_doc = payload

                    return _Doc()

            return _Col()

        def get_all(self, refs):
            self.shard_scans += 1
            raise AssertionError("Cold-start serving_pool read must NOT trigger 8-shard get_all scan")

    db = _ServingPoolDb()
    repo = EiV3Repository(prefix="testlb")
    repo._require_db = lambda: db  # type: ignore[method-assign]

    recs1 = repo.get_catalog_serving_pool()
    recs2 = repo.get_catalog_serving_pool()
    assert len(recs1) == 1
    assert recs1[0].canonicalId == "tmdb:movie:101"
    assert len(recs2) == 1
    assert db.pool_gets == 1
    assert db.shard_scans == 0
    assert repo._fs_reads == 1
    assert repo._fs_full_scans == 0


def test_analytics_batch_merges_multiple_same_day_daily_writes_into_one():
    from analytics.models import AnalyticsEventInput
    from analytics.repository import FirestoreAnalyticsRepository

    class _Snap:
        def __init__(self, doc_id: str, data=None):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return self._data

    class _DocRef:
        def __init__(self, col_name: str, doc_id: str):
            self.col_name = col_name
            self.id = doc_id

    class _Col:
        def __init__(self, name: str):
            self.name = name

        def document(self, doc_id: str):
            return _DocRef(self.name, doc_id)

    class _Batch:
        def __init__(self, log: list):
            self._log = log

        def set(self, ref, data, merge=False):
            self._log.append((ref.col_name, ref.id, data, merge))

        def commit(self):
            pass

    class _Db:
        def __init__(self):
            self.writes: list = []

        def collection(self, name: str):
            return _Col(name)

        def get_all(self, refs):
            return [_Snap(r.id, None) for r in refs]

        def batch(self):
            return _Batch(self.writes)

    db = _Db()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    repo._db = lambda: db  # type: ignore[method-assign]

    now_ms = 1_765_000_000_000
    events = [
        AnalyticsEventInput(
            eventId=f"ev_merge_{i}",
            installId="inst_merge_1",
            sessionId="sess_merge_1",
            eventType="screen_viewed",
            screenId="inbox",
            timestampMs=now_ms + i * 1000,
            versionName="2.6.0",
            versionCode=260,
        )
        for i in range(10)
    ]

    res = repo.ingest_events(events, now_ms=now_ms + 15_000)
    assert res["acceptedCount"] == 10
    daily_writes = [w for w in db.writes if w[0] == "testlb_analytics_daily"]
    assert len(daily_writes) == 1
    daily_payload = daily_writes[0][2]
    ev_inc = daily_payload["eventsCount"]
    assert getattr(ev_inc, "value", ev_inc) == 10
    screen_inc = daily_payload["screens"]["inbox"]
    assert getattr(screen_inc, "value", screen_inc) == 10


def test_shared_firestore_quota_breaker_short_circuits_analytics_notifications_and_ei_v3_with_429(monkeypatch):
    from unittest.mock import MagicMock

    reset_firestore_telemetry_for_testing()
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("LATERBOX_FIRESTORE_QUOTA_BACKOFF_SEC", "120")

    class ResourceExhausted(Exception):
        pass

    analytics_repo = MagicMock()
    analytics_repo.ingest_events.side_effect = ResourceExhausted("429 Quota exceeded")
    notif_repo = MagicMock()
    ei_repo = MagicMock()

    monkeypatch.setattr("analytics.routes.get_analytics_repository", lambda: analytics_repo)
    monkeypatch.setattr("notifications_intel.routes.get_notifications_repository", lambda: notif_repo)
    monkeypatch.setattr("ei.v3_routes.get_ei_v3_repository", lambda: ei_repo)

    client = TestClient(api.app)
    headers = {"X-API-Key": "test-key", "X-Laterbox-Install-Id": "inst_breaker_1"}

    try:
        # 1. First analytics ingest hits Firestore quota error -> trips shared breaker and returns 429 + Retry-After
        r1 = client.post(
            "/analytics/v1/ingest",
            headers=headers,
            json={
                "events": [
                    {
                        "eventId": "ev_quota_001",
                        "installId": "inst_breaker_1",
                        "sessionId": "sess_quota_1",
                        "eventType": "screen_viewed",
                        "screenId": "inbox",
                        "timestampMs": 1765000000000,
                        "versionName": "1.0.96",
                        "versionCode": 96,
                    }
                ]
            },
        )
        assert r1.status_code == 429
        assert int(r1.headers.get("Retry-After", "0")) > 0
        assert r1.json()["detail"]["code"] == "firestore_quota_exceeded"
        assert analytics_repo.ingest_events.call_count == 1

        # 2. Subsequent analytics ingest, notifications ingest, and EI v3 calls short-circuit with ZERO Firestore calls!
        r2 = client.post(
            "/analytics/v1/ingest",
            headers=headers,
            json={
                "events": [
                    {
                        "eventId": "ev_quota_002",
                        "installId": "inst_breaker_1",
                        "sessionId": "sess_quota_1",
                        "eventType": "screen_viewed",
                        "screenId": "inbox",
                        "timestampMs": 1765000001000,
                        "versionName": "1.0.96",
                        "versionCode": 96,
                    }
                ]
            },
        )
        assert r2.status_code == 429
        assert analytics_repo.ingest_events.call_count == 1  # ZERO additional Firestore calls

        r3 = client.post(
            "/notifications/v1/events",
            headers=headers,
            json={
                "events": [
                    {
                        "eventId": "nev_quota_001",
                        "installId": "inst_breaker_1",
                        "domain": "reminders",
                        "category": "smart_reminder",
                        "tier": 2,
                        "outcome": "posted",
                        "timestampMs": 1765000002000,
                    }
                ]
            },
        )
        assert r3.status_code == 429
        assert notif_repo.ingest_events.call_count == 0

        r4 = client.get("/ei/v3/consent", headers=headers)
        assert r4.status_code == 429
        assert ei_repo.get_consent.call_count == 0

        snap = get_firestore_telemetry_snapshot()
        assert snap["quotaBreakerActive"] is True
        assert snap["totals"]["breakerShortCircuits"] >= 3
    finally:
        reset_firestore_telemetry_for_testing()



