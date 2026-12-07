"""Regression tests for Firestore quota remediation across EI v3, Analytics, and Notifications."""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

import api
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_catalog, v3_ingestion
from ei.v3_models import CatalogRecordV3, CatalogShardV3, ProviderPresenceV3
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from notifications_intel.repository import FirestoreNotificationsRepository


class _FakeSnap:
    def __init__(self, doc_id: str, data: Dict[str, Any] | None) -> None:
        self.id = doc_id
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> Dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class _CountingSubCollection:
    def __init__(self, docs: Dict[str, Dict[str, Any]]) -> None:
        self._docs = docs
        self.stream_calls = 0

    def document(self, doc_id: str) -> "_CountingDocRef":
        return _CountingDocRef(self._docs, doc_id)

    def stream(self) -> List[_FakeSnap]:
        self.stream_calls += 1
        return [_FakeSnap(k, v) for k, v in self._docs.items()]


class _CountingDocRef:
    def __init__(self, store: Dict[str, Dict[str, Any]], doc_id: str, subcols: Dict[str, _CountingSubCollection] | None = None) -> None:
        self._store = store
        self.id = doc_id
        self._subcols = subcols if subcols is not None else {}

    def get(self) -> _FakeSnap:
        return _FakeSnap(self.id, self._store.get(self.id))

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        if merge and self.id in self._store:
            self._store[self.id].update(data)
        else:
            self._store[self.id] = dict(data)

    def collection(self, name: str) -> _CountingSubCollection:
        return self._subcols.setdefault(name, _CountingSubCollection({}))


class _FakeCatalogCollection:
    def __init__(self) -> None:
        self.docs: Dict[str, Dict[str, Any]] = {}
        self.subcols: Dict[str, Dict[str, _CountingSubCollection]] = {}

    def document(self, doc_id: str) -> _CountingDocRef:
        return _CountingDocRef(self.docs, doc_id, self.subcols.setdefault(doc_id, {}))


class _FakeCatalogDb:
    def __init__(self) -> None:
        self.cols: Dict[str, _FakeCatalogCollection] = {}

    def collection(self, name: str) -> _FakeCatalogCollection:
        return self.cols.setdefault(name, _FakeCatalogCollection())

    def get_all(self, refs: List[_CountingDocRef]) -> List[_FakeSnap]:
        return [r.get() for r in refs]


def test_ei_v3_cold_resolve_and_stream_outcome_avoid_subcollection_streams():
    db = _FakeCatalogDb()
    repo = EiV3Repository(prefix="testlb", db_override=db)
    rec = CatalogRecordV3(
        canonicalId="imdb:tt0133093",
        mediaKey="moviebox:matrix1",
        providerId="moviebox",
        titleId="matrix1",
        imdbId="tt0133093",
        title="The Matrix",
        contentType="movie",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="matrix1",
                mediaKey="moviebox:matrix1",
            )
        },
    )
    assert repo.upsert_catalog_records([rec]) == 1

    # Simulate a cold Vercel serverless instance (clear all in-memory caches)
    repo.invalidate_catalog_cache()
    repo._fs_full_scans = 0
    cat_col = db.collection("testlb_ei_v3_catalog")
    for subs in cat_col.subcols.values():
        for sc in subs.values():
            sc.stream_calls = 0

    # Cold lookup by provider key and stream outcome must NOT call sub_col.stream()
    resolved = repo.resolve_catalog_record("moviebox:matrix1")
    assert resolved is not None
    assert resolved.canonicalId == "imdb:tt0133093"

    updated = repo.record_provider_stream_outcome("moviebox", "matrix1", playable=True)
    assert updated is not None
    assert updated.providers["moviebox"].streamStatus == "PLAYABLE"

    stats = repo.get_catalog_index_stats()
    assert stats.totalRecords == 1

    total_stream_calls = sum(
        sc.stream_calls for subs in cat_col.subcols.values() for sc in subs.values()
    )
    assert total_stream_calls == 0
    op_stats = repo.get_operational_stats()
    assert op_stats["firestoreFullScans"] == 0


def test_ei_v3_passive_index_and_stream_outcome_cooldown_debounce():
    reset_ei_v3_repository_for_testing()
    payload = {
        "items": [
            {
                "subjectId": "sub_42",
                "title": "Inception",
                "subjectType": 1,
                "releaseDate": "2010-07-16",
            }
        ]
    }
    first = v3_catalog.index_upstream_payload_safely(payload)
    second = v3_catalog.index_upstream_payload_safely(payload)
    assert first == 1
    assert second == 0
    assert v3_catalog.get_passive_index_stats()["skippedCount"] >= 1

    v3_ingestion.observe_stream_outcome_safely("sub_42", playable=True)
    v3_ingestion.observe_stream_outcome_safely("sub_42", playable=True)
    assert v3_ingestion.get_stream_outcome_stats()["skippedCount"] >= 1


def test_analytics_batch_ingest_and_bounded_overview_and_quota_fallback(monkeypatch):
    class _BoundQuery:
        def __init__(self, docs: Dict[str, Dict[str, Any]]) -> None:
            self._docs = docs
            self.limit_applied: int | None = None

        def where(self, *args: Any, **kwargs: Any) -> "_BoundQuery":
            return self

        def limit(self, n: int) -> "_BoundQuery":
            self.limit_applied = n
            return self

        def stream(self) -> List[_FakeSnap]:
            items = list(self._docs.items())
            if self.limit_applied is not None:
                items = items[: self.limit_applied]
            return [_FakeSnap(k, v) for k, v in items]

    class _Batch:
        def __init__(self) -> None:
            self.ops: List[tuple[_CountingDocRef, Dict[str, Any], bool]] = []

        def set(self, ref: _CountingDocRef, data: Dict[str, Any], merge: bool = False) -> None:
            self.ops.append((ref, data, merge))

        @staticmethod
        def _apply_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
            out = dict(dst)
            for k, v in src.items():
                if hasattr(v, "value") and type(v).__name__ == "Increment":
                    out[k] = int(out.get(k, 0) or 0) + int(v.value)
                elif isinstance(v, dict) and isinstance(out.get(k), dict):
                    out[k] = _Batch._apply_merge(out[k], v)
                elif isinstance(v, dict):
                    out[k] = _Batch._apply_merge({}, v)
                else:
                    out[k] = v
            return out

        def commit(self) -> None:
            for ref, data, merge in self.ops:
                if merge:
                    ref._store[ref.id] = self._apply_merge(ref._store.get(ref.id, {}), data)
                else:
                    ref._store[ref.id] = self._apply_merge({}, data)

    class _BatchCol(_BoundQuery):
        def __init__(self) -> None:
            super().__init__({})

        def document(self, doc_id: str) -> _CountingDocRef:
            return _CountingDocRef(self._docs, doc_id)

    class _BatchDb:
        def __init__(self) -> None:
            self.cols: Dict[str, _BatchCol] = {}
            self.batches_committed = 0

        def collection(self, name: str) -> _BatchCol:
            return self.cols.setdefault(name, _BatchCol())

        def get_all(self, refs: List[_CountingDocRef]) -> List[_FakeSnap]:
            return [r.get() for r in refs]

        def batch(self) -> _Batch:
            self.batches_committed += 1
            return _Batch()

    db = _BatchDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    import time as _time
    now_ms = int(_time.time() * 1000)
    events = [
        AnalyticsEventInput(
            eventId=f"event-id-{i:04d}",
            installId="install-id-1",
            sessionId="session-id-1",
            eventType="app_session_started" if i == 0 else "screen_viewed",
            screenId=None if i == 0 else "inbox",
            timestampMs=now_ms - 5000 + i * 1000,
            versionName="1.0.94",
            versionCode=230,
        )
        for i in range(4)
    ]
    res = repo.ingest_events(events, now_ms=now_ms)
    assert res["acceptedCount"] == 4
    assert db.batches_committed == 1
    assert repo.get_operational_stats()["firestoreBatches"] == 1

    # Duplicate batch is rejected via batch get_all
    res_dup = repo.ingest_events(events, now_ms=now_ms)
    assert res_dup["acceptedCount"] == 0
    assert res_dup["skippedDuplicates"] == 4

    # Overview applies .limit() to live/installs/windows queries
    overview = repo.get_overview(range_key="4d")
    assert overview["kpis"]["totalEvents"] == 4
    assert db.collection("testlb_analytics_installs").limit_applied == 2000
    assert db.collection("testlb_analytics_live_sessions").limit_applied == 500
    assert db.collection("testlb_analytics_session_windows").limit_applied == 2000

    # Quota exhaustion returns stale overview instead of crashing
    class ResourceExhausted(Exception):
        pass

    repo._overview_cache.clear()
    monkeypatch.setattr(repo, "_db", lambda: (_ for _ in ()).throw(ResourceExhausted("Quota exceeded")))
    stale = repo.get_overview(range_key="4d")
    assert stale.get("stale") is True
    assert stale.get("quotaDegraded") is True


def test_notifications_repo_uses_configured_database_id_and_routes_surface_503(monkeypatch):
    fake_fb = MagicMock()
    monkeypatch.setenv("LATERBOX_FIRESTORE_DATABASE_ID", "ai-studio-test-db")
    monkeypatch.setattr("notifications_intel.repository._get_fb_firestore", lambda: fake_fb)
    monkeypatch.setattr("notifications_intel.repository.get_firebase_app", lambda: "fake-app")

    repo = FirestoreNotificationsRepository()
    repo._get_client()
    fake_fb.client.assert_called_once_with(app="fake-app", database_id="ai-studio-test-db")

    class ResourceExhausted(Exception):
        pass

    failing_repo = MagicMock()
    failing_repo.get_overview.side_effect = ResourceExhausted("Quota exceeded")
    monkeypatch.setattr("notifications_intel.routes.get_notifications_repository", lambda: failing_repo)
    api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
        uid="admin-1", email="admin@laterbox.xyz", claims={"admin": True}
    )
    try:
        resp = TestClient(api.app).get("/config/v1/admin/notifications/overview")
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "firestore_quota_exceeded"
    finally:
        api.app.dependency_overrides.clear()
        from firestore_telemetry import reset_firestore_quota_breaker

        reset_firestore_quota_breaker()


def test_passive_catalog_index_disabled_by_default_on_vercel_serverless(monkeypatch):
    from ei import v3_catalog

    v3_catalog.reset_passive_index_cooldown_for_testing()
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", raising=False)
    monkeypatch.delenv("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", raising=False)

    called = {"count": 0}

    class _BoomRepo:
        def upsert_catalog_records(self, records):
            called["count"] += 1
            return len(records)

    monkeypatch.setattr(v3_catalog, "get_ei_v3_repository", lambda: _BoomRepo())
    payload = {"items": [{"subjectId": "mb_999", "title": "Cold Start Test", "subjectType": 1}]}
    assert v3_catalog.index_upstream_payload_safely(payload) == 0
    assert called["count"] == 0

    # Explicit opt-in re-enables it
    monkeypatch.setenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", "1")
    assert v3_catalog.index_upstream_payload_safely(payload) == 1
    assert called["count"] == 1


def test_upsert_catalog_records_skips_write_on_volatile_last_verified_churn():
    from ei.v3_models import CatalogRecordV3, ProviderPresenceV3
    from ei.v3_repository import EiV3Repository

    repo = EiV3Repository()
    base = CatalogRecordV3(
        canonicalId="moviebox:mb_1234",
        mediaKey="moviebox:mb_1234",
        providerId="moviebox",
        titleId="mb_1234",
        title="Stable Title",
        contentType="movie",
        format="movie",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="mb_1234",
                mediaKey="moviebox:mb_1234",
                lastVerifiedAtMs=1_700_000_000_000,
            )
        },
    )
    assert repo.upsert_catalog_records([base]) == 1

    # Re-upserting the exact same title with only a newer lastVerifiedAtMs (<24h) must be a no-op (0 writes)
    same_with_newer_ts = base.model_copy(deep=True)
    same_with_newer_ts.providers["moviebox"].lastVerifiedAtMs = 1_700_000_060_000
    assert repo.upsert_catalog_records([same_with_newer_ts]) == 0

