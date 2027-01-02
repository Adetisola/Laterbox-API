"""Regression tests for Firestore quota remediation across EI v3, Analytics, and Notifications."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import api
from analytics.repository import FirestoreAnalyticsRepository
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_catalog, v3_ingestion
from ei.v3_models import CatalogRecordV3, ProviderPresenceV3
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from notifications_intel.repository import FirestoreNotificationsRepository
from tests.test_support import (
    InMemoryFirestoreDb,
    NonTransactionalFirestore,
    make_analytics_event,
    make_test_client,
)

pytestmark = pytest.mark.usefixtures("passive_index_enabled")


def test_ei_v3_cold_resolve_and_stream_outcome_avoid_subcollection_streams():
    db = InMemoryFirestoreDb()
    repo = EiV3Repository(prefix="testlb", db_override=NonTransactionalFirestore(db))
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
    for path, col in db.cols.items():
        if len(path) > 1 and path[0] == "testlb_ei_v3_catalog":
            col.stream_calls = 0

    # Cold lookup by provider key and stream outcome must NOT call sub_col.stream()
    resolved = repo.resolve_catalog_record("moviebox:matrix1")
    assert resolved is not None
    assert resolved.canonicalId == "imdb:tt0133093"

    updated = repo.record_provider_stream_outcome("moviebox", "matrix1", playable=True)
    assert updated is not None
    assert updated.providers["moviebox"].streamStatus == "PLAYABLE"

    stats = repo.get_catalog_index_stats()
    assert stats.totalRecords == 1

    assert db.subcollection_stream_calls("testlb_ei_v3_catalog") == 0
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
    import time as _time

    db = InMemoryFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    now_ms = int(_time.time() * 1000)
    events = [
        make_analytics_event(
            f"event-id-{i:04d}",
            "app_session_started" if i == 0 else "screen_viewed",
            ts_ms=now_ms - 5000 + i * 1000,
            install_id="install-id-1",
            session_id="session-id-1",
            screen_id=None if i == 0 else "inbox",
            version_name="1.0.94",
            version_code=230,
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

    # Overview applies .limit() to every executed live/installs/windows query (never unbounded or discarded)
    overview = repo.get_overview(range_key="4d")
    assert overview["kpis"]["totalEvents"] == 4
    assert db.limits_by_col.get("testlb_analytics_installs") == [2000]
    assert db.limits_by_col.get("testlb_analytics_live_sessions") == [500]
    assert db.limits_by_col.get("testlb_analytics_session_windows") == [2000]

    # Verify a discarded .limit() query followed by an unbounded .stream() is accurately tracked as [None]
    discarded_col = db.collection("testlb_discard_probe")
    _ = discarded_col.limit(10)
    discarded_col.stream()
    assert db.limits_by_col.get("testlb_discard_probe") == [None]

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
        resp = make_test_client(api.app).get("/config/v1/admin/notifications/overview")
        assert resp.status_code == 503
        assert resp.json()["detail"]["code"] == "firestore_quota_exceeded"
    finally:
        api.app.dependency_overrides.clear()
        from firestore_telemetry import reset_firestore_quota_breaker

        reset_firestore_quota_breaker()
