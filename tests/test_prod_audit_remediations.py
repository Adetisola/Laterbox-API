"""Regression tests for production API error-rate and Notification Intelligence audit fixes."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
import firestore_telemetry
import metadata_enrichment
import security
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
from ei import routes as ei_v2_routes
from ei import v3_routes
from ei.repository import EiPersistenceError
from ei.v3_models import (
    MAX_PROCESSED_EVENT_IDS,
    EiV3Event,
    UserUnderstandingProfileV3,
)
from ei.v3_repository import EiV3Repository
from ei.v3_understanding import apply_events_deterministic_v3
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import (
    FirestoreNotificationsRepository,
    InMemoryNotificationsRepository,
    set_notifications_repository_for_testing,
)
from tests.test_security import _generate_rsa_jwk, _mint_appcheck_token
from traffic.classifier import resolve_deployment_environment
from traffic.store import TrafficStore, set_traffic_store_for_testing


# ---------------------------------------------------------------------------
# 1. EI 3.0 processedEventIds mismatch & safe 503 logging
# ---------------------------------------------------------------------------


def test_ei_v3_profile_heals_oversized_processed_event_ids_and_bounded_lists():
    oversized_ids = [f"ev_{i}" for i in range(320)]
    raw = {
        "scopeKey": "account:test_scope",
        "processedEventIds": oversized_ids,
        "evidenceRefs": [
            {"eventId": f"ev_{i}", "signalType": "DETAIL_OPEN", "summary": f"t{i}", "observedAtMs": i}
            for i in range(55)
        ],
        "emergingInterests": [{"label": f"tag_{i}"} for i in range(30)],
        "summaryNarrative": "x" * 1200,
        "sessionIntent": {
            "sessionId": "s1",
            "intentLabel": "y" * 220,
            "recentQueries": [f"q{i}" for i in range(30)],
            "exploredMediaKeys": [f"m{i}" for i in range(45)],
            "abandonedMediaKeys": [f"a{i}" for i in range(25)],
        },
        "originalLanguagePreferences": {
            "ko": {
                "weight": 1.0,
                "confidence": 0.8,
                "evidenceCount": 2,
                "provenance": [f"src_{i}" for i in range(20)],
            }
        },
    }
    prof = UserUnderstandingProfileV3.model_validate(raw)
    assert len(prof.processedEventIds) == MAX_PROCESSED_EVENT_IDS
    assert prof.processedEventIds[0] == "ev_70"
    assert prof.processedEventIds[-1] == "ev_319"
    assert len(prof.evidenceRefs) == 40
    assert len(prof.emergingInterests) == 24
    assert len(prof.summaryNarrative) == 900
    assert len(prof.sessionIntent.intentLabel) == 160
    assert len(prof.sessionIntent.recentQueries) == 20
    assert len(prof.sessionIntent.exploredMediaKeys) == 32
    assert len(prof.sessionIntent.abandonedMediaKeys) == 16
    assert len(prof.originalLanguagePreferences["ko"].provenance) == 12


def test_ei_v3_apply_events_and_save_profile_respect_single_cap():
    prof = UserUnderstandingProfileV3(scopeKey="install:captest")
    events = [
        EiV3Event(
            eventId=f"evt_{i:04d}",
            signalType="DETAIL_OPEN",
            targetKey=f"moviebox:title_{i}",
            createdAtMs=1_765_000_000_000 + i * 1000,
        )
        for i in range(MAX_PROCESSED_EVENT_IDS + 40)
    ]
    updated = apply_events_deterministic_v3(prof, events, catalog_by_key={})
    assert len(updated.processedEventIds) == MAX_PROCESSED_EVENT_IDS
    assert updated.processedEventIds[-1] == f"evt_{MAX_PROCESSED_EVENT_IDS + 39:04d}"

    repo = EiV3Repository(db_override=None)
    oversized_copy = updated.model_copy(deep=True)
    oversized_copy.processedEventIds = [f"x_{i}" for i in range(MAX_PROCESSED_EVENT_IDS + 25)]
    saved = repo.save_profile("install:captest", oversized_copy)
    assert len(saved.processedEventIds) == MAX_PROCESSED_EVENT_IDS


def test_ei_v3_persistence_error_logs_non_pii_cause_on_503(caplog):
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    with caplog.at_level(logging.WARNING, logger="laterbox_ei.v3_routes"):
        with pytest.raises(HTTPException) as exc_info:
            with v3_routes._translate_v3_persistence_errors():
                try:
                    raise ValueError("secret-user-scope-should-not-be-in-cause-name")
                except ValueError as cause:
                    raise EiPersistenceError("Firestore load_user_doc failed (ValidationError)") from cause
    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["code"] == "ei_v3_persistence_unavailable"
    assert any("EI v3 persistence error (ValueError)" in rec.message for rec in caplog.records)
    assert not any("secret-user-scope" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 2. EI v2 quota error translation
# ---------------------------------------------------------------------------


def test_ei_v2_translates_quota_errors_to_429_and_non_quota_to_503():
    class TooManyRequests(Exception):
        pass

    firestore_telemetry.reset_firestore_telemetry_for_testing()
    try:
        with pytest.raises(HTTPException) as quota_exc:
            with ei_v2_routes._translate_persistence_errors():
                try:
                    raise TooManyRequests("Quota exceeded")
                except TooManyRequests as cause:
                    raise EiPersistenceError("Firestore upsert_sync_items failed (TooManyRequests)") from cause
        assert quota_exc.value.status_code == 429
        assert quota_exc.value.detail["code"] == "firestore_quota_exceeded"
        assert "Retry-After" in quota_exc.value.headers

        # While breaker is open, subsequent calls short-circuit to 429
        with pytest.raises(HTTPException) as short_exc:
            with ei_v2_routes._translate_persistence_errors():
                pass
        assert short_exc.value.status_code == 429

        # Non-quota persistence error still returns 503 ei_persistence_unavailable
        firestore_telemetry.reset_firestore_quota_breaker()
        with pytest.raises(HTTPException) as err_exc:
            with ei_v2_routes._translate_persistence_errors():
                raise EiPersistenceError("Firestore connection reset")
        assert err_exc.value.status_code == 503
        assert err_exc.value.detail["code"] == "ei_persistence_unavailable"
    finally:
        firestore_telemetry.reset_firestore_telemetry_for_testing()


# ---------------------------------------------------------------------------
# 3. POST /movies/metadata/runtimes accepts subject_type & rejects unknown keys
# ---------------------------------------------------------------------------


def test_movie_runtimes_accepts_subject_type_and_rejects_extra_fields(monkeypatch):
    security.reset_jwks_cache()
    priv, jwk = _generate_rsa_jwk("kid-rt")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    token = _mint_appcheck_token(priv, kid="kid-rt")

    captured = []

    def _fake_batch(items, max_items=20):
        captured.extend(items)
        return {it["subject_id"]: (118 if it.get("kind") == "movie" else None) for it in items}

    monkeypatch.setattr(metadata_enrichment, "resolve_movie_runtimes_batch", _fake_batch)
    client = TestClient(api.app)

    ok_resp = client.post(
        "/movies/metadata/runtimes",
        headers={"X-Firebase-AppCheck": token},
        json={
            "items": [
                {"subject_id": "mb_movie", "title": "Alpha", "release_year": 2024, "subject_type": 1},
                {"subject_id": "mb_tv", "title": "Beta Series", "release_year": 2024, "subject_type": 2},
            ]
        },
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["runtimes"] == {"mb_movie": 118, "mb_tv": None}
    assert captured[0]["kind"] == "movie"
    assert captured[1]["kind"] == "tv_series"

    bad_resp = client.post(
        "/movies/metadata/runtimes",
        headers={"X-Firebase-AppCheck": token},
        json={"items": [{"subject_id": "mb_bad", "unknown_field": "nope"}]},
    )
    assert bad_resp.status_code == 422


# ---------------------------------------------------------------------------
# 4. POST /notifications/v1/events guest auth + rate limit + version exemption
# ---------------------------------------------------------------------------


def test_notifications_events_allow_guest_auth_rate_limit_and_exempt_version_check(monkeypatch):
    security.reset_guest_rate_limits()
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", "1")
    monkeypatch.setattr(
        security,
        "verify_firebase_guest_id_token",
        lambda _tok: {"uid": "guest_notif_1", "firebase": {"sign_in_provider": "anonymous"}},
    )
    assert ("POST", "/notifications/v1/events") in security.GUEST_ALLOWED_ROUTES
    assert security._GUEST_CATEGORY_LIMITS["notifications"] == (15, 30, 60.0)
    assert security._is_version_policy_exempt_path("/notifications/v1/events") is True

    cfg_repo = InMemoryConfigRepository()
    cfg = default_config_payload()
    cfg.versionPolicy.enforcementEnabled = True
    cfg.versionPolicy.enforcementMode = "enforce"
    cfg.versionPolicy.minimumSupportedVersionCode = 999
    cfg_repo.publish_draft(
        expected_base_revision=0,
        summary="Enforce high min version",
        actor=AdminPrincipal(uid="admin-1", email="admin@laterbox.app"),
        config=cfg,
    )
    config_service.set_config_repository_for_testing(cfg_repo)
    config_service.reset_config_cache()
    set_notifications_repository_for_testing(InMemoryNotificationsRepository())
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    monkeypatch.setitem(security._GUEST_CATEGORY_LIMITS, "notifications", (2, 4, 60.0))

    client = TestClient(api.app)
    now_ms = int(time.time() * 1000)

    def _payload(idx: int):
        return {
            "events": [
                {
                    "eventId": f"guest_ev_{idx:03d}",
                    "installId": "inst_guest_1",
                    "versionCode": 200,
                    "domain": "movies_tv",
                    "category": "movies_resume",
                    "tier": 3,
                    "outcome": "posted",
                    "timestampMs": now_ms - 1000,
                }
            ]
        }

    try:
        r1 = client.post(
            "/notifications/v1/events",
            headers={"X-Firebase-Auth": "guest-ok", "X-Laterbox-Version-Code": "200"},
            json=_payload(1),
        )
        assert r1.status_code == 200
        assert r1.headers.get("x-laterbox-auth-path") == "firebase_guest"
        assert r1.json()["acceptedCount"] == 1

        r2 = client.post(
            "/notifications/v1/events",
            headers={"X-Firebase-Auth": "guest-ok", "X-Laterbox-Version-Code": "200"},
            json=_payload(2),
        )
        assert r2.status_code == 200

        r3 = client.post(
            "/notifications/v1/events",
            headers={"X-Firebase-Auth": "guest-ok", "X-Laterbox-Version-Code": "200"},
            json=_payload(3),
        )
        assert r3.status_code == 429
        assert r3.json()["detail"]["code"] == "guest_rate_limited"
    finally:
        security.reset_guest_rate_limits()
        set_notifications_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)
        config_service.reset_config_cache()


# ---------------------------------------------------------------------------
# 5. Traffic environment fallback & additive error breakdown
# ---------------------------------------------------------------------------


def test_resolve_deployment_environment_checks_service_name_fallback(monkeypatch):
    for key in (
        "LATERBOX_ENVIRONMENT",
        "LATERBOX_ENV",
        "ENVIRONMENT",
        "LATERBOX_FIRESTORE_COLLECTION_PREFIX",
        "LATERBOX_SERVICE_NAME",
        "SERVICE_NAME",
        "RAILWAY_ENVIRONMENT",
        "VERCEL_ENV",
    ):
        monkeypatch.delenv(key, raising=False)

    assert resolve_deployment_environment() == "production"

    monkeypatch.setenv("LATERBOX_SERVICE_NAME", "api-staging")
    assert resolve_deployment_environment() == "staging"

    monkeypatch.setenv("LATERBOX_ENVIRONMENT", "production")
    assert resolve_deployment_environment() == "production"


def test_traffic_store_exposes_additive_error_breakdown_and_keeps_totals(tmp_path):
    db_file = str(tmp_path / "traffic-breakdown.db")
    base_ms = int(datetime(2026, 12, 20, 10, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    store = TrafficStore(
        db_path=db_file,
        environment="production",
        enable_background_thread=False,
        clock_ms=lambda: base_ms,
    )
    # 2 ok, 1 known 4xx, 1 known 5xx, 2 unclassified 404 probes
    store.record_request(method="GET", path="/movies", status_code=200, latency_ms=50.0, timestamp_ms=base_ms)
    store.record_request(method="GET", path="/config/v1/published", status_code=304, latency_ms=20.0, timestamp_ms=base_ms)
    store.record_request(method="POST", path="/movies/metadata/runtimes", status_code=422, latency_ms=15.0, timestamp_ms=base_ms)
    store.record_request(method="POST", path="/ei/v3/ingest", status_code=503, latency_ms=120.0, timestamp_ms=base_ms)
    store.record_request(method="GET", path="/.env", status_code=404, latency_ms=5.0, timestamp_ms=base_ms)
    store.record_request(method="GET", path="/wp-login.php", status_code=404, latency_ms=6.0, timestamp_ms=base_ms)
    store.flush_local()

    ov = store.get_overview(range_key="1h", environment="production", now_ms=base_ms + 5000)
    s = ov["summary"]
    assert s["totalRequests"] == 6
    assert s["successfulRequests"] == 2
    assert s["clientErrorRequests"] == 3
    assert s["serverErrorRequests"] == 1
    assert s["errorRequests"] == 4
    assert s["errorRatePercent"] == pytest.approx(66.67, abs=0.01)
    assert s["serverErrorRatePercent"] == pytest.approx(16.67, abs=0.01)
    assert s["clientErrorRatePercent"] == pytest.approx(50.0, abs=0.01)
    assert s["unclassifiedRequests"] == 2
    assert s["unclassifiedErrorRequests"] == 2
    assert s["knownServiceRequests"] == 4
    assert s["knownServiceClientErrorRequests"] == 1
    assert s["knownServiceServerErrorRequests"] == 1
    assert s["knownServiceErrorRequests"] == 2
    assert s["knownServiceErrorRatePercent"] == 50.0
    assert s["knownServiceServerErrorRatePercent"] == 25.0


# ---------------------------------------------------------------------------
# 6. Notification Intelligence grouping, retry resilience & cache invalidation
# ---------------------------------------------------------------------------


def test_notification_suppression_groups_and_capabilities_reconcile():
    repo = InMemoryNotificationsRepository()
    now_ms = 1_765_324_800_000
    events = [
        NotificationEventInput(
            eventId="grp_ev_1",
            installId="inst_1",
            timestampMs=now_ms,
            domain="inbox",
            category="inbox_helpful_tip",
            tier=3,
            outcome="suppressed",
            suppressionReason="user_toggle_disabled",
        ),
        NotificationEventInput(
            eventId="grp_ev_2",
            installId="inst_1",
            timestampMs=now_ms,
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="suppressed",
            suppressionReason="quiet_hours",
        ),
        NotificationEventInput(
            eventId="grp_ev_3",
            installId="inst_1",
            timestampMs=now_ms,
            domain="movies_tv",
            category="movies_new_season",
            tier=3,
            outcome="suppressed",
            suppressionReason="timing_deferred",
        ),
        NotificationEventInput(
            eventId="grp_ev_4",
            installId="inst_1",
            timestampMs=now_ms,
            domain="downloads",
            category="download_failure",
            tier=2,
            outcome="suppressed",
            suppressionReason="os_permission_denied",
        ),
    ]
    repo.ingest_events(events, now_ms=now_ms)
    ov = repo.get_overview(range_key="7d", now_ms=now_ms)
    groups = {g["group"]: g for g in ov["suppressionGroups"]}
    assert set(groups.keys()) == {"policy_suppression", "preference_or_flag", "timing_deferral", "delivery_blocker"}
    assert sum(g["count"] for g in ov["suppressionGroups"]) == sum(s["count"] for s in ov["suppressionBreakdown"])
    assert sum(g["count"] for g in ov["suppressionGroups"]) == ov["totals"]["suppressed"]
    assert ov["effectivePolicy"]["moviesNudgeCooldownSeconds"] == ov["effectivePolicy"]["sameTitleCooldownSeconds"]
    assert ov["telemetryCapabilities"]["deliveryMechanism"] == "local_android_only"
    assert ov["telemetryCapabilities"]["pushProviderConfigured"] is False
    assert ov["telemetryCapabilities"]["collectionsImplemented"] is False


def test_firestore_notifications_survives_two_already_exists_collisions_and_invalidates_cache():
    class AlreadyExists(Exception):
        pass

    commit_calls = {"n": 0}
    daily_docs = {}

    class _FakeSnap:
        def __init__(self, doc_id: str, data=None):
            self.id = doc_id
            self.exists = data is not None
            self._data = data

        def to_dict(self):
            return self._data

    class _FakeDocRef:
        def __init__(self, col_name: str, doc_id: str):
            self.col_name = col_name
            self.id = doc_id

    class _FakeCol:
        def __init__(self, col_name: str):
            self.col_name = col_name

        def document(self, doc_id: str):
            return _FakeDocRef(self.col_name, doc_id)

    class _FakeBatch:
        def __init__(self):
            self.ops = []

        def create(self, ref, data):
            self.ops.append(("create", ref, data))

        def set(self, ref, data, merge=False):
            self.ops.append(("set", ref, data, merge))

        def commit(self):
            commit_calls["n"] += 1
            if commit_calls["n"] <= 2:
                raise AlreadyExists("Document already exists")
            for op in self.ops:
                if op[0] == "set" and op[1].col_name.endswith("notification_daily"):
                    daily_docs[op[1].id] = op[2]

    class _FakeDb:
        def collection(self, name: str):
            return _FakeCol(name)

        def get_all(self, refs):
            out = []
            for r in refs:
                if r.col_name.endswith("notification_daily"):
                    out.append(_FakeSnap(r.id, daily_docs.get(r.id)))
                else:
                    out.append(_FakeSnap(r.id, None))
            return out

        def batch(self):
            return _FakeBatch()

    repo = FirestoreNotificationsRepository(client=_FakeDb())
    # Seed cached overview so we verify ingest_events clears it
    with repo._overview_lock:
        repo._overview_cache["7d"] = ({"range": "7d", "staleSeed": True}, time.monotonic() + 600.0)

    now_ms = 1_765_324_800_000
    ev = NotificationEventInput(
        eventId="retry_ev_001",
        installId="inst_retry",
        timestampMs=now_ms,
        domain="movies_tv",
        category="movies_resume",
        tier=3,
        outcome="posted",
    )
    res = repo.ingest_events([ev], now_ms=now_ms)
    assert res == {"acceptedCount": 1, "skippedDuplicates": 0}
    assert commit_calls["n"] == 3
    with repo._overview_lock:
        assert "7d" not in repo._overview_cache


def test_firestore_notifications_stale_overview_does_not_overwrite_newer_ingest():
    class _Snap:
        def __init__(self, doc_id: str, data=None):
            self.id = doc_id
            self.exists = data is not None
            self._data = data

        def to_dict(self):
            return self._data

    class _Col:
        def __init__(self, name: str):
            self.name = name

        def document(self, doc_id: str):
            return SimpleNamespace(id=doc_id, col_name=self.name)

    repo_ref: dict = {}

    class _RaceDb:
        def collection(self, name: str):
            return _Col(name)

        def get_all(self, refs):
            # Simulate a concurrent ingest bumping cache generation mid-overview read
            r = repo_ref["repo"]
            with r._overview_lock:
                r._cache_generation += 1
            return [_Snap(ref.id, None) for ref in refs]

    repo = FirestoreNotificationsRepository(client=_RaceDb())
    repo_ref["repo"] = repo
    _ = repo.get_overview(range_key="7d")
    with repo._overview_lock:
        assert "7d" not in repo._overview_cache


# ---------------------------------------------------------------------------
# 7. Analytics Firestore read-quota optimizations & scanner path helper
# ---------------------------------------------------------------------------


def test_analytics_overview_cache_and_shared_snapshots_cut_firestore_reads():
    from analytics.models import AnalyticsEventInput
    from analytics.repository import FirestoreAnalyticsRepository
    from tests.test_firestore_quota_optimizations import _CountingDb

    firestore_telemetry.reset_firestore_telemetry_for_testing()
    db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    repo._cached_db = db
    repo._cached_db_id = ""

    # Seed installs and session windows so cold 30d scan reads them
    now_ms = int(time.time() * 1000)
    db.collection("testlb_analytics_installs").document("inst_1").set(
        {"installId": "inst_1", "firstSeenAtMs": now_ms - 86_400_000, "lastSeenAtMs": now_ms}
    )
    db.collection("testlb_analytics_session_windows").document("win_1").set(
        {"installId": "inst_1", "windowStartMs": now_ms - 3_600_000, "durationMs": 60_000}
    )

    # 1. Cold 30d overview populates overview, installs snapshot, and 30d windows snapshot
    _ = repo.get_overview("30d")
    assert db.reads_by_col.get("testlb_analytics_installs", 0) >= 1
    assert db.reads_by_col.get("testlb_analytics_session_windows", 0) >= 1

    # 2. Non-heartbeat ingest clears overview cache while keeping expensive installs & windows snapshots cached
    ev = AnalyticsEventInput(
        eventId="ev_cache_keep_01",
        eventType="screen_viewed",
        installId="inst_cache_keep_1",
        sessionId="sess_cache_keep_1",
        screenId="movies",
        timestampMs=now_ms,
        versionName="1.0.98",
        versionCode=234,
    )
    repo.ingest_events([ev], now_ms=now_ms)
    assert len(repo._overview_cache) == 0
    # _CountingDb stores raw Increment sentinels in daily docs; reset synthetic daily doc before reload
    db.collection("testlb_analytics_daily").docs.clear()
    db.reads_by_col.clear()
    _ = repo.get_overview("30d")
    assert db.reads_by_col.get("testlb_analytics_installs", 0) == 0
    assert db.reads_by_col.get("testlb_analytics_session_windows", 0) == 0

    # 3. Switching to narrower 7d range reuses cached installs & 30d windows snapshots (0 extra query reads for those)
    db.reads_by_col.clear()
    _ = repo.get_overview("7d")
    assert db.reads_by_col.get("testlb_analytics_installs", 0) == 0
    assert db.reads_by_col.get("testlb_analytics_session_windows", 0) == 0

    # 4. get_installs_history reuses cached installs snapshot (0 extra analytics_installs query reads)
    db.reads_by_col.clear()
    _ = repo.get_installs_history("30d")
    assert db.reads_by_col.get("testlb_analytics_installs", 0) == 0


def test_traffic_root_and_scanner_path_classification():
    from traffic.classifier import classify_request, is_likely_scanner_path

    root = classify_request("GET", "/")
    assert root.kind == "product"
    assert root.category_id == "other_unclassified"
    assert is_likely_scanner_path("/.env") is True
    assert is_likely_scanner_path("/wp-login.php") is True
    assert is_likely_scanner_path("/graphql") is True
    assert is_likely_scanner_path("/api/webhook") is True
    assert is_likely_scanner_path("/some-unknown-feature") is False
    assert is_likely_scanner_path("/movies") is False

