"""Tests for first-party anonymous analytics ingestion, 5-min live window, offline replay safety, and admin overview."""

from __future__ import annotations

import copy
import time
from fastapi.testclient import TestClient

import api
from analytics.repository import (
    InMemoryAnalyticsRepository,
    set_analytics_repository_for_testing,
)
from config import auth as config_auth
from config.models import AdminPrincipal


def test_analytics_ingest_live_window_offline_replay_and_dedupe(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)

    client = TestClient(api.app)
    try:
        # 1. Valid live batch (session start + screen view + feature use)
        resp = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_000001",
                        "eventType": "app_session_started",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "manifestRevision": "2026.11.21-v2",
                        "timestampMs": now_ms - 10_000,
                        "isOfflineReplay": False,
                    },
                    {
                        "eventId": "ev_000002",
                        "eventType": "screen_viewed",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "screenId": "movies",
                        "timestampMs": now_ms - 5_000,
                    },
                    {
                        "eventId": "ev_000003",
                        "eventType": "feature_used",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "featureId": "assistant_chat",
                        "timestampMs": now_ms - 2_000,
                    },
                    # Offline replay event MUST be counted in totals/rollups, NEVER as live session!
                    {
                        "eventId": "ev_000004",
                        "eventType": "app_session_started",
                        "installId": "inst_22222222",
                        "sessionId": "sess_offline_old",
                        "versionCode": 61,
                        "versionName": "1.0.61",
                        "timestampMs": now_ms - 60_000,
                        "isOfflineReplay": True,
                    },
                ]
            },
        )
        assert resp.status_code == 200
        assert resp.json()["acceptedCount"] == 4
        assert resp.json()["liveUpdated"] == 3

        # 2. Duplicate retry does not double-count
        dup_resp = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_000001",
                        "eventType": "app_session_started",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "timestampMs": now_ms - 10_000,
                    }
                ]
            },
        )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["skippedDuplicates"] == 1
        assert dup_resp.json()["acceptedCount"] == 0

        # 3. Admin overview requires admin auth (unauthenticated -> 401)
        unauth = client.get("/config/v1/admin/analytics/overview?range=7d")
        assert unauth.status_code == 401

        # 4. Authenticated admin gets accurate KPIs & breakdowns
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )
        ov_resp = client.get("/config/v1/admin/analytics/overview?range=7d")
        assert ov_resp.status_code == 200
        ov = ov_resp.json()
        assert ov["kpis"]["liveActiveSessions"] == 1
        assert ov["kpis"]["liveActiveInstalls"] == 1
        assert ov["kpis"]["activeInstalls"] == 2
        assert ov["kpis"]["dau"] == 2
        assert ov["kpis"]["wau"] == 2
        assert ov["kpis"]["mau"] == 2
        assert ov["kpis"]["totalSessions"] == 2
        assert ov["kpis"]["totalEvents"] == 4
        assert ov["kpis"]["totalScreenViews"] == 1
        assert ov["kpis"]["totalFeatureUses"] == 1
        assert ov["topScreens"][0]["id"] == "movies"
        assert ov["topFeatures"][0]["id"] == "assistant_chat"
        assert len(ov["versionDistribution"]) == 2
        # Distinct installs per version (not session/version_seen hits)
        assert sum(v["count"] for v in ov["versionDistribution"]) == 2
        assert len(ov["trend"]) == 7

        # 5. Ended session cannot be resurrected by out-of-order earlier heartbeat,
        #    and future-skewed timestamps are clamped cleanly to server time
        ooo_resp = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_000005",
                        "eventType": "app_session_ended",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "timestampMs": now_ms,
                    },
                    {
                        "eventId": "ev_000006",
                        "eventType": "app_session_heartbeat",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "timestampMs": now_ms - 1_000,
                    },
                    {
                        "eventId": "ev_000007",
                        "eventType": "application_version_seen",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 62,
                        "versionName": "1.0.62",
                        "timestampMs": now_ms + 365 * 24 * 60 * 60 * 1000,
                    },
                ]
            },
        )
        assert ooo_resp.status_code == 200
        assert ooo_resp.json()["acceptedCount"] == 3
        after_end = repo.get_overview(range_key="7d", now_ms=now_ms + 1_000)
        assert after_end["kpis"]["liveActiveSessions"] == 0
        # Version distribution still counts 1 distinct install for 1.0.62 (not inflated by application_version_seen)
        v62 = next(v for v in after_end["versionDistribution"] if "1.0.62" in v["label"])
        assert v62["count"] == 1

        # 6. Stale >5-minute session drops out of liveActiveSessions
        later_ov = repo.get_overview(range_key="24h", now_ms=now_ms + 6 * 60 * 1000)
        assert later_ov["kpis"]["liveActiveSessions"] == 0
        assert len(later_ov["trend"]) == 24
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)


def test_analytics_rejects_pii_or_unallowlisted_fields(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    client = TestClient(api.app)

    bad_extra = client.post(
        "/analytics/v1/ingest",
        headers={"X-API-Key": "test-key"},
        json={
            "events": [
                {
                    "eventId": "ev_000009",
                    "eventType": "screen_viewed",
                    "installId": "inst_11111111",
                    "sessionId": "sess_11111111",
                    "versionCode": 62,
                    "versionName": "1.0.62",
                    "screenId": "movies",
                    "title": "Should Never Be Allowed",
                    "timestampMs": int(time.time() * 1000),
                }
            ]
        },
    )
    assert bad_extra.status_code == 422

    bad_screen = client.post(
        "/analytics/v1/ingest",
        headers={"X-API-Key": "test-key"},
        json={
            "events": [
                {
                    "eventId": "ev_000010",
                    "eventType": "screen_viewed",
                    "installId": "inst_11111111",
                    "sessionId": "sess_11111111",
                    "versionCode": 62,
                    "versionName": "1.0.62",
                    "screenId": "arbitrary_unallowlisted_screen",
                    "timestampMs": int(time.time() * 1000),
                }
            ]
        },
    )
    assert bad_screen.status_code == 422


def test_analytics_4d_window_upgrades_percentages_expiry_and_empty_periods(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )

        # Empty period check (default range should now be 4d)
        empty_ov = client.get("/config/v1/admin/analytics/overview").json()
        assert empty_ov["range"] == "4d"
        assert len(empty_ov["trend"]) == 4
        assert empty_ov["kpis"]["activeInstalls"] == 0
        assert empty_ov["versionDistribution"] == []
        assert empty_ov["missingVersionInstallCount"] == 0
        assert empty_ov["ttlPolicyConfirmed"] is False

        # Multiple installs on same version + upgrade within same window + expired (>45d) event
        expired_ts = now_ms - (46 * 24 * 60 * 60 * 1000)
        batch = {
            "events": [
                {
                    "eventId": "ev_upg_0001",
                    "eventType": "app_session_started",
                    "installId": "inst_upgrade_1",
                    "sessionId": "sess_upg_0001",
                    "versionCode": 64,
                    "versionName": "1.0.64",
                    "timestampMs": now_ms - (2 * 86_400_000),
                },
                {
                    "eventId": "ev_upg_0002",
                    "eventType": "application_version_seen",
                    "installId": "inst_upgrade_1",
                    "sessionId": "sess_upg_0002",
                    "versionCode": 198,
                    "versionName": "1.0.65",
                    "timestampMs": now_ms - 10_000,
                },
                {
                    "eventId": "ev_same_0001",
                    "eventType": "app_session_started",
                    "installId": "inst_same_001",
                    "sessionId": "sess_same_001",
                    "versionCode": 198,
                    "versionName": "1.0.65",
                    "timestampMs": now_ms - 5_000,
                },
                {
                    "eventId": "ev_same_0002",
                    "eventType": "app_session_started",
                    "installId": "inst_older_01",
                    "sessionId": "sess_older_01",
                    "versionCode": 64,
                    "versionName": "1.0.64",
                    "timestampMs": now_ms - 86_400_000,
                },
                {
                    "eventId": "ev_exp_0001",
                    "eventType": "app_session_started",
                    "installId": "inst_expired1",
                    "sessionId": "sess_expired1",
                    "versionCode": 50,
                    "versionName": "1.0.50",
                    "timestampMs": expired_ts,
                },
            ]
        }
        ingest_res = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json=batch)
        assert ingest_res.status_code == 200
        # Expired event (>45d) is dropped; 4 current events accepted
        assert ingest_res.json()["acceptedCount"] == 4

        ov_4d = client.get("/config/v1/admin/analytics/overview?range=4d").json()
        assert ov_4d["range"] == "4d"
        assert len(ov_4d["trend"]) == 4
        # 3 distinct installs active (inst_upgrade_1 counted ONCE under 1.0.65, inst_same_001 on 1.0.65, inst_older_01 on 1.0.64)
        assert ov_4d["kpis"]["activeInstalls"] == 3
        by_ver = {v["versionName"]: v for v in ov_4d["versionDistribution"]}
        assert by_ver["1.0.65"]["versionCode"] == 198
        assert by_ver["1.0.65"]["count"] == 2
        assert by_ver["1.0.65"]["sharePercent"] == 66.7
        assert by_ver["1.0.64"]["count"] == 1
        assert by_ver["1.0.64"]["sharePercent"] == 33.3
        assert "1.0.50" not in by_ver
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)


def test_analytics_heartbeat_isolation_45d_known_installs_24h_parity_and_pause_resume(monkeypatch):
    from datetime import datetime, timezone
    from config import service as config_service
    from config.models import AdminPrincipal as CfgAdmin
    from config.models import default_config_payload
    from config.repository import InMemoryConfigRepository

    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    # Pick 01:30 UTC so "20h ago" is on the previous UTC day and still inside 24h window.
    anchor_dt = datetime(2026, 11, 22, 1, 30, 0, tzinfo=timezone.utc)
    now_ms = int(anchor_dt.timestamp() * 1000)

    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )

        # 1. Heartbeat-only install updates knownInstalls & liveActiveSessions, NEVER activeInstalls / totalEvents / DAU
        hb_res = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_hb_only_1",
                        "eventType": "app_session_heartbeat",
                        "installId": "inst_hb_only1",
                        "sessionId": "sess_hb_only1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "timestampMs": now_ms - 60_000,
                    },
                    # 36-day-old install: inside 45d knownInstalls, outside 30d MAU
                    {
                        "eventId": "ev_old_36d_1",
                        "eventType": "app_session_started",
                        "installId": "inst_old_36d1",
                        "sessionId": "sess_old_36d1",
                        "versionCode": 193,
                        "versionName": "1.0.62",
                        "timestampMs": now_ms - (36 * 86_400_000),
                    },
                    # Previous UTC day (10h ago = 15:30 UTC yesterday): must still be in 24h KPIs + DAU!
                    {
                        "eventId": "ev_yest_sess",
                        "eventType": "app_session_started",
                        "installId": "inst_active_1",
                        "sessionId": "sess_active_1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "timestampMs": now_ms - (10 * 3_600_000),
                    },
                    {
                        "eventId": "ev_yest_scrn",
                        "eventType": "screen_viewed",
                        "installId": "inst_active_1",
                        "sessionId": "sess_active_1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "screenId": "player",
                        "timestampMs": now_ms - (10 * 3_600_000) + 1_000,
                    },
                    {
                        "eventId": "ev_today_err",
                        "eventType": "app_error_observed",
                        "installId": "inst_active_1",
                        "sessionId": "sess_active_1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "errorCategory": "network_timeout",
                        "timestampMs": now_ms - 30_000,
                    },
                    {
                        "eventId": "ev_today_perf",
                        "eventType": "performance_metric",
                        "installId": "inst_active_1",
                        "sessionId": "sess_active_1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "metricName": "player_first_frame_ms",
                        "durationMs": 420,
                        "timestampMs": now_ms - 20_000,
                    },
                ]
            },
        )
        assert hb_res.status_code == 200
        assert hb_res.json()["acceptedCount"] == 6

        ov24 = client.get("/config/v1/admin/analytics/overview?range=24h").json()
        assert ov24["collectionEnabled"] is True
        assert ov24["kpis"]["liveActiveSessions"] == 1
        assert ov24["kpis"]["knownInstalls"] == 3
        assert ov24["kpis"]["activeInstalls"] == 1  # only inst_active_1 had qualifying activity in 24h!
        assert ov24["kpis"]["dau"] == 1
        assert ov24["kpis"]["mau"] == 1  # 36d install excluded from 30d MAU, heartbeat install excluded
        assert ov24["kpis"]["totalSessions"] == 1  # previous UTC day session included in 24h KPIs!
        assert ov24["kpis"]["totalScreenViews"] == 1
        assert ov24["kpis"]["totalEvents"] == 4
        assert ov24["kpis"]["totalRawSignals"] == 5  # includes heartbeat today, excludes 36d event
        assert ov24["kpis"]["totalErrorEvents"] == 1
        assert ov24["topScreens"][0]["id"] == "player"
        assert ov24["errorBreakdown"][0]["id"] == "network_timeout"
        assert ov24["performanceSummary"][0]["id"] == "player_first_frame_ms"
        assert ov24["performanceSummary"][0]["avgMs"] == 420
        assert ov24["performanceSummary"][0]["count"] == 1
        assert ov24["performanceSummary"][0]["p95Ms"] == 500
        assert ov24["performanceSummary"][0]["p95IsApproximate"] is True

        # 2. Pause collection globally via config publish -> ingest stops writing without failing callers
        cfg = default_config_payload().model_dump(mode="json")
        cfg["analytics"]["collectionEnabled"] = False
        cfg["analytics"]["pausedReason"] = "Emergency maintenance test"
        pub = config_service.publish_draft(
            raw_config=cfg,
            expected_base_revision=0,
            summary="Pause analytics",
            actor=CfgAdmin(uid="admin_1", email="admin@laterbox.app"),
        )
        assert pub.config.analytics.collectionEnabled is False

        paused_resp = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_paused_01",
                        "eventType": "app_session_started",
                        "installId": "inst_paused_1",
                        "sessionId": "sess_paused_1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "timestampMs": now_ms - 5_000,
                    }
                ]
            },
        )
        assert paused_resp.status_code == 200
        assert paused_resp.json()["paused"] is True
        assert paused_resp.json()["acceptedCount"] == 0
        ov_paused = client.get("/config/v1/admin/analytics/overview?range=24h").json()
        assert ov_paused["collectionEnabled"] is False
        assert ov_paused["kpis"]["knownInstalls"] == 3

        # 3. Resume collection -> ingest works immediately
        cfg["analytics"]["collectionEnabled"] = True
        cfg["analytics"]["pausedReason"] = ""
        config_service.publish_draft(
            raw_config=cfg,
            expected_base_revision=pub.revision,
            summary="Resume analytics",
            actor=CfgAdmin(uid="admin_1", email="admin@laterbox.app"),
        )
        resumed_resp = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_resumed_1",
                        "eventType": "app_session_started",
                        "installId": "inst_resumed1",
                        "sessionId": "sess_resumed1",
                        "versionCode": 199,
                        "versionName": "1.0.66",
                        "timestampMs": now_ms - 2_000,
                    }
                ]
            },
        )
        assert resumed_resp.status_code == 200
        assert resumed_resp.json()["acceptedCount"] == 1
        assert client.get("/config/v1/admin/analytics/overview?range=24h").json()["kpis"]["activeInstalls"] == 2
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)


def test_analytics_ingest_fails_safe_503_when_configured_config_store_fails(monkeypatch):
    from config import service as config_service
    from config.repository import InMemoryConfigRepository

    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    monkeypatch.setenv("LATERBOX_POLICY_CACHE_TTL_SEC", "5")

    now_ms = int(time.time() * 1000)
    analytics_repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(analytics_repo)
    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    client = TestClient(api.app)

    event_payload = {
        "events": [
            {
                "eventId": "ev_fail_safe_1",
                "eventType": "app_session_started",
                "installId": "inst_fail_safe_1",
                "sessionId": "sess_fail_safe_1",
                "versionCode": 67,
                "versionName": "1.0.67",
                "timestampMs": now_ms - 1000,
            }
        ]
    }

    try:
        # Warm published config cache
        assert client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json=event_payload).status_code == 200

        # Swap to a failing config repo while cache has expired (>5s): ingest MUST return 503 (never stale or fail-open)
        class _FailingCfgRepo(InMemoryConfigRepository):
            def get_published(self):
                raise RuntimeError("Firestore unreachable")

        with config_service._state_lock:
            config_service._repo_override = _FailingCfgRepo()
            if config_service._published_cache:
                config_service._published_cache["fetched_at"] -= 120.0

        outage_resp = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json=event_payload)
        assert outage_resp.status_code == 503

        # Cold outage (empty cache + configured repo) also returns 503
        config_service.reset_config_cache()
        cold_outage = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json=event_payload)
        assert cold_outage.status_code == 503
    finally:
        set_analytics_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)


def test_analytics_canonical_errors_http_status_all_metrics_and_histogram_p95(monkeypatch):
    from analytics.models import ALLOWED_ERROR_CATEGORIES, ALLOWED_PERFORMANCE_METRICS

    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )

        # Every canonical error category + optional httpStatus (100..599) is accepted
        err_events = [
            {
                "eventId": f"ev_err_{idx:04d}",
                "eventType": "app_error_observed",
                "installId": "inst_canon_1",
                "sessionId": "sess_canon_1",
                "versionCode": 68,
                "versionName": "1.0.68",
                "errorCategory": cat,
                "httpStatus": 502 if cat == "api_http_error" else None,
                "timestampMs": now_ms - (idx * 1_000),
            }
            for idx, cat in enumerate(sorted(ALLOWED_ERROR_CATEGORIES.keys()))
        ]
        # Clean None httpStatus on items where not set
        for ev in err_events:
            if ev["httpStatus"] is None:
                del ev["httpStatus"]

        r_err = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json={"events": err_events})
        assert r_err.status_code == 200
        assert r_err.json()["acceptedCount"] == len(ALLOWED_ERROR_CATEGORIES)

        # httpStatus is rejected on non-error events; extra unknown fields remain forbidden
        bad_http_on_screen = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_bad_http_screen",
                        "eventType": "screen_viewed",
                        "installId": "inst_canon_1",
                        "sessionId": "sess_canon_1",
                        "versionCode": 68,
                        "versionName": "1.0.68",
                        "screenId": "inbox",
                        "httpStatus": 500,
                        "timestampMs": now_ms,
                    }
                ]
            },
        )
        assert bad_http_on_screen.status_code == 422

        # Every canonical performance metric + durations up to 600,000 ms accepted
        perf_events = [
            {
                "eventId": f"ev_perf_{idx:04d}",
                "eventType": "performance_metric",
                "installId": "inst_canon_1",
                "sessionId": "sess_canon_1",
                "versionCode": 68,
                "versionName": "1.0.68",
                "metricName": metric,
                "durationMs": 550_000 if idx == 0 else 150 * (idx + 1),
                "timestampMs": now_ms - (idx * 1_000),
            }
            for idx, metric in enumerate(sorted(ALLOWED_PERFORMANCE_METRICS.keys()))
        ]
        # Add 19 fast samples + 2 slow outliers (4500ms) to app_startup_ms to verify histogram p95 separation
        for k in range(19):
            perf_events.append(
                {
                    "eventId": f"ev_startup_fast_{k:02d}",
                    "eventType": "performance_metric",
                    "installId": "inst_canon_1",
                    "sessionId": "sess_canon_1",
                    "versionCode": 68,
                    "versionName": "1.0.68",
                    "metricName": "app_startup_ms",
                    "durationMs": 180,
                    "timestampMs": now_ms - 500,
                }
            )
        for s in range(2):
            perf_events.append(
                {
                    "eventId": f"ev_startup_slow_{s:02d}",
                    "eventType": "performance_metric",
                    "installId": "inst_canon_1",
                    "sessionId": "sess_canon_1",
                    "versionCode": 68,
                    "versionName": "1.0.68",
                    "metricName": "app_startup_ms",
                    "durationMs": 4_500,
                    "timestampMs": now_ms - 400 + s,
                }
            )
        r_perf = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json={"events": perf_events})
        assert r_perf.status_code == 200
        assert r_perf.json()["acceptedCount"] == len(perf_events)

        ov = client.get("/config/v1/admin/analytics/overview?range=24h").json()
        assert ov["kpis"]["totalErrorEvents"] == len(ALLOWED_ERROR_CATEGORIES)
        assert len(ov["errorBreakdown"]) == 10  # top 10 cap
        perf_by_id = {p["id"]: p for p in ov["performanceSummary"]}
        assert set(perf_by_id.keys()) == set(ALLOWED_PERFORMANCE_METRICS.keys())
        assert perf_by_id["app_startup_ms"]["count"] == 22
        assert perf_by_id["app_startup_ms"]["p95Ms"] >= 4_500
        assert perf_by_id["app_startup_ms"]["p95Ms"] > perf_by_id["app_startup_ms"]["avgMs"]
        assert perf_by_id["app_startup_ms"]["p95IsApproximate"] is True
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)


def test_analytics_ingest_requires_auth_and_allows_guest_emulator_compatibility(monkeypatch):
    import security
    from tests.test_security import _generate_rsa_jwk, _mint_appcheck_token

    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", "1")
    security.reset_jwks_cache()
    security.reset_guest_rate_limits()
    priv, jwk = _generate_rsa_jwk("kid-an")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})

    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = TestClient(api.app)

    payload = {
        "events": [
            {
                "eventId": "ev_auth_chk_1",
                "eventType": "app_session_started",
                "installId": "inst_auth_chk1",
                "sessionId": "sess_auth_chk1",
                "versionCode": 68,
                "versionName": "1.0.68",
                "timestampMs": now_ms - 1_000,
            }
        ]
    }
    try:
        # Unauthenticated rejected with 401
        assert client.post("/analytics/v1/ingest", json=payload).status_code == 401

        # Verified App Check accepted
        appcheck = _mint_appcheck_token(priv, kid="kid-an")
        r_ac = client.post(
            "/analytics/v1/ingest",
            headers={"X-Firebase-AppCheck": appcheck},
            json=payload,
        )
        assert r_ac.status_code == 200
        assert r_ac.json()["acceptedCount"] == 1

        # Anonymous Firebase guest compatibility path accepted on /analytics/v1/ingest
        monkeypatch.setattr(
            security,
            "verify_firebase_guest_id_token",
            lambda tok: {"uid": "anon-emu-1", "firebase": {"sign_in_provider": "anonymous"}},
        )
        payload2 = copy.deepcopy(payload)
        payload2["events"][0]["eventId"] = "ev_auth_chk_2"
        r_guest = client.post(
            "/analytics/v1/ingest",
            headers={"X-Firebase-Auth": "valid-guest-token"},
            json=payload2,
        )
        assert r_guest.status_code == 200
        assert r_guest.json()["acceptedCount"] == 1
    finally:
        set_analytics_repository_for_testing(None)


def test_analytics_multi_hour_session_active_buckets_cold_start_and_sanity_validation(monkeypatch, caplog):
    import logging
    from datetime import datetime, timezone

    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    # Anchor at 15:30 UTC so 14:55 -> 15:20 spans two hourly buckets
    anchor_dt = datetime(2026, 11, 27, 15, 30, 0, tzinfo=timezone.utc)
    now_ms = int(anchor_dt.timestamp() * 1000)
    t_1455 = int(datetime(2026, 11, 27, 14, 55, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_1502 = int(datetime(2026, 11, 27, 15, 2, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_1520 = int(datetime(2026, 11, 27, 15, 20, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t_1525 = int(datetime(2026, 11, 27, 15, 25, 0, tzinfo=timezone.utc).timestamp() * 1000)

    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )

        # Reject coldStart on non-session_started event
        bad_cold = client.post(
            "/analytics/v1/ingest",
            headers={"X-API-Key": "test-key"},
            json={
                "events": [
                    {
                        "eventId": "ev_bad_cold_1",
                        "eventType": "screen_viewed",
                        "installId": "inst_sess_01",
                        "sessionId": "sess_cold_bad1",
                        "versionCode": 81,
                        "versionName": "1.0.81",
                        "screenId": "inbox",
                        "coldStart": True,
                        "timestampMs": t_1502,
                    }
                ]
            },
        )
        assert bad_cold.status_code == 422

        # Continuous session starting at 14:55 (coldStart=True), opening 5 screens at 15:02, ending at 15:20,
        # plus warm foreground reopen at 15:25 (coldStart=False) with 1 screen opened
        events = [
            {
                "eventId": "ev_mh_start_1",
                "eventType": "app_session_started",
                "installId": "inst_sess_01",
                "sessionId": "sess_cont_1",
                "versionCode": 81,
                "versionName": "1.0.81",
                "coldStart": True,
                "timestampMs": t_1455,
            },
            *[
                {
                    "eventId": f"ev_mh_scrn_{idx}",
                    "eventType": "screen_viewed",
                    "installId": "inst_sess_01",
                    "sessionId": "sess_cont_1",
                    "versionCode": 81,
                    "versionName": "1.0.81",
                    "screenId": ["inbox", "movies", "collections", "downloads", "settings"][idx],
                    "timestampMs": t_1502 + (idx * 1000),
                }
                for idx in range(5)
            ],
            {
                "eventId": "ev_mh_end_1",
                "eventType": "app_session_ended",
                "installId": "inst_sess_01",
                "sessionId": "sess_cont_1",
                "versionCode": 81,
                "versionName": "1.0.81",
                "timestampMs": t_1520,
            },
            {
                "eventId": "ev_mh_start_2",
                "eventType": "app_session_started",
                "installId": "inst_sess_01",
                "sessionId": "sess_warm_2",
                "versionCode": 81,
                "versionName": "1.0.81",
                "coldStart": False,
                "timestampMs": t_1525,
            },
            {
                "eventId": "ev_mh_scrn_warm",
                "eventType": "screen_viewed",
                "installId": "inst_sess_01",
                "sessionId": "sess_warm_2",
                "versionCode": 81,
                "versionName": "1.0.81",
                "screenId": "chat",
                "timestampMs": t_1525 + 1000,
            },
        ]
        res = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json={"events": events})
        assert res.status_code == 200
        assert res.json()["acceptedCount"] == 9

        ov_24 = client.get("/config/v1/admin/analytics/overview?range=24h").json()
        by_hour = {pt["bucketLabel"]: pt for pt in ov_24["trend"]}
        assert by_hour["14:00"]["sessionsStarted"] == 1
        assert by_hour["14:00"]["sessionsActive"] == 1
        assert by_hour["15:00"]["sessionsStarted"] == 1  # only warm reopen started in 15:00
        assert by_hour["15:00"]["sessionsActive"] == 2   # both continuous (14:55-15:20) and warm (15:25+) overlap 15:00
        assert by_hour["15:00"]["screenViews"] == 6

        # Sanity validation: contradictory bucket with screens opened and 0 active sessions + 0 prior sessions is excluded & logged
        bad_repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
        bad_repo._hourly["2026-11-27T13"] = {
            "eventsCount": 10,
            "rawSignalsCount": 10,
            "sessionsStarted": 0,
            "screenViews": 10,
            "featureUses": 0,
            "errorsCount": 0,
            "screens": {"inbox": 10},
            "features": {},
            "errors": {},
            "perf": {},
            "enforcementChecks": {},
        }
        with caplog.at_level(logging.WARNING, logger="laterbox_analytics_repository"):
            sanitized = bad_repo.get_overview("24h", now_ms=now_ms)
        labels = [pt["bucketLabel"] for pt in sanitized["trend"]]
        assert "13:00" not in labels
        assert any("Excluding contradictory analytics bucket 13:00" in rec.message for rec in caplog.records)
        assert sanitized["dataQuality"]["droppedContradictoryBuckets"] == 1
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)


def test_analytics_derived_kpis_other_versions_and_data_quality(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app", auth_time=0
        )

        # Ingest 10 distinct versions (top 8 shown + 2 accounted for in otherVersionsCount)
        events = []
        for idx in range(10):
            events.append(
                {
                    "eventId": f"ev_ver_{idx:04d}",
                    "eventType": "app_session_started",
                    "installId": f"inst_ver_{idx:04d}",
                    "sessionId": f"sess_ver_{idx:04d}",
                    "versionCode": 100 + idx,
                    "versionName": f"1.0.{100 + idx}",
                    "timestampMs": now_ms - (idx * 1000),
                }
            )
        # Add 20 screen views and 2 errors on inst_ver_0000
        for s_idx in range(20):
            events.append(
                {
                    "eventId": f"ev_scr_{s_idx:04d}",
                    "eventType": "screen_viewed",
                    "installId": "inst_ver_0000",
                    "sessionId": "sess_ver_0000",
                    "versionCode": 100,
                    "versionName": "1.0.100",
                    "screenId": "movies",
                    "timestampMs": now_ms - 500,
                }
            )
        for e_idx in range(2):
            events.append(
                {
                    "eventId": f"ev_err_{e_idx:04d}",
                    "eventType": "app_error_observed",
                    "installId": "inst_ver_0000",
                    "sessionId": "sess_ver_0000",
                    "versionCode": 100,
                    "versionName": "1.0.100",
                    "errorCategory": "network_timeout",
                    "timestampMs": now_ms - 250,
                }
            )

        res = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json={"events": events})
        assert res.status_code == 200
        assert res.json()["acceptedCount"] == 32

        ov = client.get("/config/v1/admin/analytics/overview?range=7d").json()
        assert len(ov["versionDistribution"]) == 8
        assert ov["otherVersionsCount"] == 2
        assert ov["otherVersionsSharePercent"] == 20.0
        assert ov["kpis"]["stickinessPercent"] == 100.0
        assert ov["kpis"]["screensPerSession"] == 2.0
        assert ov["kpis"]["errorRatePercent"] == round((2 / 32) * 100.0, 2)
        assert ov["kpis"]["peakSessionsActive"] == 10

        dq = ov["dataQuality"]
        assert dq["windowSemantics"] == "utc_calendar_days"
        assert dq["versionCoveragePercent"] == 100.0
        assert dq["missingVersionInstalls"] == 0
        assert dq["droppedContradictoryBuckets"] == 0
        assert dq["truncated"] == {"liveSessions": False, "installs": False, "sessionWindows": False}

        ov24 = client.get("/config/v1/admin/analytics/overview?range=24h&refresh=true").json()
        assert ov24["dataQuality"]["windowSemantics"] == "rolling_24h_hourly"
        assert ov24["dataQuality"]["cacheStatus"] == "bypass"
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)





