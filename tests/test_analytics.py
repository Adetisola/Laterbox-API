"""Tests for first-party anonymous analytics ingestion, 5-min live window, offline replay safety, and admin overview."""

from __future__ import annotations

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
        assert ov24["kpis"]["totalErrors"] == 1
        assert ov24["topScreens"][0]["id"] == "player"
        assert ov24["errorsByCategory"][0]["id"] == "network_timeout"
        assert ov24["performanceMetrics"][0]["id"] == "player_first_frame_ms"
        assert ov24["performanceMetrics"][0]["avgDurationMs"] == 420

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



