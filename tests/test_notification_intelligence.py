"""Tests for Notification Intelligence remote config, telemetry ingestion, dedupe, and Control Centre overview."""

from __future__ import annotations

import time
from fastapi.testclient import TestClient

import api
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
from config.validation import compute_config_diff, validate_config_payload
from notifications_intel.repository import (
    InMemoryNotificationsRepository,
    set_notifications_repository_for_testing,
)
from tests.test_security import _generate_rsa_jwk, _mint_appcheck_token


def _setup_appcheck(monkeypatch) -> str:
    security_mod = __import__("security")
    security_mod.reset_jwks_cache()
    priv, jwk = _generate_rsa_jwk("kid-notif")
    monkeypatch.setattr(security_mod, "_fetch_appcheck_jwks", lambda: {"keys": [jwk]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    return _mint_appcheck_token(priv, kid="kid-notif")


def test_notification_intelligence_config_exposed_validated_and_diffed(monkeypatch):
    appcheck = _setup_appcheck(monkeypatch)
    repo = InMemoryConfigRepository()
    config_auth.reset_auth_state()
    config_service.set_config_repository_for_testing(repo)
    try:
        base = default_config_payload()
        candidate_raw = base.model_dump(mode="json")
        candidate_raw["notifications"]["globalPaused"] = True
        candidate_raw["notifications"]["pausedReason"] = "Emergency quiet pause"
        candidate_raw["notifications"]["defaultDailyTier3Cap"] = 1
        candidate_raw["notifications"]["minRelevanceThreshold"] = 0.65
        candidate_raw["notifications"]["categoryWeights"]["movies_tv"] = 1.4

        validated, errs = validate_config_payload(candidate_raw)
        assert not errs and validated is not None
        diff = compute_config_diff(base, validated)
        assert any(line.startswith("notifications:") for line in diff)

        # Reject unsafe markup in pausedReason
        bad_raw = base.model_dump(mode="json")
        bad_raw["notifications"]["pausedReason"] = "<script>alert(1)</script>"
        bad_model, bad_errs = validate_config_payload(bad_raw)
        assert bad_model is None
        assert any(e["field"] == "notifications.pausedReason" for e in bad_errs)

        repo.publish_draft(
            expected_base_revision=0,
            summary="Update notification intelligence policy",
            actor=AdminPrincipal(uid="admin-1", email="admin@laterbox.app"),
            config=validated,
        )
        config_service.reset_config_cache()

        client = TestClient(api.app)
        resp = client.get(
            "/config/v1/published?versionCode=228",
            headers={"X-Firebase-AppCheck": appcheck},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "notifications" in body
        assert body["notifications"]["globalPaused"] is True
        assert body["notifications"]["pausedReason"] == "Emergency quiet pause"
        assert body["notifications"]["defaultDailyTier3Cap"] == 1
        assert body["notifications"]["minRelevanceThreshold"] == 0.65
        assert body["notifications"]["categoryWeights"]["movies_tv"] == 1.4
    finally:
        config_service.set_config_repository_for_testing(None)


def test_notification_events_ingest_dedupe_and_admin_overview(monkeypatch):
    appcheck = _setup_appcheck(monkeypatch)
    cfg_repo = InMemoryConfigRepository()
    notif_repo = InMemoryNotificationsRepository()
    config_auth.reset_auth_state()
    config_service.set_config_repository_for_testing(cfg_repo)
    set_notifications_repository_for_testing(notif_repo)
    api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
        uid="admin-1", email="admin@laterbox.app"
    )
    now_ms = int(time.time() * 1000)
    client = TestClient(api.app)

    try:
        ingest_resp = client.post(
            "/notifications/v1/events",
            headers={"X-Firebase-AppCheck": appcheck},
            json={
                "events": [
                    {
                        "eventId": "notif_ev_001",
                        "installId": "inst_abc1234",
                        "versionCode": 228,
                        "domain": "movies_tv",
                        "category": "movies_resume",
                        "tier": 3,
                        "outcome": "posted",
                        "relevanceScore": 0.82,
                        "fatigueScore": 0.15,
                        "localHour": 20,
                        "explanation": "unfinished_progress",
                        "timestampMs": now_ms - 5_000,
                    },
                    {
                        "eventId": "notif_ev_002",
                        "installId": "inst_abc1234",
                        "versionCode": 228,
                        "domain": "movies_tv",
                        "category": "movies_resume",
                        "tier": 3,
                        "outcome": "opened",
                        "relevanceScore": 0.82,
                        "localHour": 20,
                        "explanation": "user_tapped_notification",
                        "timestampMs": now_ms - 4_000,
                    },
                    {
                        "eventId": "notif_ev_003",
                        "installId": "inst_abc1234",
                        "versionCode": 228,
                        "domain": "movies_tv",
                        "category": "movies_watchlist_nudge",
                        "tier": 3,
                        "outcome": "suppressed",
                        "suppressionReason": "fatigue_cap",
                        "relevanceScore": 0.41,
                        "fatigueScore": 0.88,
                        "localHour": 14,
                        "explanation": "daily_tier3_cap_reached",
                        "timestampMs": now_ms - 3_000,
                    },
                    {
                        "eventId": "notif_ev_004",
                        "installId": "inst_abc1234",
                        "versionCode": 228,
                        "domain": "inbox",
                        "category": "inbox_smart_digest",
                        "tier": 3,
                        "outcome": "dismissed",
                        "relevanceScore": 0.55,
                        "localHour": 19,
                        "explanation": "user_swiped_dismiss",
                        "timestampMs": now_ms - 2_000,
                    },
                ]
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["acceptedCount"] == 4
        assert ingest_resp.json()["skippedDuplicates"] == 0

        # Duplicate batch retry does not double-count
        dup_resp = client.post(
            "/notifications/v1/events",
            headers={"X-Firebase-AppCheck": appcheck},
            json={
                "events": [
                    {
                        "eventId": "notif_ev_001",
                        "installId": "inst_abc1234",
                        "versionCode": 228,
                        "domain": "movies_tv",
                        "category": "movies_resume",
                        "tier": 3,
                        "outcome": "posted",
                        "timestampMs": now_ms - 5_000,
                    }
                ]
            },
        )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["acceptedCount"] == 0
        assert dup_resp.json()["skippedDuplicates"] == 1

        overview_resp = client.get("/config/v1/admin/notifications/overview?range=7d")
        assert overview_resp.status_code == 200
        overview = overview_resp.json()
        assert overview["totals"]["posted"] == 1
        assert overview["totals"]["opened"] == 1
        assert overview["totals"]["dismissed"] == 1
        assert overview["totals"]["suppressed"] == 1
        assert overview["totals"]["openRate"] == 1.0
        assert overview["suppressionBreakdown"] == [{"reason": "fatigue_cap", "count": 1}]
        assert overview["hourlyPerformance"][20]["opened"] == 1
        assert overview["globalPaused"] is False
        assert overview["policy"]["defaultDailyTier3Cap"] == 2
        movies_dom = next(d for d in overview["byDomain"] if d["domain"] == "movies_tv")
        assert movies_dom["posted"] == 1
        assert movies_dom["opened"] == 1
        assert movies_dom["suppressed"] == 1
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_notifications_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)


def test_notification_events_require_api_auth_and_overview_requires_admin(monkeypatch):
    _setup_appcheck(monkeypatch)
    set_notifications_repository_for_testing(InMemoryNotificationsRepository())
    client = TestClient(api.app)
    try:
        r1 = client.post(
            "/notifications/v1/events",
            json={
                "events": [
                    {
                        "eventId": "notif_ev_unauth",
                        "installId": "inst_unauth",
                        "domain": "movies_tv",
                        "category": "movies_resume",
                        "tier": 3,
                        "outcome": "posted",
                        "timestampMs": int(time.time() * 1000),
                    }
                ]
            },
        )
        assert r1.status_code in (401, 403)

        r2 = client.get("/config/v1/admin/notifications/overview")
        assert r2.status_code in (401, 403)
    finally:
        set_notifications_repository_for_testing(None)
