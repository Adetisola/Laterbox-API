"""Regression tests for Dec 31 audit fixes across Gateway, EI v3, Analytics, Status, Geo, Security, Updates, and Metadata."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import api
import metadata_enrichment
import security
import updates
from analytics import geo as analytics_geo
from analytics.repository import FirestoreAnalyticsRepository, set_analytics_repository_for_testing
from config import service as config_service
from ei.v3_repository import EiV3Repository
from gateway.models import GatewayError, GatewayErrorKind, GatewayRequestOptions, TaskPriority
from gateway.service import ModelGateway
from gateway.usage import UsageLedger
from status_monitoring import models as status_models
from status_monitoring.models import ServiceCheckResult, StatusCheckRun
from status_monitoring.repository import _assemble_overview_response


def test_gateway_daily_exhausted_model_extends_cooldown_and_handles_sqlite_error(monkeypatch):
    gw = ModelGateway()
    gw.usage = UsageLedger(":memory:")
    policy = gw.get_policy()
    # Record 20 attempts for a 20-RPD model so dailyLimit is met
    for _ in range(20):
        gw.usage.admit("gemini-3.8-flash", "homepage_composition", background=False)

    err = GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "quota exceeded", status_code=429, retryable=True)
    gw._record_failure("gemini-3.8-flash", err, policy, task="homepage_composition")
    rem = gw._model_open_until["gemini-3.8-flash"] - time.monotonic()
    assert rem >= 3590.0

    # get_metrics_snapshot must not crash when SQLite usage ledger is locked
    def _boom():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(gw.usage, "summary", _boom)
    snap = gw.get_metrics_snapshot()
    assert snap["modelUsageToday"] == {}


def test_ei_recent_events_cache_uses_lru_not_clear():
    repo = EiV3Repository()
    assert hasattr(repo._recent_events_cache, "move_to_end")


def test_analytics_ingest_partial_batch_accepts_valid_events(monkeypatch):
    repo = FirestoreAnalyticsRepository(prefix="test")
    set_analytics_repository_for_testing(repo)
    monkeypatch.setattr(security, "require_api_auth", lambda: None)
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    monkeypatch.setattr("storage.sqlite_firestore.is_sqlite_backend_enabled", lambda: True)
    now_ms = int(time.time() * 1000)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    try:
        client = TestClient(api.app)
        resp = client.post(
            "/analytics/v1/ingest",
            json={
                "events": [
                    {
                        "eventId": "ev_good_0001",
                        "eventType": "screen_viewed",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 236,
                        "versionName": "1.1.0",
                        "timestampMs": now_ms,
                        "localDay": today,
                        "screenId": "movies",
                    },
                    {
                        "eventId": "ev_bad_0002",
                        "eventType": "screen_viewed",
                        "installId": "inst_11111111",
                        "sessionId": "sess_11111111",
                        "versionCode": 236,
                        "versionName": "1.1.0",
                        "timestampMs": now_ms,
                        "localDay": "2020-01-01",
                        "screenId": "movies",
                    },
                ]
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["acceptedCount"] == 1
        assert body["rejectedCount"] == 1
    finally:
        api.app.dependency_overrides.pop(security.require_api_auth, None)


def test_account_allowed_routes_includes_assistant_endpoints_while_guest_excludes_them():
    for path in (
        ("POST", "/ai/v1/titles/generate"),
        ("POST", "/ai/v1/chat/action-result"),
        ("POST", "/ai/v1/capabilities/evaluate"),
    ):
        assert path in security.ACCOUNT_ALLOWED_ROUTES
        assert path not in security.GUEST_ALLOWED_ROUTES


def test_movie_runtime_lookup_item_coerces_invalid_year_and_ignores_extra():
    item = api.MovieRuntimeLookupItem.model_validate(
        {
            "subject_id": "12345",
            "title": "A" * 400,
            "release_year": 0,
            "tmdb_id": -5,
            "subject_type": 999,
            "extra_client_field": "ignored",
        }
    )
    assert item.subject_id == "12345"
    assert item.title == "A" * 300
    assert item.release_year is None
    assert item.tmdb_id is None
    assert item.subject_type is None


def test_status_monitoring_not_stale_between_15m_cron_ticks():
    now_ms = int(time.time() * 1000)
    twelve_min_ago = now_ms - (12 * 60 * 1000)
    run = StatusCheckRun(
        runId="r1",
        checkedAtMs=twelve_min_ago,
        checkedAtIso=datetime.fromtimestamp(twelve_min_ago / 1000, tz=timezone.utc).isoformat(),
        overallStatus="operational",
        services={
            "core_api": ServiceCheckResult(
                serviceId="core_api",
                status="operational",
                rawStatus="operational",
                checkedAtMs=twelve_min_ago,
                diagnostic="ok",
            )
        },
    )
    ov = _assemble_overview_response(
        range_key="24h",
        now_ms=now_ms,
        latest_run=run,
        slots=[],
        incidents=[],
        last_refresh_at_ms=twelve_min_ago,
    )
    assert ov["monitoringIntervalSeconds"] == 900
    assert ov["isStale"] is False
    assert ov["overallStatus"] == "operational"


def test_geo_location_source_reflects_deployment_provider(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("LATERBOX_TRUST_CLOUDFLARE_HEADERS", raising=False)
    monkeypatch.setattr(analytics_geo, "_get_mmdb_reader", lambda: object())
    assert analytics_geo.resolve_active_geo_location_source() == analytics_geo.GEO_LOCATION_SOURCE_MMDB

    monkeypatch.setattr(analytics_geo, "_get_mmdb_reader", lambda: None)
    assert analytics_geo.resolve_active_geo_location_source() == "unconfigured"

    monkeypatch.setenv("VERCEL", "1")
    assert analytics_geo.resolve_active_geo_location_source() == analytics_geo.GEO_LOCATION_SOURCE


def test_updates_recommendation_preserves_last_known_good_on_transient_error(monkeypatch):
    updates.reset_update_caches()
    calls = {"n": 0}

    def _fake_latest(repo):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "tag_name": "v1.2.0",
                "draft": False,
                "prerelease": False,
                "assets": [{"name": "laterbox-v1.2.0.apk", "id": 1}],
            }, {}
        raise updates._UpdateUpstreamError(502, "upstream_error", "github 502")

    monkeypatch.setattr(updates, "_get_latest_release_cached", _fake_latest)
    monkeypatch.setattr(updates, "_resolve_release_version_code", lambda repo, rel: 240)

    first = updates.get_latest_production_recommendation()
    assert first == (240, "v1.2.0")

    # Expire the 60s fresh window while keeping last-known-good warm
    repo = updates._get_repo_slug("public")
    with updates._state_lock:
        _, rec, good_at, good_rec = updates._recommendation_cache[repo]
        updates._recommendation_cache[repo] = (time.monotonic() - 1.0, rec, good_at, good_rec)

    second = updates.get_latest_production_recommendation()
    assert second == (240, "v1.2.0")


def test_notices_payload_does_not_call_github_recommendation(monkeypatch):
    from config.models import ConfigPayload, PublishedConfigRecord

    called = {"count": 0}

    def _boom():
        called["count"] += 1
        raise AssertionError("notices payload should not fetch release recommendations")

    doc = ConfigPayload()
    doc.versionPolicy.enforcementMode = "monitor"
    doc.versionPolicy.recommendLatestRelease = True
    rec = PublishedConfigRecord(
        revision=5,
        etag='"rev-5"',
        publishedAt="2026-12-31T00:00:00Z",
        publishedByEmail="test@laterbox.xyz",
        config=doc,
    )
    monkeypatch.setattr(config_service, "get_published_cached", lambda **kw: (rec, "hit"))
    monkeypatch.setattr(updates, "get_latest_production_recommendation", _boom)
    body, _etag, _cache = config_service.build_client_notices_payload(force_refresh=True)
    assert "screenNotices" in body
    assert called["count"] == 0


def test_wikidata_helpers_handle_null_claim_lists():
    assert metadata_enrichment._wikidata_has_screen_occupation({"P106": None}) is False
    assert metadata_enrichment._wikidata_has_screen_occupation(None) is False
    assert metadata_enrichment._wikidata_claim({"P569": None}, "P569") is None
    assert metadata_enrichment._wikidata_claim(None, "P569") is None
