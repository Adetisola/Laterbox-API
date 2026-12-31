"""Regression tests for Dec 31 audit fixes across Gateway, EI v3, Analytics, Status, Geo, Security, Updates, and Metadata."""

from __future__ import annotations

import asyncio
import sqlite3
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api
import metadata_enrichment
import security
import updates
from analytics import geo as analytics_geo
from analytics import repository as analytics_repository
from analytics.repository import FirestoreAnalyticsRepository, set_analytics_repository_for_testing
from config import service as config_service
from config.models import AnalyticsControlConfig
from ei.v3_models import UserUnderstandingProfileV3
from ei.v3_repository import EiV3Repository
from ei.v3_understanding import synthesize_user_understanding_v3
from gateway.models import GatewayError, GatewayErrorKind, GatewayRequestOptions, TaskPriority
from gateway.service import ModelGateway
from gateway.usage import UsageLedger
from status_monitoring import models as status_models
from status_monitoring.models import ServiceCheckResult, StatusCheckRun
from status_monitoring.repository import _assemble_overview_response
from storage.sqlite_firestore import SqliteFirestoreClient


def test_gateway_daily_exhausted_model_extends_cooldown_and_handles_sqlite_error(monkeypatch):
    gw = ModelGateway()
    gw.usage = UsageLedger(":memory:")
    policy = gw.get_policy()
    # Record 20 attempts for a 20-RPD model so dailyLimit is met
    for _ in range(20):
        gw.usage.admit("gemini-3.8-flash", "homepage_composition", background=False)

    monkeypatch.setattr(gw, "_seconds_until_pacific_midnight", lambda now_utc=None: 900.0)
    err = GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "quota exceeded", status_code=429, retryable=True)
    gw._record_failure("gemini-3.8-flash", err, policy, task="homepage_composition")
    rem = gw._model_open_until["gemini-3.8-flash"] - time.monotonic()
    assert 890.0 <= rem <= 905.0

    # get_metrics_snapshot must not crash when SQLite usage ledger is locked
    def _boom():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(gw.usage, "summary", _boom)
    snap = gw.get_metrics_snapshot()
    assert snap["modelUsageToday"] == {}


def test_gateway_seconds_until_pacific_midnight_near_midnight_and_dst():
    gw = ModelGateway()

    # Near midnight (< 1h remaining): 2026-12-31 23:45:00 PST -> 2027-01-01 07:45:00 UTC
    near_midnight_utc = datetime(2027, 1, 1, 7, 45, 0, tzinfo=timezone.utc)
    assert gw._seconds_until_pacific_midnight(near_midnight_utc) == pytest.approx(900.0)

    # Exact midnight edge clamps to tiny positive floor (1.0s)
    sub_second_utc = datetime(2027, 1, 1, 7, 59, 59, 500_000, tzinfo=timezone.utc)
    assert gw._seconds_until_pacific_midnight(sub_second_utc) == pytest.approx(1.0)

    # DST spring-forward: 2026-03-08 00:30:00 PST (08:30 UTC) -> 2026-03-09 00:00:00 PDT (07:00 UTC) = 22.5h
    spring_forward_utc = datetime(2026, 3, 8, 8, 30, 0, tzinfo=timezone.utc)
    assert gw._seconds_until_pacific_midnight(spring_forward_utc) == pytest.approx(22.5 * 3600.0)

    # DST fall-back: 2026-11-01 00:30:00 PDT (07:30 UTC) -> 2026-11-02 00:00:00 PST (08:00 UTC) = 24.5h
    fall_back_utc = datetime(2026, 11, 1, 7, 30, 0, tzinfo=timezone.utc)
    assert gw._seconds_until_pacific_midnight(fall_back_utc) == pytest.approx(24.5 * 3600.0)


def test_ei_recent_events_cache_uses_lru_not_clear():
    repo = EiV3Repository()
    repo._require_db = lambda: object()
    collection = MagicMock()
    collection.order_by.return_value.limit.return_value.stream.return_value = []
    repo._events_col = lambda db, scope: collection
    for i in range(512):
        repo.list_recent_events(f"scope:{i}")
    repo.list_recent_events("scope:0")
    repo.list_recent_events("scope:512")
    assert len(repo._recent_events_cache) == 512
    assert ("scope:0", 120) in repo._recent_events_cache
    assert ("scope:1", 120) not in repo._recent_events_cache
    assert all((f"scope:{i}", 120) in repo._recent_events_cache for i in range(2, 513))


def test_ei_v3_paused_shortcuts_only_clean_profiles():
    now_ms = int(time.time() * 1000)
    gw_mock = MagicMock()
    gw_mock.get_policy.return_value = MagicMock(
        globalPaused=True,
        eiV3Enabled=True,
        userUnderstandingRefreshIntervalSec=3600,
    )

    dirty_repo = MagicMock()
    dirty_repo.get_consent.return_value = MagicMock(cloudPersonalizationConsent=True)
    dirty_repo.get_profile.return_value = UserUnderstandingProfileV3(
        scopeKey="user:dirty_paused",
        consentActive=True,
        dirty=True,
        dirtySignalCount=1,
        lastSignalAtMs=now_ms - 10_000,
        lastSynthesizedAtMs=now_ms - 60_000,
        updatedAtMs=now_ms - 5_000,
    )
    dirty_repo.list_recent_events.return_value = []
    dirty_repo.save_profile.side_effect = lambda sk, p, **kw: p

    clean_repo = MagicMock()
    clean_repo.get_consent.return_value = MagicMock(cloudPersonalizationConsent=True)
    clean_repo.get_profile.return_value = UserUnderstandingProfileV3(
        scopeKey="user:clean_paused",
        consentActive=True,
        dirty=False,
        dirtySignalCount=0,
        lastSignalAtMs=now_ms - 10_000,
        lastSynthesizedAtMs=now_ms - 60_000,
        updatedAtMs=now_ms - 5_000,
    )

    with patch("ei.v3_understanding.get_model_gateway", return_value=gw_mock):
        with patch("ei.v3_understanding.get_ei_v3_repository", return_value=dirty_repo):
            asyncio.run(synthesize_user_understanding_v3("user:dirty_paused", force_cloud=False))
        with patch("ei.v3_understanding.get_ei_v3_repository", return_value=clean_repo):
            asyncio.run(synthesize_user_understanding_v3("user:clean_paused", force_cloud=False))

    dirty_repo.list_recent_events.assert_called_once()
    clean_repo.list_recent_events.assert_not_called()


def test_analytics_ingest_partial_batch_accepts_valid_events(tmp_path, monkeypatch):
    db = SqliteFirestoreClient(str(tmp_path / "analytics_partial.db"))
    repo = FirestoreAnalyticsRepository(prefix="test")
    monkeypatch.setattr(repo, "_db", lambda: db)
    prev_repo = analytics_repository._analytics_repository
    _sentinel = object()
    prev_override = api.app.dependency_overrides.get(security.require_api_auth, _sentinel)
    set_analytics_repository_for_testing(repo)
    monkeypatch.setattr(security, "require_api_auth", lambda: None)
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    monkeypatch.setattr("storage.sqlite_firestore.is_sqlite_backend_enabled", lambda: True)
    monkeypatch.setattr(
        config_service,
        "get_authoritative_analytics_control_for_ingest",
        lambda: AnalyticsControlConfig(collectionEnabled=True),
    )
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
                    None,
                    "not-an-object",
                    ["nested-list"],
                ]
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["acceptedCount"] == 1
        assert body["rejectedCount"] == 4

        all_bad_resp = client.post(
            "/analytics/v1/ingest",
            json={"events": [None, "bad", 42]},
        )
        assert all_bad_resp.status_code == 422
        assert all_bad_resp.json()["detail"]["rejectedCount"] == 3
    finally:
        set_analytics_repository_for_testing(prev_repo)
        if prev_override is _sentinel:
            api.app.dependency_overrides.pop(security.require_api_auth, None)
        else:
            api.app.dependency_overrides[security.require_api_auth] = prev_override
        db.close()


def test_account_allowed_routes_includes_assistant_endpoints_while_guest_excludes_them():
    for path in (
        ("POST", "/ai/v1/titles/generate"),
        ("POST", "/ai/v1/chat/action-result"),
        ("POST", "/ai/v1/capabilities/evaluate"),
    ):
        assert path in security.ACCOUNT_ALLOWED_ROUTES
        assert path not in security.GUEST_ALLOWED_ROUTES


def test_movie_runtime_lookup_item_coerces_invalid_fields_and_forbids_extra():
    item = api.MovieRuntimeLookupItem.model_validate(
        {
            "subject_id": "12345",
            "title": "A" * 400,
            "release_year": 0,
            "tmdb_id": -5,
            "subject_type": 999,
        }
    )
    assert item.subject_id == "12345"
    assert item.title == "A" * 300
    assert item.release_year is None
    assert item.tmdb_id is None
    assert item.subject_type is None

    with pytest.raises(ValidationError):
        api.MovieRuntimeLookupItem.model_validate(
            {
                "subject_id": "12345",
                "extra_client_field": "rejected",
            }
        )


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
    assert "data >45m stale" in ov["severityRules"]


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


@pytest.mark.parametrize("first_call", ["notices", "published"])
def test_notices_and_published_payload_do_not_share_cache_when_recommendation_none(monkeypatch, first_call):
    from config.models import ConfigPayload, PublishedConfigRecord

    doc = ConfigPayload()
    doc.versionPolicy.enforcementMode = "monitor"
    doc.versionPolicy.recommendLatestRelease = True
    doc.versionPolicy.recommendedVersionCode = 999
    doc.versionPolicy.recommendedTag = "v9.9.9"
    doc.versionPolicy.updateMessage = "Configured message"
    rec = PublishedConfigRecord(
        revision=42,
        etag='"rev-42"',
        publishedAt="2026-12-31T00:00:00Z",
        publishedByEmail="test@laterbox.xyz",
        config=doc,
    )
    monkeypatch.setattr(config_service, "get_published_cached", lambda **kw: (rec, "hit"))
    rec_calls = {"count": 0}

    def _no_release():
        rec_calls["count"] += 1
        return None

    monkeypatch.setattr(updates, "get_latest_production_recommendation", _no_release)
    with config_service._state_lock:
        saved_cache = dict(config_service._client_payload_cache)
        config_service._client_payload_cache.clear()
    try:
        if first_call == "notices":
            notices_body, _etag_n, _ = config_service.build_client_published_payload(
                include_version_recommendation=False
            )
            assert rec_calls["count"] == 0
            published_body, _etag_p, _ = config_service.build_client_published_payload(
                include_version_recommendation=True
            )
            assert rec_calls["count"] == 1
        else:
            published_body, _etag_p, _ = config_service.build_client_published_payload(
                include_version_recommendation=True
            )
            assert rec_calls["count"] == 1
            notices_body, _etag_n, _ = config_service.build_client_published_payload(
                include_version_recommendation=False
            )
            assert rec_calls["count"] == 1

        assert notices_body["versionPolicy"]["recommendedVersionCode"] == 999
        assert notices_body["versionPolicy"]["recommendedTag"] == "v9.9.9"
        assert notices_body["versionPolicy"]["updateMessage"] == "Configured message"

        assert published_body["versionPolicy"]["recommendedVersionCode"] == 0
        assert published_body["versionPolicy"]["recommendedTag"] == ""
        assert published_body["versionPolicy"]["updateMessage"] == ""
    finally:
        with config_service._state_lock:
            config_service._client_payload_cache.clear()
            config_service._client_payload_cache.update(saved_cache)


def test_wikidata_helpers_handle_null_claim_lists():
    assert metadata_enrichment._wikidata_has_screen_occupation({"P106": None}) is False
    assert metadata_enrichment._wikidata_has_screen_occupation(None) is False
    assert metadata_enrichment._wikidata_claim({"P569": None}, "P569") is None
    assert metadata_enrichment._wikidata_claim(None, "P569") is None


@pytest.mark.parametrize("task,module", [
    ("homepage_composition", "ei.v3_composer"),
    ("recommendation_reasoning", "ei.recommendations"),
])
def test_interactive_understanding_tasks_enforce_wall_deadline(monkeypatch, task, module):
    import inspect
    import importlib

    source = inspect.getsource(importlib.import_module(module))
    assert f'task="{task}",\n                        priority=TaskPriority.USER_UNDERSTANDING,\n                        enforceWallClockDeadline=True' in source
    adapter = MagicMock()
    adapter.is_configured.return_value = True
    gw = ModelGateway(adapter=adapter)
    observed = []

    async def timeout_wait(awaitable, timeout):
        observed.append(timeout)
        awaitable.close()
        raise asyncio.TimeoutError()

    monkeypatch.setattr("gateway.service.asyncio.wait_for", timeout_wait)
    with pytest.raises(GatewayError) as exc:
        asyncio.run(gw.generate_structured(
            options=GatewayRequestOptions(task=task, priority=TaskPriority.USER_UNDERSTANDING,
                                          enforceWallClockDeadline=True),
            contents=[],
        ))
    assert exc.value.kind == GatewayErrorKind.TIMEOUT
    assert len(observed) == 1 and observed[0] > 0


@pytest.mark.parametrize("error,status", [
    (GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "budget", status_code=429), 429),
    (RuntimeError("database failure"), 503),
])
def test_tts_budget_check_fails_closed_and_reuses_policy(monkeypatch, error, status):
    import gateway
    from ai import tts

    tts.reset_tts_cache()
    policy = MagicMock(globalPaused=False, disabledModels=[])
    gw = MagicMock()
    gw.get_policy.return_value = policy
    gw._check_gate_and_budget.side_effect = error
    monkeypatch.setattr(gateway, "get_model_gateway", lambda: gw)
    monkeypatch.setattr(tts.security, "resolve_ei_identity", lambda request: MagicMock(scope_key="test:budget"))
    monkeypatch.setattr(tts, "_allow_tts_request", lambda *args: True)
    monkeypatch.setattr(tts.titles, "get_gemini_api_key", lambda: "test-key")
    result = asyncio.run(tts.post_assistant_tts(MagicMock(), tts.AssistantTtsRequest(text="budget check")))
    assert result.status_code == status
    gw.get_policy.assert_called_once_with()
    assert gw._check_gate_and_budget.call_args.args[1] is policy


def test_updates_no_release_clears_last_good_before_upstream_failure(monkeypatch):
    updates.reset_update_caches()
    release = {"tag_name": "v1.2.0", "draft": False, "prerelease": False,
               "assets": [{"name": "laterbox.apk", "id": 1}]}
    releases = iter([(release, {}), ({**release, "prerelease": True}, {}),
                     updates._UpdateUpstreamError(502, "upstream_error", "github 502")])

    def latest(repo):
        value = next(releases)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(updates, "_get_latest_release_cached", latest)
    monkeypatch.setattr(updates, "_resolve_release_version_code", lambda repo, rel: 240)
    repo = updates._get_repo_slug("public")

    def expire():
        with updates._state_lock:
            _, rec, good_at, good_rec = updates._recommendation_cache[repo]
            updates._recommendation_cache[repo] = (time.monotonic() - 1, rec, good_at, good_rec)

    assert updates.get_latest_production_recommendation() == (240, "v1.2.0")
    expire()
    assert updates.get_latest_production_recommendation() is None
    assert updates._recommendation_cache[repo][2:] == (0.0, None)
    expire()
    assert updates.get_latest_production_recommendation() is None


def test_recommendation_stale_release_status_preserves_original_last_good_timestamp(monkeypatch):
    import updates

    repo = "owner/stale-rec"
    updates._recommendation_cache.clear()
    monkeypatch.setattr(updates, "_get_repo_slug", lambda _channel="public": repo)
    monkeypatch.setattr(updates, "_resolve_release_version_code", lambda _repo, _rel: 245)

    valid_rel = {
        "tag_name": "v1.2.5",
        "draft": False,
        "prerelease": False,
        "assets": [{"name": "Laterbox-v1.2.5.apk"}],
    }
    state = {"status": "fresh", "now": 1000.0}
    monkeypatch.setattr(updates, "_get_latest_release_cached", lambda _repo: (valid_rel, state["status"]))
    monkeypatch.setattr(updates.time, "monotonic", lambda: state["now"])

    assert updates.get_latest_production_recommendation() == (245, "v1.2.5")
    assert updates._recommendation_cache[repo][2] == 1000.0

    # Stale upstream response within 1h keeps original last_good_at (1000.0), not resetting to 1600.0
    state["status"] = "stale"
    state["now"] = 1600.0
    assert updates.get_latest_production_recommendation() == (245, "v1.2.5")
    assert updates._recommendation_cache[repo][2] == 1000.0

    # Past 1h from original fresh timestamp (1000.0 + 3601.0), stale response must stop serving LKG
    state["now"] = 4601.0
    assert updates.get_latest_production_recommendation() is None


def test_movie_runtime_lookup_item_normalizes_non_finite_floats():
    import api

    item = api.MovieRuntimeLookupItem(
        subject_id="mb_inf",
        release_year=float("inf"),
        tmdb_id=float("-inf"),
        subject_type=float("nan"),
    )
    assert item.release_year is None
    assert item.tmdb_id is None
    assert item.subject_type is None
