"""Regression tests for the Jan 2 platform audit fixes across Laterbox-API."""

from __future__ import annotations

import asyncio
import time
import types
from typing import Any, Dict, List

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api as api_module
import inbox_resolver
import security
from analytics.models import AnalyticsEventInput
from analytics.repository import InMemoryAnalyticsRepository
from config import auth as config_auth
from config.models import IntelligenceGatewayControlConfig
from ei import v3_ingestion
from ei.v3_models import AdminCatalogSyncRequestV3
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from gateway.models import GatewayErrorKind
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import InMemoryNotificationsRepository
from status_monitoring import checker as status_checker
from storage.sqlite_firestore import SqliteFirestoreClient
from watch_party import repository as wp_repo_mod
from watch_party.repository import WatchPartyError, WatchPartyRepository


def test_ei_catalog_sync_time_budget_checkpoint_updates_freshness_without_error(monkeypatch):
    monkeypatch.setenv("LATERBOX_EI_REQUIRE_PERSISTENT_STORAGE", "false")
    v3_ingestion.reset_ingestion_state_for_testing()
    repo = reset_ei_v3_repository_for_testing(EiV3Repository())
    monkeypatch.setattr(v3_ingestion, "get_ei_v3_repository", lambda: repo)

    async def fake_home():
        return {"items": [{"subjectId": "h1", "title": "Home Title", "subjectType": 1, "genre": "Drama"}]}

    async def fake_filter(channel_id: int, page: int, per_page: int, sort: str, genre=None):
        await asyncio.sleep(0.25)
        return {
            "items": [{"subject_id": f"m_{page}", "title": f"Movie {page}", "subject_type": 1}],
            "has_more": True,
        }

    resp = asyncio.run(
        v3_ingestion.run_catalog_sync_cycle(
            AdminCatalogSyncRequestV3(
                maxPages=5,
                maxHydrateItems=0,
                runEnrichment=False,
                runEmbeddings=False,
                verifyStreams=False,
            ),
            fetch_home=fake_home,
            fetch_filter=fake_filter,
            time_budget_sec=3.7,
        )
    )
    assert resp.pagesProcessed >= 1
    assert resp.stoppedEarlyReason == "time_budget"
    assert resp.status.status == "PARTIAL"
    assert resp.status.lastError == ""
    assert resp.status.lastSuccessfulSyncAtMs is not None and resp.status.lastSuccessfulSyncAtMs > 0


def test_status_checker_streaming_resolution_diagnostic_includes_client_telemetry():
    analytics_ov = {
        "windowHours": 2,
        "kpis": {"totalEvents": 100},
        "errorBreakdown": [{"id": "stream_resolution_failed", "count": 1}],
        "performanceSummary": [
            {"id": "stream_resolve_ms", "count": 29, "avgMs": 2347},
            {"id": "player_first_frame_ms", "count": 20, "avgMs": 1400},
        ],
        "topFeatures": [],
    }
    run = status_checker.run_status_check(
        prev_streaks={},
        maintenance_state=(False, "none"),
        analytics_overview=analytics_ov,
        traffic_overview={"storageMode": "sqlite", "summary": {"totalRequests": 50, "serverErrorRequests": 0}, "services": []},
        firestore_telemetry_snapshot={"mode": "sqlite"},
        catalogue_probe_fn=lambda: (True, 120, "Catalogue operational.", None, "12345"),
        search_probe_fn=lambda: (True, 110, "Search operational.", None),
        firestore_probe_fn=lambda: (True, 4, "SQLite healthy.", None),
        stream_probe_fn=lambda _sid: (
            (True, 0, "Synthetic stream resolution returned 5 candidate(s) (0ms).", None),
            (True, 90, "CDN reachable.", None),
        ),
        auth_ready_fn=lambda: (True, "Auth ready."),
    )
    sr = run.services["streaming_resolution"]
    assert sr.latencyMs == 2347
    assert sr.sampleCount == 30
    assert "Client telemetry:" in sr.diagnostic
    assert "2347ms" in sr.diagnostic
    assert "30 attempts" in sr.diagnostic


def test_playback_quality_ignores_non_terminal_fallback_metrics_for_failure_counts():
    repo = InMemoryAnalyticsRepository()
    now_ms = int(time.time() * 1000)
    events: List[AnalyticsEventInput] = []
    # 12 successful first frames on vCode 237 / API 34
    for i in range(12):
        events.append(
            AnalyticsEventInput(
                eventId=f"evt_ff_{i:04d}",
                installId=f"inst_user_{i:02d}",
                sessionId=f"sess_run_{i:02d}",
                eventType="performance_metric",
                metricName="player_first_frame_ms",
                durationMs=950,
                versionName="1.2.0",
                versionCode=237,
                apiLevel=34,
                coldStart=(i % 2 == 0),
                timestampMs=now_ms - 1000 - i,
            )
        )
    # 4 recovered stream_fallback_switch_count rows that erroneously carried failureCategory
    for i in range(4):
        events.append(
            AnalyticsEventInput(
                eventId=f"evt_fb_{i:04d}",
                installId=f"inst_user_{i:02d}",
                sessionId=f"sess_run_{i:02d}",
                eventType="performance_metric",
                metricName="stream_fallback_switch_count",
                durationMs=1,
                failureCategory="NETWORK_OR_IO_ERROR",
                versionName="1.2.0",
                versionCode=237,
                apiLevel=34,
                timestampMs=now_ms - 500 - i,
            )
        )
    # 1 genuine terminal playback failure
    events.append(
        AnalyticsEventInput(
            eventId="evt_err_0001",
            installId="inst_user_00",
            sessionId="sess_run_00",
            eventType="app_error_observed",
            errorCategory="playback_error",
            failureCategory="HTTP_403_OR_EXPIRED_URL",
            versionName="1.2.0",
            versionCode=237,
            apiLevel=34,
            timestampMs=now_ms - 100,
        )
    )
    repo.ingest_events(events, now_ms=now_ms)
    ov = repo.get_watch_retention_overview(days=7, now_ms=now_ms)
    pq = ov["playbackQuality"]
    fc_map = {item["category"]: item["count"] for item in pq["failureCategories"]}
    assert fc_map.get("NETWORK_OR_IO_ERROR") is None
    assert fc_map.get("HTTP_403_OR_EXPIRED_URL") == 1
    assert pq["fallbackAttempts"] == 4
    v237 = [row for row in pq["byAppVersion"] if row["versionCode"] == 237][0]
    assert v237["sampleCount"] == 13  # 12 first-frames + 1 real failure (NOT 17)
    assert round(v237["failureRate"], 4) == round(1 / 13, 4)


def test_notifications_by_domain_and_category_deduplicate_opened_plus_actioned():
    repo = InMemoryNotificationsRepository()
    now_ms = int(time.time() * 1000)
    events = [
        # Instance 1: posted + opened + positively actioned -> MUST count as 1 engaged (not 2!)
        NotificationEventInput(
            eventId="notif_n1_p",
            installId="inst_u100",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="posted",
            notificationInstanceId="ni_1",
            policyVersion="v2",
            timestampMs=now_ms - 5000,
        ),
        NotificationEventInput(
            eventId="notif_n1_o",
            installId="inst_u100",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="opened",
            notificationInstanceId="ni_1",
            policyVersion="v2",
            timestampMs=now_ms - 4000,
        ),
        NotificationEventInput(
            eventId="notif_n1_a",
            installId="inst_u100",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="actioned",
            actionType="play",
            notificationInstanceId="ni_1",
            policyVersion="v2",
            timestampMs=now_ms - 3500,
        ),
        # Instance 2: posted only (unengaged)
        NotificationEventInput(
            eventId="notif_n2_p",
            installId="inst_u200",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="posted",
            notificationInstanceId="ni_2",
            policyVersion="v2",
            timestampMs=now_ms - 3000,
        ),
    ]
    repo.ingest_events(events, now_ms=now_ms)
    ov = repo.get_overview(range_key="7d", now_ms=now_ms)

    # 1 engaged out of 2 posted -> 0.5 across totals, domain, category, and tier!
    assert ov["totals"]["openRate"] == 0.5
    movies_dom = [d for d in ov["byDomain"] if d["domain"] == "movies_tv"][0]
    assert movies_dom["openRate"] == 0.5
    resume_cat = [c for c in ov["byCategory"] if c["category"] == "movies_resume"][0]
    assert resume_cat["openRate"] == 0.5
    tier3 = [t for t in ov["byTier"] if t["tier"] == 3][0]
    assert tier3["openRate"] == 0.5
    # Funnel monotonicity flags direct posts without evaluated/eligible
    assert ov["reconciliation"]["funnelMonotonic"] is False
    assert ov["reconciliation"]["directPostedWithoutEval"] == 2


def test_notifications_admin_route_does_not_swallow_internal_type_error(monkeypatch):
    from notifications_intel import routes as ni_routes

    class _BrokenRepo:
        def get_overview(self, range_key="7d", *, force_refresh=False, policy_cfg=None):
            raise TypeError("internal bug inside get_overview")

    monkeypatch.setattr(ni_routes, "get_notifications_repository", lambda: _BrokenRepo())
    monkeypatch.setattr(ni_routes.config_service, "get_notifications_control_if_configured", lambda: None)

    with pytest.raises(HTTPException) as exc_info:
        ni_routes.get_admin_notifications_overview(range="7d", refresh=False, _=types.SimpleNamespace(uid="admin"))
    assert exc_info.value.status_code == 503


def test_sqlite_firestore_reentrant_prune_inside_transaction(tmp_path):
    db = SqliteFirestoreClient(str(tmp_path / "test.db"))
    try:
        # Calling prune_expired_docs inside an active sql_transaction must use nested SAVEPOINT
        # instead of raw BEGIN IMMEDIATE (which would raise sqlite3.OperationalError).
        with db.sql_transaction():
            res = db.prune_expired_docs(force=True)
            assert res["pruned"] is True
    finally:
        db.close()


def test_config_auth_rate_limits_before_calling_firebase(monkeypatch):
    config_auth.reset_auth_state()
    calls = {"verify": 0}

    def fake_verify(_tok: str):
        calls["verify"] += 1
        raise HTTPException(status_code=401, detail="Invalid token")

    monkeypatch.setattr(config_auth, "verify_firebase_admin_id_token", fake_verify)
    monkeypatch.setattr(config_auth, "_client_ip", lambda _req: "203.0.113.55")

    req = types.SimpleNamespace(
        method="GET",
        headers={"authorization": "Bearer bad-token"},
        cookies={},
    )
    for _ in range(60):
        with pytest.raises(HTTPException) as exc_info:
            config_auth.require_admin_auth(req)
        assert exc_info.value.status_code == 401

    assert calls["verify"] == 60
    # 61st attempt MUST be rejected with 429 BEFORE invoking Firebase verifier again
    with pytest.raises(HTTPException) as exc_info:
        config_auth.require_admin_auth(req)
    assert exc_info.value.status_code == 429
    assert calls["verify"] == 60
    config_auth.reset_auth_state()


def test_security_app_check_branch_rate_limits_invalid_tokens(monkeypatch):
    security._guest_failure_buckets.clear()
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "true")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "true")
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "123456789")
    monkeypatch.setattr(security, "verify_app_check_token", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad app check")))
    monkeypatch.setattr(security, "_guest_client_ip", lambda _req: "198.51.100.77")

    req = types.SimpleNamespace(
        headers={"x-firebase-appcheck": "invalid.jwt.token"},
        state=types.SimpleNamespace(),
        method="GET",
        scope={},
        client=types.SimpleNamespace(host="198.51.100.77"),
    )
    resp = types.SimpleNamespace(headers={})

    hit_429 = False
    for _ in range(security._GUEST_FAILURE_MAX_ATTEMPTS + 2):
        try:
            security.require_api_auth(req, resp)
        except HTTPException as exc:
            if exc.status_code == 429:
                hit_429 = True
                break
            assert exc.status_code == 401
    assert hit_429 is True
    security._guest_failure_buckets.clear()


def test_tts_and_titles_classify_quota_exhausted_not_transient_rate_limit(monkeypatch):
    from ai import titles as ai_titles
    from ai import tts as ai_tts

    recorded: List[Dict[str, Any]] = []

    class _FakeGateway:
        def _is_circuit_open(self, _model: str) -> bool:
            return False

        def admit_attempt(self, _model: str, _task: str, *, background: bool = False) -> bool:
            return True

        def get_policy(self):
            return types.SimpleNamespace(globalPaused=False, disabledModels=[])

        def _check_gate_and_budget(self, *a, **kw):
            return None

        def record_external_call(self, **kwargs):
            recorded.append(kwargs)

    class _QuotaResp:
        is_success = False
        status_code = 429
        text = '{"error":{"message":"You exceeded your current quota, per day limit reached."}}'
        headers = {"retry-after": "30"}

    class _FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def post(self, *a, **kw):
            return _QuotaResp()

    import gateway as gw_mod
    monkeypatch.setattr(gw_mod, "get_model_gateway", lambda: _FakeGateway())

    # TTS
    res_tts = ai_tts._run_tts_attempts_with_client(
        _FakeClient(),
        ["gemini-2.5-flash-preview-tts"],
        "AIzaFakeKey1234567890",
        {"contents": []},
        per_attempt_timeout=2.0,
    )
    assert res_tts is None
    assert recorded[-1]["task"] == "assistant_tts"
    assert recorded[-1]["error_kind"] == GatewayErrorKind.QUOTA_EXHAUSTED
    assert recorded[-1]["retry_after_sec"] == 30.0

    # Titles
    monkeypatch.setattr(ai_titles, "_get_httpx", lambda: types.SimpleNamespace(Client=lambda **kw: _FakeClient()))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeKey1234567890")
    title, source = ai_titles.generate_conversation_title(
        first_user_message="Recommend sci-fi movies",
        first_assistant_reply="Try Dune.",
    )
    assert source == "fallback"
    assert title
    assert recorded[-1]["task"] == "title_generation"
    assert recorded[-1]["error_kind"] == GatewayErrorKind.QUOTA_EXHAUSTED


def test_intelligence_gateway_control_config_accepts_include_tonights_three_in_compose():
    cfg = IntelligenceGatewayControlConfig(includeTonightsThreeInCompose=True)
    assert cfg.includeTonightsThreeInCompose is True
    default_cfg = IntelligenceGatewayControlConfig()
    assert default_cfg.includeTonightsThreeInCompose is False


def test_watch_party_change_queue_returns_410_for_expired_room_and_bounds_create_scrypt(tmp_path, monkeypatch):
    db = SqliteFirestoreClient(str(tmp_path / "wp.db"))
    clock = [1_700_000_000_000]
    repo = WatchPartyRepository(client=db, now_ms_fn=lambda: clock[0])
    try:
        # 1. Create a room and advance clock past scheduled_start + duration + expiry
        val_exp = repo.validate_create_inputs(
            party_name="Expired Queue Test",
            host_alias="Host",
            content_type="movie",
            provider_id="moviebox",
            subject_id="m_exp",
            content_title="Test Movie",
            canonical_duration_ms=600_000,
            start_mode="scheduled",
            scheduled_start_at_ms=clock[0] + 60_000,
            now_ms=clock[0],
        )
        created = repo.create_room(
            host_identity_key="account:host_exp",
            validated=val_exp,
            backend_duration_ms=600_000,
        )
        # Mark room EXPIRED to verify change_queue maps EXPIRED -> HTTP 410 room_expired
        with db.sql_transaction() as conn:
            conn.execute(
                "UPDATE lb_watch_party_rooms SET state = 'EXPIRED' WHERE invite_token = ?",
                (created.invite_token,),
            )
        with pytest.raises(WatchPartyError) as exc_info:
            repo.change_queue(
                invite_token=created.invite_token,
                host_identity="account:host_exp",
                expected_revision=created.queue_revision,
                items=[],
                session_id=created.my_participant.session_id,
            )
        assert exc_info.value.status_code == 410
        assert exc_info.value.code == "room_expired"

        # 2. Saturated _SCRYPT_SEMAPHORE during create_room returns 429 cleanly instead of blocking indefinitely
        class _BusySem:
            def acquire(self, timeout=None):
                return False

            def release(self):
                pass

        monkeypatch.setattr(wp_repo_mod, "_SCRYPT_SEMAPHORE", _BusySem())
        val_busy = repo.validate_create_inputs(
            party_name="Busy Passcode Party",
            host_alias="Host",
            content_type="movie",
            provider_id="moviebox",
            subject_id="m_busy",
            content_title="Test Movie",
            canonical_duration_ms=600_000,
            start_mode="now",
            passcode="1234",
            now_ms=clock[0],
        )
        with pytest.raises(WatchPartyError) as busy_exc:
            repo.create_room(
                host_identity_key="account:host_busy",
                validated=val_busy,
                backend_duration_ms=600_000,
            )
        assert busy_exc.value.status_code == 429
        assert busy_exc.value.code == "rate_limited"
    finally:
        db.close()


def test_filter_catalogue_handles_null_pager_and_non_string_release_date(monkeypatch):
    class _FakeResp:
        status_code = 200

        def json(self):
            return {
                "data": {
                    "pager": None,
                    "items": [
                        {
                            "subjectId": "12345",
                            "subjectType": 1,
                            "title": "Numeric Year Film",
                            "releaseDate": 2025,
                        }
                    ],
                }
            }

    class _FakeSf:
        def run(self, _key, fn):
            return fn(), False

    class _FakeEng:
        _catalogue_cache: Dict[Any, Any] = {}
        _catalogue_cache_lock = api_module.threading.Lock()
        _catalogue_sf = _FakeSf()

        def _h5_bff_candidate_urls(self, _path: str):
            return ["https://example.invalid/subject/filter"]

        def _http_post(self, *a, **kw):
            return _FakeResp()

    monkeypatch.setattr(api_module, "_get_engine", lambda: _FakeEng())
    out = api_module._fetch_filter_catalogue(
        channel_id=1,
        page=1,
        per_page=10,
        sort="ForYou",
        genre=None,
        country=None,
        year=None,
        classify=None,
    )
    assert out["total"] == 1
    assert out["items"][0]["year"] == "2025"
