"""Regression tests for exhaustive platform audit fixes across analytics,
notifications intelligence, metadata enrichment, SQLite Firestore adapter,
remote config filtering, HMAC security, ModelGateway, AI streaming, Watch Party,
and segment validation.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import sys
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

import metadata_enrichment
import security
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository
from config.models import ConfigPayload
from config.validation import filter_config_for_client
from gateway.models import GatewayError, GatewayErrorKind, GatewayRequestOptions
from gateway.service import ModelGateway
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import FirestoreNotificationsRepository
from segments.models import MatchClassification, SegmentMarker, SegmentProvider, SegmentType
from segments.resolver import _validate_and_normalize_marker
from storage.sqlite_firestore import SqliteFirestoreClient
from watch_party.models import WatchPartyQueueItem
from watch_party.repository import WatchPartyError, WatchPartyRepository


def _now_ms() -> int:
    return int(time.time() * 1000)


def test_analytics_accepts_tv_series_short_drama_cold_start_and_watch_party_ids():
    ts = _now_ms()
    ev_tv = AnalyticsEventInput(
        eventId="ev-tv-series-0001",
        eventType="watch_session_started",
        installId="inst-android-0001",
        sessionId="sess-android-0001",
        versionCode=210,
        versionName="1.3.0",
        mediaKind="tv_series",
        timestampMs=ts,
    )
    assert ev_tv.mediaKind == "tv_series"

    ev_sd = AnalyticsEventInput(
        eventId="ev-short-drama-0001",
        eventType="meaningful_playback",
        installId="inst-android-0001",
        sessionId="sess-android-0001",
        versionCode=210,
        versionName="1.3.0",
        mediaKind="short_drama",
        timestampMs=ts,
    )
    assert ev_sd.mediaKind == "short_drama"

    ev_ff = AnalyticsEventInput(
        eventId="ev-first-frame-0001",
        eventType="performance_metric",
        installId="inst-android-0001",
        sessionId="sess-android-0001",
        versionCode=210,
        versionName="1.3.0",
        metricName="player_first_frame_ms",
        durationMs=420,
        coldStart=True,
        timestampMs=ts,
    )
    assert ev_ff.coldStart is True

    ev_wp_screen = AnalyticsEventInput(
        eventId="ev-wp-screen-0001",
        eventType="screen_viewed",
        installId="inst-android-0001",
        sessionId="sess-android-0001",
        versionCode=210,
        versionName="1.3.0",
        screenId="watch_party",
        timestampMs=ts,
    )
    assert ev_wp_screen.screenId == "watch_party"

    ev_wp_feat = AnalyticsEventInput(
        eventId="ev-wp-feat-0001",
        eventType="feature_used",
        installId="inst-android-0001",
        sessionId="sess-android-0001",
        versionCode=210,
        versionName="1.3.0",
        featureId="watch_party_deep_link_open",
        timestampMs=ts,
    )
    assert ev_wp_feat.featureId == "watch_party_deep_link_open"


def test_sqlite_cohort_retention_does_not_decay_older_cohorts_to_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    db = SqliteFirestoreClient(str(tmp_path / "cohort.db"))
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = db

    now_dt = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)

    # Seed 10 old cohorts from 80 days ago (older than the loaded cutoff window) with 100% D1 return,
    # plus 10 recent cohorts from 10 days ago with 100% D1 return.
    old_anchor = (now_dt.date() - timedelta(days=80)).strftime("%Y-%m-%d")
    old_d1 = (now_dt.date() - timedelta(days=79)).strftime("%Y-%m-%d")
    rec_anchor = (now_dt.date() - timedelta(days=10)).strftime("%Y-%m-%d")
    rec_d1 = (now_dt.date() - timedelta(days=9)).strftime("%Y-%m-%d")

    with db.sql_transaction() as conn:
        for i in range(10):
            ih_old = f"old_ih_{i:02d}"
            conn.execute(
                "INSERT INTO lb_watch_install_cohorts(install_hash, install_day, first_qualified_watch_day, last_active_day, last_qualified_watch_day, updated_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ih_old, old_anchor, old_anchor, old_d1, old_d1, now_ms),
            )
            conn.execute(
                "INSERT INTO lb_watch_qualified_days(install_hash, local_day, first_install_day, first_watch_day, updated_at_ms) VALUES (?, ?, ?, ?, ?)",
                (ih_old, old_anchor, old_anchor, old_anchor, now_ms),
            )
            conn.execute(
                "INSERT INTO lb_watch_qualified_days(install_hash, local_day, first_install_day, first_watch_day, updated_at_ms) VALUES (?, ?, ?, ?, ?)",
                (ih_old, old_d1, old_anchor, old_anchor, now_ms),
            )

            ih_rec = f"rec_ih_{i:02d}"
            conn.execute(
                "INSERT INTO lb_watch_install_cohorts(install_hash, install_day, first_qualified_watch_day, last_active_day, last_qualified_watch_day, updated_at_ms) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (ih_rec, rec_anchor, rec_anchor, rec_d1, rec_d1, now_ms),
            )
            conn.execute(
                "INSERT INTO lb_watch_qualified_days(install_hash, local_day, first_install_day, first_watch_day, updated_at_ms) VALUES (?, ?, ?, ?, ?)",
                (ih_rec, rec_anchor, rec_anchor, rec_anchor, now_ms),
            )
            conn.execute(
                "INSERT INTO lb_watch_qualified_days(install_hash, local_day, first_install_day, first_watch_day, updated_at_ms) VALUES (?, ?, ?, ?, ?)",
                (ih_rec, rec_d1, rec_anchor, rec_anchor, now_ms),
            )

    overview = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    d1 = overview["cohorts"]["firstQualifiedWatchCohorts"]["d1"]
    assert d1["suppressed"] is False
    assert d1["cohortSize"] == 10
    assert d1["retained"] == 10
    assert d1["rate"] == 1.0


def test_sqlite_lifetime_installs_seeds_and_wat_tomorrow_events_visible(tmp_path, monkeypatch):
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    db = SqliteFirestoreClient(str(tmp_path / "analytics.db"))
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = db

    # 23:30 UTC => 00:30 WAT (next calendar day)
    now_dt = datetime(2026, 12, 28, 23, 30, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    wat_day = "2026-12-29"

    repo.ingest_events(
        [
            AnalyticsEventInput(
                eventId="ev-wat-session-0001",
                eventType="watch_session_started",
                installId="inst-wat-0001",
                sessionId="sess-wat-0001",
                versionCode=210,
                versionName="1.3.0",
                localDay=wat_day,
                timestampMs=now_ms,
            ),
            AnalyticsEventInput(
                eventId="ev-wat-rec-sel-0001",
                eventType="recommendation_selected",
                installId="inst-wat-0001",
                sessionId="sess-wat-0001",
                versionCode=210,
                versionName="1.3.0",
                localDay=wat_day,
                strategy="hybrid",
                rail="for_you",
                timestampMs=now_ms,
            ),
            AnalyticsEventInput(
                eventId="ev-wat-rec-dis-0001",
                eventType="recommendation_dismissed",
                installId="inst-wat-0001",
                sessionId="sess-wat-0001",
                versionCode=210,
                versionName="1.3.0",
                localDay=wat_day,
                strategy="hybrid",
                rail="for_you",
                action="dislike",
                timestampMs=now_ms,
            ),
        ],
        now_ms=now_ms,
    )

    ov = repo.get_overview("7d", now_ms=now_ms)
    assert ov["kpis"]["lifetimeInstalls"] == 1
    assert ov["kpis"]["lifetimeInstallsExact"] is True

    hist = repo.get_installs_history("7d", now_ms=now_ms)
    assert hist["lifetimeInstalls"] == 1
    assert hist["hasHistoricalGap"] is False

    wr = repo.get_watch_retention_overview(days=7, now_ms=now_ms)
    assert wr["watchFunnel"]["playbackStart"] == 1
    assert wr["recommendationQuality"]["selected"] == 1
    assert wr["recommendationQuality"]["opens"] == 1
    assert wr["recommendationQuality"]["dismissals"] == 1
    assert wr["recommendationQuality"]["dislikes"] == 1


def test_sqlite_query_desc_ordering_keeps_missing_last_and_supports_doc_id(tmp_path):
    db = SqliteFirestoreClient(str(tmp_path / "order.db"))
    col = db.collection("items")
    col.document("2026-12-01").set({"val": 10})
    col.document("2026-12-03").set({"val": 30})
    col.document("2026-12-02").set({"other": "no_val"})

    by_val = [s.id for s in col.order_by("val", direction="DESCENDING").limit(2).stream()]
    assert by_val == ["2026-12-03", "2026-12-01"]

    by_name = [s.id for s in col.order_by("__name__", direction="DESCENDING").limit(2).stream()]
    assert by_name == ["2026-12-03", "2026-12-02"]


def test_notifications_sqlite_avoids_inline_instances_bloat_and_refreshes_effective_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    db = SqliteFirestoreClient(str(tmp_path / "notif.db"))
    repo = FirestoreNotificationsRepository(client=db, prefix="test_")

    now_dt = datetime(2026, 12, 28, 23, 30, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    wat_day = "2026-12-29"

    events = [
        NotificationEventInput(
            eventId=f"notif-ev-{i:04d}-aaaa",
            installId="inst-notif-0001",
            notificationInstanceId=f"inst-notif-{i:04d}",
            domain="movies_tv",
            category="continue_watching_nudge",
            tier=3,
            outcome="posted",
            localDay=wat_day,
            timestampMs=now_ms,
        )
        for i in range(60)
    ]
    repo.ingest_events(events[:30], now_ms=now_ms)
    repo.ingest_events(events[30:], now_ms=now_ms)

    # Inline instances map should NOT be written into notification_daily when SQLite lb_notif_instances is active
    daily_doc = db.collection("test_notification_daily").document(wat_day).get().to_dict() or {}
    assert "instances" not in daily_doc

    # WAT utc_today+1 events must appear in overview
    ov = repo.get_overview("24h", now_ms=now_ms)
    assert ov["totals"]["posted"] == 60

    # Cached overview must still reflect updated effectivePolicy when policy_cfg changes
    p1 = MagicMock(dailyTier3Cap=4, dailyMoviesTvCap=3, dailyInboxCap=2, minMoviesTvSpacingSeconds=14400, minInboxSpacingSeconds=21600, globalAntiBurstSpacingSeconds=7200, moviesNudgeCooldownSeconds=64800, minRelevanceThreshold=0.45, fatigueCooldownMultiplier=1.5)
    p2 = MagicMock(dailyTier3Cap=8, dailyMoviesTvCap=6, dailyInboxCap=2, minMoviesTvSpacingSeconds=14400, minInboxSpacingSeconds=21600, globalAntiBurstSpacingSeconds=7200, moviesNudgeCooldownSeconds=64800, minRelevanceThreshold=0.45, fatigueCooldownMultiplier=1.5)
    o1 = repo.get_overview("7d", policy_cfg=p1)
    o2 = repo.get_overview("7d", policy_cfg=p2)
    assert o1["effectivePolicy"]["dailyMoviesTvCap"] == 3
    assert o2["effectivePolicy"]["dailyMoviesTvCap"] == 6


def test_metadata_enrichment_resolve_imdb_id_uses_catalog_without_name_error(monkeypatch):
    metadata_enrichment.clear_caches()
    fake_rec = MagicMock(imdbId="tt0944947")
    fake_repo = MagicMock()
    fake_repo.resolve_catalog_record.return_value = fake_rec

    import ei.v3_repository as v3_repo_mod
    monkeypatch.setattr(v3_repo_mod, "get_ei_v3_repository", lambda: fake_repo)

    res = metadata_enrichment.resolve_imdb_id_for_title(subject_id="999888", title="Game of Thrones")
    assert res == "tt0944947"


def test_filter_config_for_client_unnested_enabled_version_and_capabilities():
    payload = ConfigPayload.model_validate(
        {
            "announcements": [
                {
                    "id": "ann-disabled",
                    "title": "Hidden",
                    "message": "Should never leak",
                    "enabled": False,
                    "surfaces": ["inbox"],
                    "surface": "inbox",
                },
                {
                    "id": "ann-enabled",
                    "title": "Visible",
                    "message": "Should show",
                    "enabled": True,
                    "surfaces": ["inbox"],
                    "surface": "inbox",
                },
            ],
            "ui": {
                "components": [
                    {"id": "c-hero", "type": "hero_carousel", "order": 1, "slides": []},
                    {"id": "c-card", "type": "featured_callout_card", "order": 2, "title": "Promo", "subtitle": "Body"},
                ]
            },
        }
    )

    # No versionCode, no capabilities -> disabled announcements must still be filtered out!
    filtered_no_ver = filter_config_for_client(payload, client_version_code=None, client_capabilities=None)
    assert [a["id"] for a in filtered_no_ver["announcements"]] == ["ann-enabled"]

    # Capabilities provided without versionCode -> UI components must still filter by capabilities!
    filtered_caps_only = filter_config_for_client(
        payload, client_version_code=None, client_capabilities={"ui:featured_callout_card"}
    )
    assert [c["id"] for c in filtered_caps_only["ui"]["components"]] == ["c-card"]


def test_website_hmac_nonce_ttl_spans_full_clock_skew_window(monkeypatch):
    key = "test-web-secret-key-0123456789"
    t0 = 1_760_000_000
    signed_ts = t0 + 50  # Future-skewed within +60s window
    nonce = "replay-nonce-123456"

    canonical = security._build_web_service_canonical("GET", "/movies", "", signed_ts, nonce, security._hash_body(b""))
    sig = hmac.new(key.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()

    app = FastAPI()

    @app.get("/movies")
    def _movies(request: Request):
        request.state._raw_body = b""
        return {"ok": security._verify_web_service_request(request, key)}

    client = TestClient(app)
    hdr = {security.WEBSITE_SERVICE_HEADER: f"{security.WEBSITE_SERVICE_PROTOCOL}={signed_ts}.{nonce}.{sig}"}

    security.nonce_store = security.InMemoryNonceStore()
    monkeypatch.setattr(security.time, "time", lambda: float(t0))
    assert client.get("/movies", headers=hdr).json()["ok"] is True

    # 70 seconds later: timestamp is still within abs(now - signed_ts) = 20 <= 60,
    # so replay MUST still be blocked by nonce store!
    monkeypatch.setattr(security.time, "time", lambda: float(t0 + 70))
    assert client.get("/movies", headers=hdr).json()["ok"] is False


def test_gateway_falls_back_on_model_404_and_preserves_followers_on_leader_cancel():
    gw = ModelGateway()
    attempted: list[str] = []

    class _FakeAdapter:
        def is_configured(self) -> bool:
            return True

        async def generate_content(self, *, model: str, **kwargs):
            attempted.append(model)
            if len(attempted) == 1:
                raise GatewayError(
                    GatewayErrorKind.INVALID_REQUEST,
                    "Upstream rejected invalid request (404): model not found",
                    status_code=404,
                    retryable=False,
                    model=model,
                )
            return {
                "candidates": [{"content": {"parts": [{"text": "fallback ok"}]}}],
                "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
            }

    gw._adapters["google_gemini"] = _FakeAdapter()  # type: ignore[assignment]

    async def _run():
        res = await gw.generate_structured(
            options=GatewayRequestOptions(task="routine_extraction"),
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
        )
        assert res.text == "fallback ok"
        assert res.fallbackUsed is True
        assert len(attempted) >= 2

        # Singleflight: cancelling the leader must not fail a coalesced follower.
        started = asyncio.Event()
        release = asyncio.Event()

        async def _slow_work():
            started.set()
            await release.wait()
            return "shared-value"

        t1 = asyncio.create_task(gw._run_with_singleflight("sf-key", _slow_work))
        await started.wait()
        t2 = asyncio.create_task(gw._run_with_singleflight("sf-key", _slow_work))
        await asyncio.sleep(0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        release.set()
        assert await t2 == "shared-value"

    asyncio.run(_run())


def test_segment_validation_rejects_intro_beyond_clamp_tolerance():
    marker = SegmentMarker(
        segmentType=SegmentType.INTRO,
        startMs=10_000,
        endMs=105_000,  # 5s past 100s stream duration (> 2s clamp tolerance, < 15s reject tolerance)
        confidence=0.95,
        source=SegmentProvider.INTRODB,
        matchType=MatchClassification.EXACT,
    )
    assert _validate_and_normalize_marker(marker, stream_duration_ms=100_000) is None


def test_watch_party_change_queue_commits_auto_advance_and_ring_handles_global_event_id_gaps(tmp_path):
    clock = [1_760_000_000_000]
    db = SqliteFirestoreClient(str(tmp_path / "wp.db"))
    repo = WatchPartyRepository(client=db, now_ms_fn=lambda: clock[0], immediate_lead_seconds=5)

    # Create Room 1 and send 3 reactions so global AUTOINCREMENT event_id advances past 1
    v1 = repo.validate_create_inputs(
        party_name="Room One",
        content_type="movie",
        provider_id="moviebox",
        subject_id="m1",
        content_title="Movie 1",
        canonical_duration_ms=1_800_000,
        start_mode="now",
        host_alias="HostOne",
        now_ms=clock[0],
    )
    r1 = repo.create_room(host_identity_key="account:host1", validated=v1, backend_duration_ms=1_800_000)
    assert r1.my_participant is not None
    r1_sid = r1.my_participant.session_id
    clock[0] += 6_000
    repo.heartbeat(invite_token=r1.invite_token, caller_identity_key="account:host1", session_id=r1_sid)
    for _ in range(3):
        repo.send_reaction(
            invite_token=r1.invite_token,
            caller_identity_key="account:host1",
            reaction_id="fire",
            session_id=r1_sid,
        )

    # Create Room 2 with a queued item; its first reaction has global event_id >= 4
    v2 = repo.validate_create_inputs(
        party_name="Room Two",
        content_type="movie",
        provider_id="moviebox",
        subject_id="m2",
        content_title="Movie 2",
        canonical_duration_ms=600_000,
        start_mode="now",
        host_alias="HostTwo",
        now_ms=clock[0],
    )
    r2 = repo.create_room(host_identity_key="account:host2", validated=v2, backend_duration_ms=600_000)
    assert r2.my_participant is not None
    r2_sid = r2.my_participant.session_id
    r2 = repo.change_queue(
        invite_token=r2.invite_token,
        host_identity="account:host2",
        expected_revision=r2.queue_revision,
        items=[
            WatchPartyQueueItem(
                content_type="movie",
                provider_id="moviebox",
                subject_id="m3",
                content_title="Movie 3",
                duration_ms=600_000,
            )
        ],
        session_id=r2_sid,
    )
    clock[0] += 6_000
    r2_live = repo.heartbeat(invite_token=r2.invite_token, caller_identity_key="account:host2", session_id=r2_sid)
    ev2 = repo.send_reaction(
        invite_token=r2.invite_token,
        caller_identity_key="account:host2",
        reaction_id="clap",
        session_id=r2_sid,
    )
    assert ev2.event_id >= 4
    r2_room_id = db.execute_sql(
        "SELECT room_id FROM lb_watch_party_rooms WHERE invite_token = ?", (r2.invite_token,)
    )[0][0]
    frames, ended = repo.try_read_reaction_frames_fast(
        room_id=r2_room_id,
        caller_identity_key="account:host2",
        session_id=r2_sid,
        after_id=0,
    )
    assert ended is None
    assert frames is not None and len(frames) == 1 and frames[0][0] == ev2.event_id

    # Advance clock past Movie 2's 600s duration so auto-advance fires during change_queue
    clock[0] += 605_000
    with pytest.raises(WatchPartyError) as exc_info:
        repo.change_queue(
            invite_token=r2.invite_token,
            host_identity="account:host2",
            expected_revision=r2_live.queue_revision,
            items=[],
            session_id=r2_sid,
        )
    assert exc_info.value.code == "queue_changed"

    # The auto-advance to Movie 3 MUST have persisted in SQLite instead of rolling back!
    row = db.execute_sql(
        "SELECT subject_id, queue_position FROM lb_watch_party_rooms WHERE room_id = ?",
        (r2_room_id,),
    )[0]
    assert row[0] == "m3"
    assert row[1] == 1


# ---------------------------------------------------------------------------
# 10. Live Control Centre audit findings: probe retries, SSE remote poll TTL,
#     count histograms, playbackQuality totalAttempts/earlyExitRate, EI backoff
# ---------------------------------------------------------------------------


def test_catalogue_and_search_probes_retry_once_on_remote_protocol_error(monkeypatch):
    import types
    from status_monitoring import checker

    class RemoteProtocolError(Exception):
        pass

    class _FakeResp:
        def __init__(self, status_code=200, payload=None):
            self.status_code = status_code
            self._payload = payload or {"data": {"operatingList": [{"subjects": [{"subjectId": "s1", "subjectType": 1}]}]}}

        def json(self):
            return self._payload

    class _FakeEngine:
        def __init__(self):
            self.get_calls = 0
            self.post_calls = 0
            self.resets = 0

        def _h5_bff_candidate_urls(self, _path):
            return ["https://primary.example/home", "https://backup.example/home"]

        def _host_cooldown_remaining(self, _url):
            return 0.0

        def reset_http_session(self):
            self.resets += 1

        def _http_get(self, url, **_kwargs):
            self.get_calls += 1
            if self.get_calls == 1:
                raise RemoteProtocolError("Server disconnected without sending a response.")
            return _FakeResp(200)

        def _http_post(self, url, **_kwargs):
            self.post_calls += 1
            if self.post_calls == 1:
                raise RemoteProtocolError("peer closed connection")
            return _FakeResp(200)

    eng = _FakeEngine()
    fake_api = types.SimpleNamespace(
        _get_engine=lambda: eng,
        WEB_USER_AGENT="LaterboxTest/1.0",
        API_BASE="https://primary.example/api",
    )
    monkeypatch.setitem(sys.modules, "api", fake_api)

    cat_ok, _lat, cat_msg, cat_err, sample_sid = checker._default_catalogue_probe()
    assert cat_ok is True
    assert cat_err is None
    assert sample_sid == "s1"
    assert eng.get_calls == 2
    assert eng.resets == 1

    srch_ok, _slat, _smsg, srch_err = checker._default_search_probe()
    assert srch_ok is True
    assert srch_err is None
    assert eng.post_calls == 2
    assert eng.resets == 2


def test_stream_remote_poll_interval_uses_60s_on_ec2_and_public_ttl_on_serverless(monkeypatch):
    from config import service as config_service
    import runtime_env

    monkeypatch.delenv("LATERBOX_CONFIG_STREAM_REMOTE_POLL_SEC", raising=False)
    monkeypatch.setenv("LATERBOX_PUBLIC_CONFIG_CACHE_TTL_SEC", "10")
    monkeypatch.setattr(runtime_env, "is_serverless_runtime", lambda: False)
    assert config_service.get_stream_remote_poll_interval_sec() == 60.0

    monkeypatch.setattr(runtime_env, "is_serverless_runtime", lambda: True)
    assert config_service.get_stream_remote_poll_interval_sec() == 10.0


def test_count_metric_histogram_buckets_and_playback_quality_attempts_and_early_exit(tmp_path, monkeypatch):
    from analytics.models import estimate_histogram_p95_ms, perf_histogram_bucket_key

    # Count metrics must NOT collapse into le_25
    assert perf_histogram_bucket_key(1, metric_name="playback_rebuffer_count") == "le_1"
    assert perf_histogram_bucket_key(0, metric_name="playback_rebuffer_count") == "le_0"
    assert perf_histogram_bucket_key(1, metric_name="player_first_frame_ms") == "le_25"
    assert estimate_histogram_p95_ms({"le_1": 96, "le_2": 4}) == 1
    # Legacy ms buckets remain supported
    assert estimate_histogram_p95_ms({"le_25": 90, "le_500": 10}) == 500

    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    db = SqliteFirestoreClient(str(tmp_path / "analytics_pq.db"))
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = db
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    now_ms = int(time.time() * 1000)
    events = []
    for i in range(12):
        install_id = f"inst_pq_{i:02d}_1234"
        sess_id = f"sess_pq_{i:02d}_1234"
        events.append(
            AnalyticsEventInput(
                eventId=f"ev_start_{i:02d}_1234",
                eventType="watch_session_started",
                installId=install_id,
                sessionId=sess_id,
                versionCode=236,
                versionName="1.1.0",
                timestampMs=now_ms,
                localDay=day,
            )
        )
        events.append(
            AnalyticsEventInput(
                eventId=f"ev_ff_{i:02d}_1234",
                eventType="first_frame_rendered",
                installId=install_id,
                sessionId=sess_id,
                versionCode=236,
                versionName="1.1.0",
                timestampMs=now_ms + 50,
                localDay=day,
            )
        )
        if i < 3:
            events.append(
                AnalyticsEventInput(
                    eventId=f"ev_ab_{i:02d}_1234",
                    eventType="playback_abandoned",
                    installId=install_id,
                    sessionId=sess_id,
                    versionCode=236,
                    versionName="1.1.0",
                    timestampMs=now_ms + 100,
                    localDay=day,
                )
            )
        events.append(
            AnalyticsEventInput(
                eventId=f"ev_rebuf_{i:02d}_1234",
                eventType="performance_metric",
                installId=install_id,
                sessionId=sess_id,
                versionCode=236,
                versionName="1.1.0",
                timestampMs=now_ms + 150,
                metricName="playback_rebuffer_count",
                durationMs=1,
                localDay=day,
            )
        )

    repo.ingest_events(events)
    wr = repo.get_watch_retention_overview(days=7)
    pq = wr["playbackQuality"]
    assert pq["totalAttempts"] == 12
    assert pq["earlyExitCount"] == 3
    assert pq["earlyExitRate"] == 0.25

    ov = repo.get_overview(range_key="24h")
    rebuf_perf = next(p for p in ov["performanceSummary"] if p["id"] == "playback_rebuffer_count")
    assert rebuf_perf["p95Ms"] == 1


def test_ei_v3_understanding_backs_off_after_gateway_quota_exhausted(monkeypatch):
    from ei import v3_understanding
    from ei.v3_models import EiV3Event, UserUnderstandingProfileV3
    from gateway.models import GatewayError, GatewayErrorKind
    import types

    v3_understanding.reset_cloud_synthesis_backoff_for_testing()
    gw_calls = {"count": 0}
    saved_profiles = []

    class _FakeRepo:
        def get_consent(self, scope_key):
            return types.SimpleNamespace(scopeKey=scope_key, cloudPersonalizationConsent=True)

        def get_profile(self, scope_key):
            return UserUnderstandingProfileV3(scopeKey=scope_key, consentActive=True, dirty=True, dirtySignalCount=5)

        def list_recent_events(self, scope_key, limit=120):
            now_ms = _now_ms()
            return [
                EiV3Event(
                    eventId=f"ev_{i}",
                    scopeKey=scope_key,
                    signalType="DETAIL_OPEN",
                    targetKey=f"t{i}",
                    createdAtMs=now_ms + i,
                )
                for i in range(3)
            ]

        def resolve_catalog_records_batch(self, keys, metadata_by_key=None):
            return {}

        def get_evaluation_metrics(self, scope_key):
            return types.SimpleNamespace(opens=0, dismissals=0, completions=0, openRate=0.0)

        def save_profile(self, scope_key, profile):
            saved_profiles.append(profile)
            return profile

    class _FakeGw:
        def get_policy(self):
            return types.SimpleNamespace(
                globalPaused=False,
                eiV3Enabled=True,
                userUnderstandingMinSignalsForRefresh=2,
                userUnderstandingRefreshIntervalSec=1800,
            )

        def make_cache_key(self, prefix, payload):
            return f"{prefix}:key"

        async def generate_structured(self, **_kwargs):
            gw_calls["count"] += 1
            raise GatewayError(GatewayErrorKind.QUOTA_EXHAUSTED, "quota hit", status_code=429)

    monkeypatch.setattr(v3_understanding, "get_ei_v3_repository", lambda: _FakeRepo())
    monkeypatch.setattr(v3_understanding, "get_model_gateway", lambda: _FakeGw())

    _p1, cloud1 = asyncio.run(v3_understanding.synthesize_user_understanding_v3("scope_backoff"))
    _p2, cloud2 = asyncio.run(v3_understanding.synthesize_user_understanding_v3("scope_backoff"))
    assert cloud1 is False
    assert cloud2 is False
    # Second non-forced refresh must respect backoff instead of re-hammering exhausted gateway
    assert gw_calls["count"] == 1
    assert len(saved_profiles) == 2
    v3_understanding.reset_cloud_synthesis_backoff_for_testing()
