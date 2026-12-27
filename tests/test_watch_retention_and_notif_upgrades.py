"""Tests for Phase 1C & 1D: watch/retention analytics, k>=10 suppression, cohort separation,
notification intelligence accuracy, remote config parity/flags/experiments, AI digest cache/rate limit,
and SQLite backend reporting.
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api
from ai import digest_transcribe
from analytics.models import AnalyticsEventInput, MIN_COHORT_SIZE
from analytics.repository import (
    FirestoreAnalyticsRepository,
    InMemoryAnalyticsRepository,
    set_analytics_repository_for_testing,
)
from config import auth as config_auth
from config import service as config_service
from config.models import (
    ALLOWLISTED_FEATURE_SPECS,
    AdminPrincipal,
    NotificationIntelligenceControlConfig,
    default_config_payload,
)
from config.repository import InMemoryConfigRepository
from config.validation import compute_config_diff, filter_config_for_client, validate_config_payload
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import (
    FirestoreNotificationsRepository,
    InMemoryNotificationsRepository,
    set_notifications_repository_for_testing,
)
from storage.sqlite_firestore import reset_sqlite_firestore_clients_for_testing


def _mk_watch_event(
    event_id: str,
    install_id: str,
    event_type: str,
    ts_ms: int,
    **kwargs,
) -> AnalyticsEventInput:
    payload = {
        "eventId": event_id,
        "eventType": event_type,
        "installId": install_id,
        "sessionId": f"sess_{event_id[:16]}",
        "versionCode": 250,
        "versionName": "1.0.250",
        "timestampMs": ts_ms,
    }
    payload.update(kwargs)
    return AnalyticsEventInput(**payload)


def test_k_anonymity_suppression_boundary_0_1_9_vs_10():
    now_dt = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    now_ms = int(now_dt.timestamp() * 1000)
    day1_ms = now_ms - 86_400_000

    # n = 0
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    ov0 = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    assert ov0["northStar"]["suppressed"] is True
    assert ov0["northStar"]["minCohortSize"] == MIN_COHORT_SIZE == 10
    assert ov0["northStar"]["rate"] is None
    assert ov0["northStar"]["returnWatcherRate"] is None
    assert ov0["northStar"]["weeklyQualifiedReturnWatchers"] is None
    assert ov0["northStar"]["eligibleInstallations"] is None

    # n = 1
    repo.ingest_events([_mk_watch_event("ev_k_00001", "inst_k_0001", "watch_cycle_qualified", day1_ms)], now_ms=now_ms)
    ov1 = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    assert ov1["northStar"]["suppressed"] is True
    assert ov1["northStar"]["rate"] is None

    # n = 9
    events_2_to_9 = [
        _mk_watch_event(f"ev_k_{i:05d}", f"inst_k_{i:04d}", "watch_cycle_qualified", day1_ms)
        for i in range(2, 10)
    ]
    repo.ingest_events(events_2_to_9, now_ms=now_ms)
    ov9 = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    assert ov9["northStar"]["suppressed"] is True
    assert ov9["northStar"]["rate"] is None
    assert ov9["northStar"]["returnWatcherRate"] is None

    # n = 10 (with 4 returning on day 2)
    repo.ingest_events(
        [
            _mk_watch_event("ev_k_00010", "inst_k_0010", "watch_cycle_qualified", day1_ms),
            _mk_watch_event("ev_k_ret01", "inst_k_0001", "watch_cycle_qualified", now_ms),
            _mk_watch_event("ev_k_ret02", "inst_k_0002", "watch_cycle_qualified", now_ms),
            _mk_watch_event("ev_k_ret03", "inst_k_0003", "watch_cycle_qualified", now_ms),
            _mk_watch_event("ev_k_ret04", "inst_k_0004", "watch_cycle_qualified", now_ms),
        ],
        now_ms=now_ms,
    )
    ov10 = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    assert ov10["northStar"]["suppressed"] is False
    assert ov10["northStar"]["eligibleInstallations"] == 10
    assert ov10["northStar"]["weeklyQualifiedReturnWatchers"] == 4
    assert ov10["northStar"]["returnWatcherRate"] == 0.4
    assert ov10["northStar"]["rate"] == 0.4


def test_north_star_deduplicates_same_day_and_replayed_events():
    now_dt = datetime.now(timezone.utc).replace(hour=15, minute=0, second=0, microsecond=0)
    now_ms = int(now_dt.timestamp() * 1000)
    yesterday_ms = now_ms - 86_400_000
    today_str = now_dt.strftime("%Y-%m-%d")

    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    # 10 installs all watch 3 qualified sessions on the SAME localDay + replay duplicates
    events = []
    for i in range(10):
        iid = f"inst_ns_{i:04d}"
        for s in range(3):
            events.append(
                _mk_watch_event(
                    f"ev_ns_{i:02d}_{s}",
                    iid,
                    "watch_cycle_qualified",
                    now_ms - (s * 60_000),
                    localDay=today_str,
                    isOfflineReplay=(s == 2),
                )
            )
    repo.ingest_events(events, now_ms=now_ms)
    # Replay same eventIds again
    res_dup = repo.ingest_events(events[:5], now_ms=now_ms)
    assert res_dup["skippedDuplicates"] == 5

    ov_same = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    assert ov_same["northStar"]["suppressed"] is False
    assert ov_same["northStar"]["eligibleInstallations"] == 10
    # Same-day multiple sessions must count as 1 day -> 0 return watchers!
    assert ov_same["northStar"]["weeklyQualifiedReturnWatchers"] == 0
    assert ov_same["northStar"]["returnWatcherRate"] == 0.0

    # Now 3 installs also watch on yesterday (2 distinct localDays within 7d!)
    ret_events = [
        _mk_watch_event(f"ev_ns_y_{i}", f"inst_ns_{i:04d}", "watch_cycle_qualified", yesterday_ms)
        for i in range(3)
    ]
    repo.ingest_events(ret_events, now_ms=now_ms)
    ov_ret = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    assert ov_ret["northStar"]["eligibleInstallations"] == 10
    assert ov_ret["northStar"]["weeklyQualifiedReturnWatchers"] == 3
    assert ov_ret["northStar"]["returnWatcherRate"] == 0.3


def test_installation_vs_first_qualified_watch_cohorts_separated():
    now_dt = datetime.now(timezone.utc).replace(hour=12, minute=0, second=0, microsecond=0)
    now_ms = int(now_dt.timestamp() * 1000)

    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    # 10 installs installed 10 days ago (D0=-10).
    # All 10 were active at D1 (-9) (screen_viewed), D7 (-3) (5 active).
    # First qualified watch happened at D-8 (so D1 of watch cohort is D-7, where 7 had qualified watch, D7 of watch cohort is D-1 where 2 had qualified watch).
    batch = []
    for i in range(10):
        iid = f"inst_coh_{i:03d}"
        batch.append(_mk_watch_event(f"ev_c_inst_{i:02d}", iid, "app_session_started", now_ms - 10 * 86_400_000))
        batch.append(_mk_watch_event(f"ev_c_d1_{i:02d}", iid, "screen_viewed", now_ms - 9 * 86_400_000, screenId="movies"))
        if i < 5:
            batch.append(_mk_watch_event(f"ev_c_d7_{i:02d}", iid, "screen_viewed", now_ms - 3 * 86_400_000, screenId="movies"))
        # First qualified watch on day -8
        batch.append(_mk_watch_event(f"ev_c_qw0_{i:02d}", iid, "watch_cycle_qualified", now_ms - 8 * 86_400_000))
        if i < 7:
            batch.append(_mk_watch_event(f"ev_c_qw1_{i:02d}", iid, "watch_cycle_qualified", now_ms - 7 * 86_400_000))
        if i < 2:
            batch.append(_mk_watch_event(f"ev_c_qw7_{i:02d}", iid, "watch_cycle_qualified", now_ms - 1 * 86_400_000))

    repo.ingest_events(batch, now_ms=now_ms)
    ov = repo.get_watch_retention_overview(days=30, now_ms=now_ms)
    inst_c = ov["cohorts"]["installationCohorts"]
    watch_c = ov["cohorts"]["firstQualifiedWatchCohorts"]

    assert inst_c["d1"]["suppressed"] is False
    assert inst_c["d1"]["rate"] == 1.0
    assert inst_c["d7"]["rate"] == 0.5
    assert inst_c["d14"]["suppressed"] is True
    assert inst_c["d14"]["rate"] is None
    assert inst_c["d30"]["suppressed"] is True

    assert watch_c["d1"]["suppressed"] is False
    assert watch_c["d1"]["rate"] == 0.7
    assert watch_c["d7"]["rate"] == 0.2
    assert watch_c["d14"]["suppressed"] is True
    assert watch_c["d30"]["suppressed"] is True


def test_local_day_utc_skew_validation():
    utc_today = datetime.now(timezone.utc).date()
    now_ms = int(time.time() * 1000)

    # Valid: today, -1 day, +1 day
    for offset in (-1, 0, 1):
        d_str = (utc_today + timedelta(days=offset)).strftime("%Y-%m-%d")
        ev = _mk_watch_event("ev_ld_valid1", "inst_ld_001", "watch_cycle_qualified", now_ms, localDay=d_str)
        assert ev.localDay == d_str
        nev = NotificationEventInput(
            eventId="nev_ld_1",
            installId="inst_ld_001",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="posted",
            localDay=d_str,
            timestampMs=now_ms,
        )
        assert nev.localDay == d_str

    # Invalid: -2 days, +2 days, malformed
    for bad_day in (
        (utc_today - timedelta(days=2)).strftime("%Y-%m-%d"),
        (utc_today + timedelta(days=2)).strftime("%Y-%m-%d"),
        "2026/12/23",
    ):
        with pytest.raises(ValueError):
            _mk_watch_event("ev_ld_bad01", "inst_ld_001", "watch_cycle_qualified", now_ms, localDay=bad_day)
        with pytest.raises(ValueError):
            NotificationEventInput(
                eventId="nev_ld_bad",
                installId="inst_ld_001",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                localDay=bad_day,
                timestampMs=now_ms,
            )

    # Valid offline replay: event timestamp and localDay match within retention window
    replay_ts_ms = now_ms - (3 * 86_400 * 1000)
    replay_day = (utc_today - timedelta(days=3)).strftime("%Y-%m-%d")
    ev_replay = _mk_watch_event(
        "ev_ld_replay1",
        "inst_ld_001",
        "watch_cycle_qualified",
        replay_ts_ms,
        localDay=replay_day,
        isOfflineReplay=True,
    )
    assert ev_replay.localDay == replay_day
    nev_replay = NotificationEventInput(
        eventId="nev_ld_replay1",
        installId="inst_ld_001",
        domain="movies_tv",
        category="movies_resume",
        tier=3,
        outcome="posted",
        localDay=replay_day,
        timestampMs=replay_ts_ms,
    )
    assert nev_replay.localDay == replay_day

    # Invalid: beyond retention window even when timestampMs matches localDay
    stale_analytics_ts_ms = now_ms - (46 * 86_400 * 1000)
    stale_analytics_day = (utc_today - timedelta(days=46)).strftime("%Y-%m-%d")
    with pytest.raises(ValueError):
        _mk_watch_event(
            "ev_ld_stale1",
            "inst_ld_001",
            "watch_cycle_qualified",
            stale_analytics_ts_ms,
            localDay=stale_analytics_day,
            isOfflineReplay=True,
        )
    stale_notif_ts_ms = now_ms - (91 * 86_400 * 1000)
    stale_notif_day = (utc_today - timedelta(days=91)).strftime("%Y-%m-%d")
    with pytest.raises(ValueError):
        NotificationEventInput(
            eventId="nev_ld_stale1",
            installId="inst_ld_001",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="posted",
            localDay=stale_notif_day,
            timestampMs=stale_notif_ts_ms,
        )


def test_remote_config_flags_notification_policy_parity_and_experiments():
    expected_flags = {
        "next_best_watch_enabled",
        "tonights_three_enabled",
        "mood_intent_filters_enabled",
        "personalised_notification_ranking_enabled",
        "series_following_enabled",
        "release_radar_enabled",
        "watch_week_enabled",
        "recommendation_feedback_v2_enabled",
        "retention_analytics_enabled",
    }
    assert expected_flags.issubset(set(ALLOWLISTED_FEATURE_SPECS.keys()))

    # Backward compatibility: older config missing new notification/retention/experiment fields parses cleanly
    old_notif = NotificationIntelligenceControlConfig.model_validate({"globalPaused": False, "defaultDailyTier3Cap": 2})
    assert old_notif.dailyTier3Cap == 4
    assert old_notif.dailyMoviesTvCap == 3
    assert old_notif.dailyInboxCap == 2
    assert old_notif.minMoviesTvSpacingSeconds == 14400
    assert old_notif.minInboxSpacingSeconds == 21600
    assert old_notif.globalAntiBurstSpacingSeconds == 7200
    assert old_notif.moviesNudgeCooldownSeconds == 64800
    assert old_notif.fatigueCooldownMultiplier == 1.5

    base = default_config_payload()
    raw = base.model_dump(mode="json")
    raw["experiments"] = {
        "experiments": [
            {
                "id": "tonights_three_v1",
                "name": "Tonight's Three",
                "enabled": True,
                "rolloutPercent": 50,
                "variants": ["control", "treatment"],
                "primaryMetric": "weekly_qualified_return_watchers",
                "guardrails": ["abandon_rate"],
                "minSampleSize": 100,
                "policyVersion": "v2",
            },
            {
                "id": "disabled_exp",
                "name": "Inactive Experiment",
                "enabled": False,
                "rolloutPercent": 0,
            },
        ]
    }
    raw["retention"]["qualifiedWatchMinMs"] = 180000
    validated, errs = validate_config_payload(raw)
    assert validated is not None and not errs
    diffs = compute_config_diff(base, validated)
    assert any(d.startswith("retention:") for d in diffs)
    assert any(d.startswith("experiments:") for d in diffs)

    client_cfg = filter_config_for_client(validated)
    assert "intelligence" not in client_cfg
    assert client_cfg["retention"]["qualifiedWatchMinMs"] == 180000
    assert len(client_cfg["experiments"]["experiments"]) == 1
    assert client_cfg["experiments"]["experiments"][0]["id"] == "tonights_three_v1"

    # Reject min > max retention policy
    bad_raw = base.model_dump(mode="json")
    bad_raw["retention"]["qualifiedWatchMinMs"] = 700000
    bad_raw["retention"]["qualifiedWatchMaxMs"] = 600000
    bad_val, bad_errs = validate_config_payload(bad_raw)
    assert bad_val is None
    assert any(e["field"] == "retention.qualifiedWatchMinMs" for e in bad_errs)


def test_notification_intel_joined_instance_remind_later_and_capabilities():
    now_ms = int(time.time() * 1000)
    repo = InMemoryNotificationsRepository()
    events = [
        # Instance 1: posted -> opened -> actioned(play) -> resulting_playback -> resulting_qualified_watch
        NotificationEventInput(
            eventId="ni_ev_01",
            installId="inst_ni_1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="posted",
            notificationInstanceId="notif_inst_001",
            policyVersion="v2",
            timestampMs=now_ms - 5000,
        ),
        NotificationEventInput(
            eventId="ni_ev_02",
            installId="inst_ni_1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="opened",
            notificationInstanceId="notif_inst_001",
            policyVersion="v2",
            timestampMs=now_ms - 4000,
        ),
        NotificationEventInput(
            eventId="ni_ev_03",
            installId="inst_ni_1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="actioned",
            actionType="play",
            notificationInstanceId="notif_inst_001",
            policyVersion="v2",
            timestampMs=now_ms - 3000,
        ),
        NotificationEventInput(
            eventId="ni_ev_04",
            installId="inst_ni_1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="resulting_playback",
            notificationInstanceId="notif_inst_001",
            policyVersion="v2",
            timestampMs=now_ms - 2500,
        ),
        NotificationEventInput(
            eventId="ni_ev_05",
            installId="inst_ni_1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="resulting_qualified_watch",
            notificationInstanceId="notif_inst_001",
            policyVersion="v2",
            timestampMs=now_ms - 2000,
        ),
        # Instance 2: posted -> actioned(remind_later) -> MUST NOT inflate positive openRate!
        NotificationEventInput(
            eventId="ni_ev_06",
            installId="inst_ni_2",
            domain="inbox",
            category="inbox_digest",
            tier=3,
            outcome="posted",
            notificationInstanceId="notif_inst_002",
            policyVersion="v2",
            timestampMs=now_ms - 1800,
        ),
        NotificationEventInput(
            eventId="ni_ev_07",
            installId="inst_ni_2",
            domain="inbox",
            category="inbox_digest",
            tier=3,
            outcome="actioned",
            actionType="remind_later",
            notificationInstanceId="notif_inst_002",
            policyVersion="v2",
            timestampMs=now_ms - 1700,
        ),
        # Instance 3: posted only (unengaged)
        NotificationEventInput(
            eventId="ni_ev_08",
            installId="inst_ni_3",
            domain="movies_tv",
            category="movies_discovery",
            tier=3,
            outcome="posted",
            notificationInstanceId="notif_inst_003",
            policyVersion="v2",
            timestampMs=now_ms - 1600,
        ),
        # Deferred & candidate_expired
        NotificationEventInput(
            eventId="ni_ev_09",
            installId="inst_ni_3",
            domain="movies_tv",
            category="movies_discovery",
            tier=3,
            outcome="deferred",
            notificationInstanceId="notif_inst_004",
            timestampMs=now_ms - 1500,
        ),
        NotificationEventInput(
            eventId="ni_ev_10",
            installId="inst_ni_3",
            domain="movies_tv",
            category="movies_discovery",
            tier=3,
            outcome="candidate_expired",
            notificationInstanceId="notif_inst_004",
            timestampMs=now_ms - 1400,
        ),
    ]
    repo.ingest_events(events, now_ms=now_ms)
    ov = repo.get_overview(range_key="7d", now_ms=now_ms)

    assert ov["telemetryCapabilities"]["scheduledEmitted"] is True
    assert ov["telemetryCapabilities"]["tier1RemindersReportedOnPost"] is True
    assert ov["telemetryCapabilities"]["instanceAttributionSupported"] is True
    assert ov["telemetryCapabilities"]["deferredEmitted"] is True
    assert ov["effectivePolicy"]["dailyTier3Cap"] == 4
    assert ov["effectivePolicy"]["dailyMoviesTvCap"] == 3
    assert ov["effectivePolicy"]["dailyInboxCap"] == 2
    assert ov["effectivePolicy"]["minMoviesTvSpacingSeconds"] == 14400
    assert ov["effectivePolicy"]["minInboxSpacingSeconds"] == 21600
    assert ov["effectivePolicy"]["globalAntiBurstSpacingSeconds"] == 7200
    assert ov["effectivePolicy"]["moviesNudgeCooldownSeconds"] == 64800
    assert ov["effectivePolicy"]["fatigueCooldownMultiplier"] == 1.5

    assert ov["totals"]["postedToOs"] == 3
    assert ov["totals"]["delivered"] == 3
    assert "does not prove human attention" in ov["attentionNote"]
    # Joined per-instance: inst_001 engaged (even with both opened+actioned!), inst_002 actioned(remind_later), inst_003 unengaged
    assert ov["totals"]["unengaged"] == 1
    # Only inst_001 counts as positive open -> 1/3 = 0.3333 (remind_later excluded!)
    assert ov["totals"]["openRate"] == 0.3333
    assert ov["funnel"]["deferred"] == 1
    assert ov["funnel"]["candidate_expired"] == 1
    assert ov["funnel"]["resulting_playback"] == 1
    assert ov["funnel"]["resulting_qualified_watch"] == 1


def test_ai_digest_cache_and_per_install_rate_limit(monkeypatch):
    digest_transcribe.reset_digest_cache_and_limits()
    calls = {"n": 0}

    class _FakeGateway:
        async def generate_structured(self, **kwargs):
            calls["n"] += 1
            return SimpleNamespace(
                parsedJson={"title": f"Digest #{calls['n']}", "body": "Quiet summary of saved items."},
                model="gemini-test",
                text="",
            )

    monkeypatch.setattr(digest_transcribe, "get_model_gateway", lambda: _FakeGateway())

    req = digest_transcribe.DigestRequest(
        digestType="EVENING",
        entityKey="list_1",
        stateHash="hash_abc",
        locale="en",
        pendingCount=2,
        topTopics=["sci-fi"],
        installId="inst_rl_1",
    )
    r1 = asyncio.run(digest_transcribe.generate_digest_copy(req))
    assert r1.source == "ai"
    assert r1.title == "Digest #1"
    assert calls["n"] == 1

    # Second identical call hits 24h TTL cache -> no extra Gemini call
    r2 = asyncio.run(digest_transcribe.generate_digest_copy(req))
    assert r2.source == "ai"
    assert r2.title == "Digest #1"
    assert calls["n"] == 1

    # 11 more unique requests succeed (total 12 Gemini calls allowed per install/hour)
    for idx in range(11):
        unique_req = req.model_copy(update={"stateHash": f"hash_{idx}"})
        res = asyncio.run(digest_transcribe.generate_digest_copy(unique_req))
        assert res.source == "ai"
    assert calls["n"] == 12

    # 13th unique request for same install hits rate limit -> clean fallback
    limited_req = req.model_copy(update={"stateHash": "hash_over_limit"})
    r_lim = asyncio.run(digest_transcribe.generate_digest_copy(limited_req))
    assert r_lim.source == "fallback"
    assert calls["n"] == 12

    # Different install still has its own budget
    other_req = req.model_copy(update={"installId": "inst_rl_2", "stateHash": "hash_other"})
    r_other = asyncio.run(digest_transcribe.generate_digest_copy(other_req))
    assert r_other.source == "ai"
    assert calls["n"] == 13


def test_sqlite_backend_reporting_and_admin_endpoints(monkeypatch, tmp_path):
    db_file = tmp_path / "laterbox_test.db"
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    monkeypatch.setenv("LATERBOX_SQLITE_DB_PATH", str(db_file))
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")
    reset_sqlite_firestore_clients_for_testing()

    analytics_repo = FirestoreAnalyticsRepository()
    notif_repo = FirestoreNotificationsRepository()
    cfg_repo = InMemoryConfigRepository()
    set_analytics_repository_for_testing(analytics_repo)
    set_notifications_repository_for_testing(notif_repo)
    config_service.set_config_repository_for_testing(cfg_repo)
    client = TestClient(api.app)

    try:
        stats = analytics_repo.get_operational_stats()
        assert stats["storageBackend"] == "sqlite"

        # Unauthenticated admin requests must fail
        assert client.get("/config/v1/admin/analytics/watch-retention").status_code in (401, 403)
        assert client.get("/config/v1/admin/analytics/experiments").status_code in (401, 403)

        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin_1", email="admin@laterbox.app"
        )

        now_ms = int(time.time() * 1000)
        events = []
        for i in range(10):
            events.append(
                {
                    "eventId": f"ev_sql_{i:04d}_d0",
                    "eventType": "watch_cycle_qualified",
                    "installId": f"inst_sql_{i:04d}",
                    "sessionId": f"sess_sql_{i:04d}",
                    "versionCode": 250,
                    "versionName": "1.0.250",
                    "entryPoint": "tonights_three",
                    "experimentId": "exp_t3",
                    "experimentArm": "treatment" if i % 2 == 0 else "control",
                    "timestampMs": now_ms - 86_400_000,
                }
            )
        events.append(
            {
                "eventId": "ev_sql_ret_0001",
                "eventType": "watch_cycle_qualified",
                "installId": "inst_sql_0000",
                "sessionId": "sess_sql_ret1",
                "versionCode": 250,
                "versionName": "1.0.250",
                "entryPoint": "tonights_three",
                "experimentId": "exp_t3",
                "experimentArm": "treatment",
                "timestampMs": now_ms - 10_000,
            }
        )
        r_ing = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json={"events": events})
        assert r_ing.status_code == 200
        assert r_ing.json()["acceptedCount"] == 11

        wr = client.get("/config/v1/admin/analytics/watch-retention?days=30")
        assert wr.status_code == 200
        body = wr.json()
        for key in (
            "northStar",
            "cohorts",
            "watchFunnel",
            "playbackQuality",
            "recommendationQuality",
            "notificationEffectiveness",
            "watchlistAndFollowing",
            "experiments",
            "dataQuality",
        ):
            assert key in body
        assert body["dataQuality"]["storageBackend"] == "sqlite"
        assert body["northStar"]["suppressed"] is False
        assert body["northStar"]["eligibleInstallations"] == 10
        assert body["northStar"]["weeklyQualifiedReturnWatchers"] == 1

        exp_resp = client.get("/config/v1/admin/analytics/experiments?days=30")
        assert exp_resp.status_code == 200
        exps = exp_resp.json()["experiments"]
        t3 = next(e for e in exps if e["id"] == "exp_t3")
        assert t3["status"] == "insufficient_sample"
        assert all(arm["suppressed"] is True for arm in t3["arms"])  # 5 per arm < 10

        # Also verify SQLite notification instance join end-to-end
        notif_repo.ingest_events(
            [
                NotificationEventInput(
                    eventId="sq_ni_1",
                    installId="inst_sql_0000",
                    domain="movies_tv",
                    category="movies_resume",
                    tier=3,
                    outcome="posted",
                    notificationInstanceId="sq_inst_1",
                    timestampMs=now_ms - 2000,
                ),
                NotificationEventInput(
                    eventId="sq_ni_2",
                    installId="inst_sql_0000",
                    domain="movies_tv",
                    category="movies_resume",
                    tier=3,
                    outcome="opened",
                    notificationInstanceId="sq_inst_1",
                    timestampMs=now_ms - 1000,
                ),
                NotificationEventInput(
                    eventId="sq_ni_3",
                    installId="inst_sql_0000",
                    domain="movies_tv",
                    category="movies_resume",
                    tier=3,
                    outcome="actioned",
                    actionType="play",
                    notificationInstanceId="sq_inst_1",
                    timestampMs=now_ms - 500,
                ),
            ],
            now_ms=now_ms,
        )
        n_ov = notif_repo.get_overview(range_key="7d", now_ms=now_ms)
        assert n_ov["totals"]["unengaged"] == 0
        assert n_ov["totals"]["openRate"] == 1.0
        assert n_ov["reconciliation"]["instanceJoinUsed"] is True
    finally:
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_analytics_repository_for_testing(None)
        set_notifications_repository_for_testing(None)
        config_service.set_config_repository_for_testing(None)
        reset_sqlite_firestore_clients_for_testing()
