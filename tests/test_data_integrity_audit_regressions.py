"""Regression tests covering all data-integrity, reconciliation, and concurrency fixes from the audit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import api
from analytics.models import AnalyticsEventInput
from analytics.repository import (
    FirestoreAnalyticsRepository,
    InMemoryAnalyticsRepository,
    _format_installs_history_response,
)
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
from config.validation import validate_config_payload
from ei.v3_models import CatalogRecordV3, ConsentUpdateRequestV3, FeedbackEventV3
from ei.v3_repository import EiV3Repository
from gateway.models import GatewayError, GatewayErrorKind, GatewayRequestOptions
from gateway.service import ModelGateway
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import (
    FirestoreNotificationsRepository,
    InMemoryNotificationsRepository,
)
from status_monitoring.alerts import evaluate_and_send_transition_alerts
from status_monitoring.checker import run_status_check
from status_monitoring.models import ServiceCheckResult, StatusCheckRun
from status_monitoring.repository import (
    InMemoryStatusRepository,
    _update_incidents,
)
from traffic.classifier import classify_request
from traffic.store import TrafficStore


# ---------------------------------------------------------------------------
# 1. Analytics & Geo integrity
# ---------------------------------------------------------------------------


def test_analytics_excludes_lifecycle_events_and_handles_zero_error_rate():
    base_ms = int(datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: base_ms)

    empty_ov = repo.get_overview("4d", now_ms=base_ms)
    assert empty_ov["kpis"]["errorRatePercent"] is None
    assert empty_ov["kpis"]["stickinessPercent"] is None
    assert empty_ov["kpis"]["screensPerSession"] is None
    dq = empty_ov["dataQuality"]
    assert dq["cacheStatus"] == "bypass"
    assert dq["windowSemantics"] == "utc_calendar_days"
    assert dq["truncated"] == {"liveSessions": False, "installs": False, "sessionWindows": False}
    assert dq["limits"] == {"liveSessions": 500, "installs": 2000, "sessionWindows": 2000}
    assert dq["droppedContradictoryBuckets"] == 0
    assert dq["backfilledSessionBuckets"] == 0
    assert dq["versionCoveragePercent"] == 100.0

    # Only lifecycle/version events -> rawSignalsCount=2, eventsCount=0, errorRatePercent=None
    repo.ingest_events(
        [
            AnalyticsEventInput(
                eventId="evt_end_001",
                eventType="app_session_ended",
                installId="inst_lc_1",
                sessionId="sess_lc_1",
                versionCode=1100,
                versionName="1.1.0",
                timestampMs=base_ms - 10_000,
            ),
            AnalyticsEventInput(
                eventId="evt_ver_001",
                eventType="application_version_seen",
                installId="inst_lc_1",
                sessionId="sess_lc_1",
                versionCode=1100,
                versionName="1.1.0",
                timestampMs=base_ms - 5_000,
            ),
        ],
        now_ms=base_ms,
    )
    ov = repo.get_overview("24h", now_ms=base_ms)
    assert ov["kpis"]["totalEvents"] == 0
    assert ov["kpis"]["totalRawSignals"] == 2
    assert ov["kpis"]["errorRatePercent"] is None


def test_analytics_inmemory_out_of_order_first_seen_does_not_double_count_days():
    day2 = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    day1 = day2 - timedelta(days=1)
    day2_ms = int(day2.timestamp() * 1000)
    day1_ms = int(day1.timestamp() * 1000)

    repo = InMemoryAnalyticsRepository(clock_ms=lambda: day2_ms)
    repo.ingest_events(
        [
            AnalyticsEventInput(
                eventId="evt_ooo_d2",
                eventType="app_session_started",
                installId="inst_ooo_1",
                sessionId="sess_ooo_2",
                versionCode=1100,
                versionName="1.1.0",
                timestampMs=day2_ms - 1000,
            )
        ],
        now_ms=day2_ms,
    )
    repo.ingest_events(
        [
            AnalyticsEventInput(
                eventId="evt_ooo_d1",
                eventType="app_session_started",
                installId="inst_ooo_1",
                sessionId="sess_ooo_1",
                versionCode=1100,
                versionName="1.1.0",
                timestampMs=day1_ms,
            )
        ],
        now_ms=day2_ms,
    )
    hist = repo.get_installs_history("7d", now_ms=day2_ms)
    assert hist["totalInRange"] == 1
    assert hist["trackedTotal"] == 1
    by_day = {p["day"]: p["count"] for p in hist["points"]}
    assert by_day["2026-12-17"] == 1
    assert by_day["2026-12-18"] == 0


def test_analytics_firestore_4d_enforcement_strips_kind_prefix_and_reports_other_versions():
    now_dt = datetime.now(timezone.utc)
    today_key = now_dt.strftime("%Y-%m-%d")
    now_ms = int(now_dt.timestamp() * 1000)

    class _Snap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data) if self._data is not None else None

    class _DocRef:
        def __init__(self, col_name, doc_id):
            self.col_name = col_name
            self.id = doc_id

        def get(self):
            return _Snap(self.id, store.get(self.col_name, {}).get(self.id))

    class _Query:
        def __init__(self, docs):
            self._docs = docs

        def order_by(self, *args, **kwargs):
            return self

        def limit(self, n):
            return _Query(self._docs[:n])

        def stream(self):
            return iter(self._docs)

    class _Col:
        def __init__(self, name):
            self.name = name

        def document(self, doc_id):
            return _DocRef(self.name, doc_id)

        def where(self, *args, **kwargs):
            return _Query([_Snap(k, v) for k, v in store.get(self.name, {}).items()])

    installs = {
        f"inst_{i}": {
            "installId": f"inst_{i}",
            "lastSeenAtMs": now_ms - 1000,
            "lastActivityAtMs": now_ms - 1000,
            "versionName": f"1.0.{i}",
            "versionCode": 100 + i,
        }
        for i in range(10)
    }
    store = {
        "p_analytics_daily": {
            today_key: {
                "eventsCount": 10,
                "enforcementChecks": {"android:supported": 4, "android:below_minimum": 2},
            }
        },
        "p_analytics_installs": installs,
        "p_analytics_meta": {
            "lifetime_counters": {"seededAtMs": now_ms, "totalInstalls": 10}
        },
    }

    class _Db:
        def collection(self, name):
            return _Col(name)

        def get_all(self, refs):
            return [r.get() for r in refs]

    repo = FirestoreAnalyticsRepository(prefix="p")
    repo._cached_db = _Db()
    repo._cached_db_id = ""
    ov = repo.get_overview("4d", now_ms=now_ms, force_refresh=True)
    assert ov["versionEnforcementSummary"]["supported"] == 4
    assert ov["versionEnforcementSummary"]["belowMinimum"] == 2
    assert len(ov["versionDistribution"]) == 8
    assert ov["otherVersionsCount"] == 2
    assert ov["otherVersionsSharePercent"] == 20.0
    assert ov["dataQuality"]["versionDistributionTruncated"] is True


def test_analytics_route_does_not_mutate_cached_overview_dict():
    import analytics.routes as analytics_routes

    cached = {
        "range": "4d",
        "kpis": {},
        "versionEnforcementSummary": {"mode": "disabled"},
    }
    fake_repo = MagicMock()
    fake_repo.get_overview.return_value = cached
    fake_repo.get_operational_stats.return_value = {"firestoreReads": 1}

    api.app.dependency_overrides[analytics_routes.config_auth.require_admin_auth] = lambda: AdminPrincipal(
        uid="u1", email="a@laterbox.xyz", authTime=0
    )
    try:
        with patch.object(analytics_routes, "get_analytics_repository", return_value=fake_repo):
            client = TestClient(api.app)
            resp = client.get("/config/v1/admin/analytics/overview?range=4d")
            assert resp.status_code == 200
            assert "operationalStats" not in cached
    finally:
        api.app.dependency_overrides.pop(analytics_routes.config_auth.require_admin_auth, None)


def test_installs_history_no_false_gap_when_all_lifetime_installs_tracked():
    now_dt = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    res = _format_installs_history_response(
        range_key="30d",
        now_dt=now_dt,
        counts_by_day={"2026-12-12": 4, "2026-12-18": 6},
        lifetime_installs=10,
        lifetime_installs_exact=True,
    )
    assert res["hasHistoricalGap"] is False


def test_analytics_batch_clears_cache_on_activity_and_retries_already_exists():
    class _AlreadyExists(Exception):
        pass

    class _Snap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data) if self._data is not None else None

    class _DocRef:
        def __init__(self, col_name, doc_id, docs):
            self.col_name = col_name
            self.id = doc_id
            self._docs = docs

        def get(self):
            return _Snap(self.id, self._docs.get(self.col_name, {}).get(self.id))

    class _Batch:
        def __init__(self, db):
            self._db = db
            self._ops = []

        def create(self, ref, data):
            self._ops.append(("create", ref, data))

        def set(self, ref, data, merge=False):
            self._ops.append(("set", ref, data))

        def commit(self):
            self._db.commits += 1
            if self._db.commits == 1:
                self._db.docs.setdefault("t_analytics_events", {})["ev_race_1"] = {"state": "applied"}
                raise _AlreadyExists("Document already exists")
            for kind, ref, data in self._ops:
                self._db.docs.setdefault(ref.col_name, {})[ref.id] = data

    class _Col:
        def __init__(self, name, docs):
            self.name = name
            self._docs = docs

        def document(self, doc_id):
            return _DocRef(self.name, doc_id, self._docs)

    class _Db:
        def __init__(self):
            self.docs = {}
            self.commits = 0

        def collection(self, name):
            return _Col(name, self.docs)

        def get_all(self, refs):
            return [r.get() for r in refs]

        def batch(self):
            return _Batch(self)

    db = _Db()
    repo = FirestoreAnalyticsRepository(prefix="t")
    repo._cached_db = db
    repo._cached_db_id = ""
    repo._overview_cache["4d"] = ({"range": "4d"}, 10**12)
    now_ms = 1_765_000_000_000

    res = repo.ingest_events(
        [
            AnalyticsEventInput(
                eventId="ev_race_1",
                eventType="screen_viewed",
                screenId="inbox",
                installId="inst_r_1",
                sessionId="sess_r_1",
                versionName="1.1.0",
                versionCode=1100,
                timestampMs=now_ms,
            ),
            AnalyticsEventInput(
                eventId="ev_race_2",
                eventType="screen_viewed",
                screenId="movies",
                installId="inst_r_1",
                sessionId="sess_r_1",
                versionName="1.1.0",
                versionCode=1100,
                timestampMs=now_ms + 1000,
            ),
        ],
        now_ms=now_ms + 2000,
    )
    assert db.commits == 2
    assert res["acceptedCount"] == 1
    assert res["skippedDuplicates"] == 1
    assert "4d" not in repo._overview_cache


# ---------------------------------------------------------------------------
# 2. Traffic monitoring integrity
# ---------------------------------------------------------------------------


def test_traffic_classifier_hardens_docs_oauth_and_tts_prefix():
    assert classify_request("GET", "/docs/oauth2-redirect") == ("excluded", "docs_preflight") or (
        classify_request("GET", "/docs/oauth2-redirect").category_id == "docs_preflight"
    )
    assert classify_request("GET", "/api/assistant/tts-evil").category_id == "other_unclassified"
    assert classify_request("POST", "/api/assistant/tts").category_id == "assistant_ai"


def test_traffic_store_7d_live_rates_sawtooth_and_remote_unavailable(tmp_path):
    now_dt = datetime(2026, 12, 19, 15, 30, 30, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    prev_min_ms = ((now_ms // 60_000) - 1) * 60_000

    store = TrafficStore(
        db_path=str(tmp_path / "t.db"),
        environment="production",
        enable_background_thread=False,
        clock_ms=lambda: now_ms,
    )
    # 10 requests in previous minute + 4 in current minute (offset=30s -> tail_weight=0.5 -> 4 + 5 = 9)
    for _ in range(10):
        store.record_request(method="GET", path="/movies", status_code=200, latency_ms=20.0, timestamp_ms=prev_min_ms)
    for _ in range(4):
        store.record_request(method="GET", path="/movies", status_code=200, latency_ms=20.0, timestamp_ms=now_ms)
    store.flush_local()

    ov = store.get_overview(range_key="7d", environment="production", now_ms=now_ms)
    assert ov["summary"]["requestsLastMinute"] == 9
    assert "AcquisitionSource.DirectHttp" not in ov["downloadsNote"]

    # Local SQLite without Firestore must NOT mark pending cloud staleness
    assert ov["storageMode"] == "sqlite_local"
    assert ov["isStale"] is False

    # Remote env without Firestore must report remote_unavailable with lastUpdatedAt=None
    rem = store.get_overview(range_key="24h", environment="staging", now_ms=now_ms)
    assert rem["storageMode"] == "remote_unavailable"
    assert rem["lastUpdatedAt"] is None


def test_traffic_store_cleanup_prunes_pending_tables(tmp_path):
    import sqlite3

    now_ms = int(datetime(2026, 12, 19, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    old_ms = now_ms - 40 * 86_400_000
    db_path = str(tmp_path / "cleanup.db")
    store = TrafficStore(
        db_path=db_path,
        environment="production",
        enable_background_thread=False,
        firestore_db_factory=lambda: None,
        clock_ms=lambda: now_ms,
    )
    store.record_request(method="GET", path="/movies", status_code=200, timestamp_ms=old_ms)
    store.flush_local()
    deleted = store.cleanup_expired(now_ms=now_ms)
    assert deleted >= 2
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM traffic_cloud_pending").fetchone()[0] == 0
    conn.close()


# ---------------------------------------------------------------------------
# 3. System Status integrity
# ---------------------------------------------------------------------------


def test_status_checker_scores_core_api_from_traffic_and_fixes_low_volume_and_modern_keys():
    now_ms = 1_765_000_000_000
    run = run_status_check(
        now_ms=now_ms,
        analytics_overview={
            "windowHours": 2,
            "kpis": {"totalEvents": 20},
            "errorBreakdown": [
                {"id": "stream_resolution_failed", "count": 1},
                {"id": "playback_error", "count": 1},
                {"id": "download_error", "count": 3},
            ],
            "performanceSummary": [
                {"id": "stream_resolve_ms", "count": 0, "avgMs": None},
                {"id": "catalogue_load_ms", "count": 15, "avgMs": 2000, "p95Ms": 9500},
            ],
            "topFeatures": [{"id": "media_download", "count": 3}],
        },
        traffic_overview={
            "storageMode": "sqlite_local",
            "summary": {"totalRequests": 20, "serverErrorRequests": 6},
            "services": [{"requests": 20, "avgLatencyMs": 145.0}],
        },
        maintenance_state=(True, "partial"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "recentQuotaErrors": 0},
        ei_sync_state={"status": "FAILED", "lastSuccessfulSyncAtMs": now_ms - 600_000},
        gateway_metrics={"globalPaused": False, "openCircuits": {"gemini-3-flash": 45.0}},
        catalogue_probe_fn=lambda: (True, 120, "OK", None),
        search_probe_fn=lambda: (True, 100, "OK", None),
        firestore_probe_fn=lambda: (True, 3200, "Slow FS", None),
        auth_ready_fn=lambda: (True, "OK"),
    )
    # core_api scored from traffic_overview (30% 5xx >= 5 errors -> dampened outage -> degraded on streak 0)
    assert run.services["core_api"].source == "traffic_metrics"
    assert run.services["core_api"].latencyMs == 145
    assert run.services["core_api"].dampened is True
    # catalogue p95 > 8000 -> high_latency (not metadata_fetch_error)
    assert run.services["catalogue"].failureCategory == "high_latency"
    # low-volume 1/1 failure -> degraded (not operational)
    assert run.services["streaming_resolution"].status == "degraded"
    assert run.services["streaming_playback"].status == "degraded"
    # download total = max(3, 3) = 3 (not double-counted 6)
    assert run.services["downloads"].sampleCount == 3
    # firestore slow latency message does NOT print fake quota errors
    assert "Quota errors observed" not in run.services["firestore"].diagnostic
    assert run.services["firestore"].failureCategory == "firestore_latency"
    # modern gateway openCircuits recognized
    assert run.services["ei_ai"].status == "degraded"
    assert run.services["ei_ai"].failureCategory == "gateway_circuit_open"


def test_status_incidents_auto_close_unknown_and_multi_hop_recovery_alert(monkeypatch):
    monkeypatch.setenv("LATERBOX_NTFY_TOPIC_URL", "https://ntfy.example/test-topic")
    t0 = 1_765_000_000_000
    t_later = t0 + 5 * 3_600_000

    inc_list = [
        {
            "id": "inc_old",
            "serviceId": "downloads",
            "serviceName": "Download Service",
            "severity": "degraded",
            "status": "ongoing",
            "startedAtIso": "2026-12-10T00:00:00Z",
            "startedAtMs": t0,
            "summary": "Download spike",
        }
    ]
    run_unk = StatusCheckRun(
        checkedAtMs=t_later,
        checkedAtIso="2026-12-10T05:00:00Z",
        overallStatus="unknown",
        services={
            "downloads": ServiceCheckResult(
                serviceId="downloads",
                status="unknown",
                rawStatus="unknown",
                checkedAtMs=t_later,
            )
        },
    )
    updated = _update_incidents(inc_list, run_unk)
    assert updated[0]["status"] == "resolved"
    assert "auto-closed" in updated[0]["summary"]

    # Multi-hop recovery: alerted_outage_ids tracks 'search' even if previous status was 'unknown'
    run_rec = StatusCheckRun(
        checkedAtMs=t_later,
        checkedAtIso="2026-12-10T05:00:00Z",
        overallStatus="operational",
        services={
            "search": ServiceCheckResult(
                serviceId="search",
                status="operational",
                rawStatus="operational",
                checkedAtMs=t_later,
            )
        },
    )
    events = evaluate_and_send_transition_alerts(
        {"search": "unknown"},
        run_rec,
        alerted_outage_ids={"search"},
        http_post_fn=lambda url, hdrs, body, timeout: (200, "ok"),
    )
    assert len(events) == 1
    assert events[0]["transition"] == "recovered"
    assert events[0]["sent"] is True


# ---------------------------------------------------------------------------
# 4. Model Gateway, EI, Notifications, Config & Releases integrity
# ---------------------------------------------------------------------------


def test_model_gateway_day_rollover_clears_breakdowns_and_marks_scope():
    gw = ModelGateway()
    gw._task_counts["assistant_reasoning"] = 5
    gw._task_costs["assistant_reasoning"] = 0.05
    gw._fallback_counts["assistant_reasoning"] = 2
    gw._error_counts["TIMEOUT"] = 1
    gw._model_stats["m1"] = {"requests": 5, "errors": 0, "inputTokens": 100, "outputTokens": 50, "cachedTokens": 0, "estimatedCostUsd": 0.05, "totalLatencyMs": 500}
    gw._cache_hits = 10
    gw._cache_misses = 3
    gw._day_key = "1999-01-01"

    snap = gw.get_metrics_snapshot()
    assert snap["telemetryScope"] == "worker_process"
    assert snap["costIsEstimated"] is True
    assert snap["taskCounts"] == {}
    assert snap["taskCostsUsd"] == {}
    assert snap["fallbackCounts"] == {}
    assert snap["errorCounts"] == {}
    assert snap["models"] == {}
    assert snap["cacheHits"] == 0
    assert snap["cacheMisses"] == 0


def test_ei_v3_completed_flag_only_counts_playback_actions_and_exposes_scope():
    repo = EiV3Repository()
    now_ms = 1_765_000_000_000
    events = [
        FeedbackEventV3(
            feedbackId="fb_imp_1",
            recommendationId="rec_1",
            mediaKey="moviebox:1",
            action="impression",
            completed=True,  # stray flag on impression must NOT count as completion
            createdAtMs=now_ms,
        ),
        FeedbackEventV3(
            feedbackId="fb_play_1",
            recommendationId="rec_1",
            mediaKey="moviebox:1",
            action="playback_complete",
            completed=True,
            createdAtMs=now_ms + 1000,
        ),
    ]
    repo.set_consent("acct:u1", ConsentUpdateRequestV3(cloudPersonalizationConsent=True, consentSource="test"))
    _, _, metrics = repo.ingest_feedback("acct:u1", events)
    assert metrics.impressions == 1
    assert metrics.completions == 1
    op_stats = repo.get_operational_stats()
    assert op_stats["storageBackend"] == "in_memory"
    assert op_stats["statsScope"] == "worker_process"


def test_notifications_models_and_negative_action_exclusion():
    ev_sup = NotificationEventInput(
        eventId="nev_sup_1",
        installId="inst_n1",
        domain="movies_tv",
        category="movies_resume",
        tier=3,
        outcome="suppressed",
        timestampMs=1_765_000_000_000,
    )
    assert ev_sup.suppressionReason == "unspecified"

    with pytest.raises(Exception):
        NotificationEventInput(
            eventId="nev_bad_act",
            installId="inst_n1",
            domain="movies_tv",
            category="movies_resume",
            tier=3,
            outcome="actioned",
            actionType="not_a_real_action",
            timestampMs=1_765_000_000_000,
        )

    repo = InMemoryNotificationsRepository()
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    repo.ingest_events(
        [
            NotificationEventInput(
                eventId="nev_p1",
                installId="inst_n1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="posted",
                localHour=14,
                timestampMs=now_ms,
            ),
            NotificationEventInput(
                eventId="nev_neg1",
                installId="inst_n1",
                domain="movies_tv",
                category="movies_resume",
                tier=3,
                outcome="actioned",
                actionType="not_interested",
                localHour=14,
                timestampMs=now_ms + 1000,
            ),
        ],
        now_ms=now_ms + 2000,
    )
    ov = repo.get_overview("7d", now_ms=now_ms + 2000)
    assert ov["totals"]["actioned"] == 1
    assert ov["totals"]["negativeActions"] == 1
    assert ov["totals"]["openRate"] == 0.0
    assert ov["byTier"][2]["opened"] == 0
    assert ov["byTier"][2]["actioned"] == 1
    assert ov["hourlyPerformance"][14]["opened"] == 0
    assert ov["hourlyPerformance"][14]["actioned"] == 1
    assert ov["windowSemantics"] == "utc_calendar_days"


def test_config_validation_brackets_whitespace_and_admin_overview_summaries():
    payload = default_config_payload().model_dump(mode="json")
    payload["intelligence"]["pausedReason"] = "<script>alert(1)</script>"
    payload["announcements"] = [
        {
            "id": "ann_ws",
            "title": "Hello",
            "message": "   ",
            "surface": "movies",
            "enabled": True,
        }
    ]
    model, errs = validate_config_payload(payload)
    assert model is None
    fields = {e["field"] for e in errs}
    assert "intelligence.pausedReason" in fields
    assert "announcements[0].message" in fields

    cfg_repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(cfg_repo)
    try:
        ov = config_service.get_admin_overview()
        assert "draftIsStale" in ov
        assert "maintenanceActiveNow" in ov
        assert "normalStripActiveNow" in ov
        assert "activeAnnouncementCount" in ov
        assert "totalAnnouncementCount" in ov
        assert "intelligenceSummary" in ov
        assert "disabledModelCount" in ov["intelligenceSummary"]
        assert "notificationsSummary" in ov
        assert "moviesTvNotificationsEnabled" in ov["notificationsSummary"]
        assert "minTier3SpacingSeconds" in ov["notificationsSummary"]
    finally:
        config_service.set_config_repository_for_testing(None)


def test_updates_release_catalogue_does_not_promote_older_release_as_latest():
    import updates

    raw_list = [
        {"tag_name": "v1.2.0", "draft": False, "prerelease": False, "published_at": "2026-12-19T00:00:00Z"},
        {"tag_name": "v1.1.0", "draft": False, "prerelease": False, "published_at": "2026-12-10T00:00:00Z"},
    ]
    fake_resp = MagicMock(status_code=200)
    fake_resp.json.return_value = raw_list

    with (
        patch.object(updates, "_github_request", return_value=fake_resp),
        patch.object(
            updates,
            "_resolve_release_version_code",
            side_effect=lambda repo, rel, force_refresh=False: None if rel["tag_name"] == "v1.2.0" else 1100,
        ),
    ):
        cat = updates.get_release_catalogue(force_refresh=True)
        assert cat["latest"] is None
        assert cat["latestUnresolvedTag"] == "v1.2.0"
        assert cat["releases"][0]["tagName"] == "v1.1.0"
        assert cat["releases"][0]["isLatest"] is False


def test_firestore_rest_transport_caps_retry_deadlines_and_fails_fast_on_503(monkeypatch):
    import google.api_core.retry.retry_base as rb
    import google.api_core.retry.retry_unary as ru
    import google.auth.credentials
    import requests
    from google.cloud import firestore_v1
    from config.repository import FirestoreConfigRepository

    client = firestore_v1.Client(
        project="laterbox-test",
        credentials=google.auth.credentials.AnonymousCredentials(),
    )
    client = FirestoreConfigRepository._configure_rest_transport(client)
    transport = client._transport
    for name in ("get_document", "run_query", "batch_get_documents"):
        stub = getattr(transport, name)
        wrapped = transport._wrapped_methods[stub]
        assert wrapped._timeout <= 10.0
        assert wrapped._retry._deadline <= 12.0
        assert wrapped._retry._maximum <= 2.0

    sim_t = [1000.0]
    sleeps = []
    monkeypatch.setattr(ru.time, "sleep", lambda s: (sleeps.append(s), sim_t.__setitem__(0, sim_t[0] + s)))
    monkeypatch.setattr(rb.time, "monotonic", lambda: sim_t[0])

    def _fake_503(method, url, **kwargs):
        r = requests.Response()
        r.status_code = 503
        r._content = b'{"error": {"code": 503, "message": "Service unavailable.", "status": "UNAVAILABLE"}}'
        r.headers["Content-Type"] = "application/json"
        r.url = url
        r.request = requests.Request(method, url).prepare()
        return r

    monkeypatch.setattr(transport._session, "request", _fake_503)
    with pytest.raises(Exception):
        list(client.collection("laterbox_analytics_installs").limit(10).stream(timeout=10.0))
    assert sum(sleeps) < 15.0


def test_traffic_store_uses_cached_rest_transport(tmp_path, monkeypatch):
    from config.repository import FirestoreConfigRepository
    from traffic.store import TrafficStore

    client_calls = 0
    configure_calls = 0
    sentinel_client = object()

    class _FakeFbFirestore:
        def client(self, **kwargs):
            nonlocal client_calls
            client_calls += 1
            return sentinel_client

    def _fake_configure(c):
        nonlocal configure_calls
        configure_calls += 1
        return c

    monkeypatch.setattr("traffic.store._has_firestore_creds", lambda: True)
    monkeypatch.setattr("traffic.store._get_fb_firestore", lambda: _FakeFbFirestore())
    monkeypatch.setattr("config.auth.get_firebase_app", lambda: object())
    monkeypatch.setattr(FirestoreConfigRepository, "_configure_rest_transport", staticmethod(_fake_configure))

    store = TrafficStore(db_path=str(tmp_path / "traffic.db"), environment="staging", enable_background_thread=False)
    c1 = store._get_firestore_db()
    c2 = store._get_firestore_db()
    assert c1 is sentinel_client
    assert c2 is sentinel_client
    assert client_calls == 1
    assert configure_calls == 1

    store._reset_firestore_db()
    c3 = store._get_firestore_db()
    assert c3 is sentinel_client
    assert client_calls == 2
    assert configure_calls == 2


def test_admin_session_cookie_cache_coalesces_and_invalidates_on_revoke_and_reset(monkeypatch):
    import time
    from config import auth as config_auth

    config_auth.reset_auth_state()
    verify_calls = 0
    revoked_uids = []
    fake_app = object()

    class _FakeFbAuth:
        @staticmethod
        def verify_session_cookie(cookie, app=None, check_revoked=True):
            nonlocal verify_calls
            verify_calls += 1
            assert check_revoked is True
            return {
                "uid": "admin-1",
                "email": "admin@laterbox.xyz",
                "admin": True,
                "auth_time": 1700000000,
                "exp": int(time.time()) + 3600,
            }

        @staticmethod
        def revoke_refresh_tokens(uid, app=None):
            revoked_uids.append(uid)

    monkeypatch.setattr(config_auth, "_ensure_firebase_sdk", lambda: (object(), _FakeFbAuth, object()))
    monkeypatch.setattr(config_auth, "get_firebase_app", lambda: fake_app)

    try:
        p1 = config_auth.verify_firebase_admin_session_cookie("sess-cookie-abc")
        p2 = config_auth.verify_firebase_admin_session_cookie("sess-cookie-abc")
        assert p1.uid == "admin-1" and p2.uid == "admin-1"
        assert verify_calls == 1

        config_auth.revoke_admin_sessions("admin-1")
        assert revoked_uids == ["admin-1"]
        config_auth.verify_firebase_admin_session_cookie("sess-cookie-abc")
        assert verify_calls == 2

        config_auth.reset_auth_state()
        config_auth.verify_firebase_admin_session_cookie("sess-cookie-abc")
        assert verify_calls == 3
    finally:
        config_auth.reset_auth_state()


def test_analytics_overview_coalesces_concurrent_cold_calls(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace
    from analytics.repository import FirestoreAnalyticsRepository

    scan_started = threading.Event()
    release_scan = threading.Event()
    stream_calls = 0
    stream_lock = threading.Lock()

    class _FakeSnap:
        def __init__(self, doc_id, data):
            self.id = doc_id
            self.exists = True
            self._data = data

        def to_dict(self):
            return dict(self._data)

    class _FakeQuery:
        def where(self, *args, **kwargs):
            return self

        def order_by(self, *args, **kwargs):
            return self

        def limit(self, *args, **kwargs):
            return self

        def stream(self, timeout=None):
            nonlocal stream_calls
            with stream_lock:
                stream_calls += 1
                if stream_calls == 1:
                    scan_started.set()
            release_scan.wait(timeout=2.0)
            return []

    class _FakeDoc:
        def __init__(self, doc_id):
            self._id = doc_id

        def get(self, timeout=None):
            return SimpleNamespace(exists=False, id=self._id, to_dict=lambda: {})

    class _FakeCol:
        def where(self, *args, **kwargs):
            return _FakeQuery()

        def document(self, doc_id):
            return _FakeDoc(doc_id)

    class _FakeDb:
        def collection(self, name):
            return _FakeCol()

        def get_all(self, refs, timeout=None):
            return [_FakeSnap(r._id, {}) for r in refs]

    repo = FirestoreAnalyticsRepository(prefix="test")
    monkeypatch.setattr(repo, "_db", lambda: _FakeDb())

    results = []
    errors = []

    def _worker():
        try:
            results.append(repo.get_overview("4d"))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    assert scan_started.wait(timeout=2.0)
    t2.start()
    time.sleep(0.05)
    release_scan.set()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)

    assert not errors
    assert len(results) == 2
    assert results[0] is not results[1]
    assert results[0]["range"] == "4d" and results[1]["range"] == "4d"
    # Each single overview run streams live_sessions, installs, and session_windows (3 streams total, not 6).
    assert stream_calls == 3
