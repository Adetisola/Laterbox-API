"""Comprehensive tests for lifetime installation metrics and Laterbox System Status monitoring."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from fastapi.testclient import TestClient

import api
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository, InMemoryAnalyticsRepository
from config import auth as config_auth
from config.models import AdminPrincipal
from status_monitoring.checker import run_status_check
from status_monitoring.models import (
    apply_anti_flapping,
    compute_overall_platform_status,
    sanitize_diagnostic,
)
from status_monitoring.repository import (
    FirestoreStatusRepository,
    InMemoryStatusRepository,
    set_status_repository_for_testing,
)
from status_monitoring.routes import reset_status_rate_limits_for_testing


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mk_event(
    event_id: str,
    install_id: str,
    session_id: str,
    ts_ms: int,
    event_type: str = "app_session_started",
) -> AnalyticsEventInput:
    return AnalyticsEventInput(
        eventId=event_id,
        eventType=event_type,
        installId=install_id,
        sessionId=session_id,
        versionCode=97,
        versionName="1.0.97",
        timestampMs=ts_ms,
    )


def _ok_probe(lat_ms: int = 120):
    return lambda: (True, lat_ms, f"OK ({lat_ms}ms)", None)


def _fail_probe(err_code: str = "http_503", msg: str = "Upstream returned HTTP 503.", lat_ms: int = 350):
    return lambda: (False, lat_ms, msg, err_code)


def _ok_auth():
    return lambda: (True, "Firebase auth ready.")


# ---------------------------------------------------------------------------
# 1. Lifetime Installations & Deduplication Tests
# ---------------------------------------------------------------------------

def test_in_memory_lifetime_installations_deduplicated_and_new_installs():
    now_ms = 1_760_000_000_000
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)

    # Same install sends multiple events + duplicate eventId; second install arrives 2 days ago
    two_days_ago = now_ms - (2 * 86_400_000)
    ev1 = _mk_event("ev_life_001", "install_alpha_01", "sess_a_01", now_ms - 60_000)
    ev2 = _mk_event("ev_life_002", "install_alpha_01", "sess_a_02", now_ms - 30_000)
    ev3 = _mk_event("ev_life_003", "install_beta_002", "sess_b_01", two_days_ago)

    r1 = repo.ingest_events([ev1, ev2, ev1, ev3], now_ms=now_ms)
    assert r1["acceptedCount"] == 3
    assert r1["skippedDuplicates"] == 1

    # Re-ingesting the same installId later does NOT increase lifetimeInstalls
    ev4 = _mk_event("ev_life_004", "install_alpha_01", "sess_a_03", now_ms - 5_000)
    repo.ingest_events([ev4], now_ms=now_ms)

    ov = repo.get_overview("7d", now_ms=now_ms)
    kpis = ov["kpis"]
    assert kpis["lifetimeInstalls"] == 2
    assert kpis["lifetimeInstallsExact"] is True
    assert kpis["lifetimeInstallsSource"] == "lifetime_counter"
    assert kpis["newInstalls24h"] == 1
    assert kpis["newInstalls7d"] == 2
    assert kpis["liveActiveSessions"] == 3


def test_firestore_lifetime_install_counter_seeds_via_count_and_avoids_fabrication():
    class _AggItem:
        def __init__(self, v: int) -> None:
            self.value = v

    class _CountQuery:
        def __init__(self, n: int) -> None:
            self._n = n

        def get(self):
            return [[_AggItem(self._n)]]

    class _Snap:
        def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
            self.id = doc_id
            self._data = dict(data) if data is not None else None
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data) if self._data is not None else None

    class _DocRef:
        def __init__(self, col: "_Col", doc_id: str) -> None:
            self._col = col
            self.id = doc_id

        def get(self, transaction=None):
            return _Snap(self.id, self._col.docs.get(self.id))

        def set(self, data: Dict[str, Any], merge: bool = False):
            if merge and self.id in self._col.docs:
                self._col.docs[self.id].update(data)
            else:
                self._col.docs[self.id] = dict(data)

    class _Col:
        def __init__(self, name: str, with_count: bool) -> None:
            self.name = name
            self.docs: Dict[str, Dict[str, Any]] = {}
            self._with_count = with_count

        def document(self, doc_id: str) -> _DocRef:
            return _DocRef(self, doc_id)

        def where(self, *args, **kwargs):
            return self

        def limit(self, n: int):
            return self

        def stream(self):
            return [_Snap(k, v) for k, v in self.docs.items()]

        def count(self):
            if not self._with_count:
                raise AttributeError("no count")
            return _CountQuery(len(self.docs))

    class _Transaction:
        def run(self, fn):
            return fn(self)

        def set(self, ref, data, merge=False):
            ref.set(data, merge=merge)

    class _Db:
        def transaction(self):
            return _Transaction()

        def __init__(self, with_count: bool) -> None:
            self.cols: Dict[str, _Col] = {}
            self._with_count = with_count

        def collection(self, name: str) -> _Col:
            return self.cols.setdefault(name, _Col(name, self._with_count))

        def get_all(self, refs):
            return [r.get() for r in refs]

    now_ms = 1_760_000_000_000

    # Case A: count() available -> seeds exact lifetime counter (including installs older than 45d)
    db_exact = _Db(with_count=True)
    inst_col = db_exact.collection("t_analytics_installs")
    inst_col.docs["old_inst_1"] = {"installId": "old_inst_1", "lastSeenAtMs": now_ms - 60 * 86_400_000}
    inst_col.docs["new_inst_2"] = {"installId": "new_inst_2", "firstSeenAtMs": now_ms - 3600_000, "lastSeenAtMs": now_ms - 1000}

    repo = FirestoreAnalyticsRepository(prefix="t")
    repo._cached_db = db_exact
    repo._cached_db_id = ""
    ov = repo.get_overview("24h", now_ms=now_ms, force_refresh=True)
    assert ov["kpis"]["lifetimeInstalls"] == 2
    assert ov["kpis"]["lifetimeInstallsExact"] is True
    assert ov["kpis"]["knownInstalls"] == 1  # only 1 within 45d window
    assert ov["kpis"]["newInstalls24h"] == 1

    # Case B: count() unavailable and no counter doc -> never fabricates an all-time number
    db_no_count = _Db(with_count=False)
    db_no_count.collection("t_analytics_installs").docs["new_inst_2"] = {
        "installId": "new_inst_2",
        "lastSeenAtMs": now_ms - 1000,
    }
    repo2 = FirestoreAnalyticsRepository(prefix="t")
    repo2._cached_db = db_no_count
    repo2._cached_db_id = ""
    ov2 = repo2.get_overview("24h", now_ms=now_ms, force_refresh=True)
    assert ov2["kpis"]["lifetimeInstalls"] is None
    assert ov2["kpis"]["lifetimeInstallsExact"] is False
    assert ov2["kpis"]["lifetimeInstallsSource"] == "retention_window_45d"


# ---------------------------------------------------------------------------
# 2. Severity Rules, Anti-Flapping & Sanitization
# ---------------------------------------------------------------------------

def test_platform_severity_rules_cover_all_states():
    # All unknown -> unknown
    assert compute_overall_platform_status({"core_api": "unknown", "catalogue": "unknown"}) == "unknown"
    # Full maintenance -> maintenance
    assert compute_overall_platform_status(
        {"core_api": "maintenance"}, maintenance_active=True, maintenance_mode="full"
    ) == "maintenance"
    # Critical service outage -> major_outage
    assert compute_overall_platform_status(
        {"core_api": "outage", "catalogue": "operational"}
    ) == "major_outage"
    # Streaming outage while API & catalogue are healthy -> partial_outage
    assert compute_overall_platform_status(
        {"core_api": "operational", "catalogue": "operational", "streaming_playback": "outage"}
    ) == "partial_outage"
    # Two primary outages -> major_outage
    assert compute_overall_platform_status(
        {"core_api": "operational", "catalogue": "outage", "streaming_resolution": "outage"}
    ) == "major_outage"
    # Single degraded -> degraded
    assert compute_overall_platform_status(
        {"core_api": "operational", "search": "degraded"}
    ) == "degraded"
    # Operational with some unknown telemetry services -> operational
    assert compute_overall_platform_status(
        {"core_api": "operational", "streaming_playback": "unknown"}
    ) == "operational"


def test_anti_flapping_dampens_single_transient_and_escalates_on_second_and_recovers():
    # First transient outage -> dampened to degraded (streak=1)
    st1, streak1, damp1 = apply_anti_flapping("outage", prev_failure_streak=0)
    assert st1 == "degraded" and streak1 == 1 and damp1 is True
    # Second consecutive failure -> confirmed outage (streak=2)
    st2, streak2, damp2 = apply_anti_flapping("outage", prev_failure_streak=streak1)
    assert st2 == "outage" and streak2 == 2 and damp2 is False
    # Verified operational check -> recovers and resets streak to 0
    st3, streak3, damp3 = apply_anti_flapping("operational", prev_failure_streak=streak2)
    assert st3 == "operational" and streak3 == 0 and damp3 is False


def test_diagnostic_sanitization_strips_sensitive_data():
    raw = "Failed calling https://cdn.example.com/signed?token=abc123 for admin@laterbox.xyz with cookie=secretval"
    cleaned = sanitize_diagnostic(raw)
    assert "https://" not in cleaned
    assert "abc123" not in cleaned
    assert "admin@laterbox.xyz" not in cleaned
    assert "secretval" not in cleaned


# ---------------------------------------------------------------------------
# 3. Streaming Separation & Checker Evaluation
# ---------------------------------------------------------------------------

def test_api_health_never_implies_streaming_playback_operational():
    now_ms = 1_760_000_000_000
    # Empty telemetry: API, catalogue, search, firestore, auth are healthy,
    # but streaming_resolution and streaming_playback MUST be 'unknown' (never fabricated green).
    run = run_status_check(
        now_ms=now_ms,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={"lastStatus": "COMPLETED", "lastCompletedAtMs": now_ms - 3600_000},
        gateway_metrics={"globalPaused": False, "circuitBreakers": {}},
        catalogue_probe_fn=_ok_probe(150),
        search_probe_fn=_ok_probe(140),
        firestore_probe_fn=_ok_probe(45),
        auth_ready_fn=_ok_auth(),
    )
    assert run.services["core_api"].status == "operational"
    assert run.services["catalogue"].status == "operational"
    assert run.services["search"].status == "operational"
    assert run.services["streaming_resolution"].status == "unknown"
    assert run.services["streaming_playback"].status == "unknown"
    assert run.services["downloads"].status == "unknown"


def test_streaming_resolution_vs_playback_delivery_failure_distinguishable():
    now_ms = 1_760_000_000_000
    # Stream resolution succeeds (10 fast resolutions, 0 resolution errors),
    # while playback delivery fails (8 playback_error, 1 start) -> resolution operational, playback outage -> partial_outage!
    analytics_ov = {
        "kpis": {"totalEvents": 50, "liveActiveSessions": 4},
        "errorBreakdown": [
            {"id": "playback_error", "count": 8},
        ],
        "performanceSummary": [
            {"id": "stream_resolve_ms", "count": 10, "avgMs": 420, "p95Ms": 750},
            {"id": "player_first_frame_ms", "count": 1, "avgMs": 1100, "p95Ms": 1500},
        ],
        "topFeatures": [],
    }
    run = run_status_check(
        now_ms=now_ms,
        analytics_overview=analytics_ov,
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={"lastStatus": "COMPLETED", "lastCompletedAtMs": now_ms - 1800_000},
        gateway_metrics={"globalPaused": False, "circuitBreakers": {}},
        catalogue_probe_fn=_ok_probe(120),
        search_probe_fn=_ok_probe(110),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    assert run.services["core_api"].status == "operational"
    assert run.services["streaming_resolution"].status == "operational"
    assert run.services["streaming_playback"].status == "outage"
    assert run.overallStatus == "partial_outage"


def test_latency_threshold_triggers_degraded_and_monitoring_error_flagged():
    now_ms = 1_760_000_000_000
    run = run_status_check(
        now_ms=now_ms,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={"lastStatus": "COMPLETED", "lastCompletedAtMs": now_ms - 1800_000},
        gateway_metrics={"globalPaused": False, "circuitBreakers": {}},
        catalogue_probe_fn=_fail_probe("probe_exception", "Catalogue probe error (ReadTimeout)."),
        search_probe_fn=_ok_probe(3200),  # above 2500ms threshold
        firestore_probe_fn=_ok_probe(50),
        auth_ready_fn=_ok_auth(),
    )
    assert run.services["catalogue"].monitoringError is True
    assert run.services["catalogue"].source == "monitor_error"
    assert run.services["catalogue"].dampened is True
    assert run.services["search"].status == "degraded"
    assert run.services["search"].failureCategory == "high_latency"


# ---------------------------------------------------------------------------
# 4. Repository Locking, History, Uptime & Incident Recovery
# ---------------------------------------------------------------------------

def test_status_repo_lock_cooldown_timelines_and_incident_recovery():
    repo = InMemoryStatusRepository()
    t0 = 1_760_000_000_000

    # Concurrent lock acquisition
    ok1, reason1 = repo.try_acquire_refresh_lock(now_ms=t0)
    ok2, reason2 = repo.try_acquire_refresh_lock(now_ms=t0 + 1000)
    assert ok1 is True and reason1 is None
    assert ok2 is False and reason2 == "locked"

    # Record outage run (streak=1 so search confirms outage)
    run_outage = run_status_check(
        prev_streaks={"search": 1},
        now_ms=t0,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(100),
        search_probe_fn=_fail_probe("http_503", "Upstream search returned HTTP 503."),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    repo.record_check_run(run_outage)

    # Cooldown prevents immediate duplicate refresh
    ok_cd, reason_cd = repo.try_acquire_refresh_lock(now_ms=t0 + 10_000, force=False)
    assert ok_cd is False and reason_cd == "cooldown"

    # 35 minutes later: search recovers
    t1 = t0 + 35 * 60 * 1000
    ok_next, _ = repo.try_acquire_refresh_lock(now_ms=t1)
    assert ok_next is True
    run_recover = run_status_check(
        prev_streaks=repo.get_failure_streaks(),
        now_ms=t1,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(100),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    repo.record_check_run(run_recover)

    ov_24h = repo.get_overview("24h", now_ms=t1 + 60_000)
    assert len(ov_24h["platformTimeline"]) == 48
    assert ov_24h["platformObservedSegments"] == 2
    # Missing segments MUST be 'unknown', NOT 'operational'
    unknown_segs = [s for s in ov_24h["platformTimeline"] if s["status"] == "unknown"]
    assert len(unknown_segs) == 46
    # Uptime is 1 operational / 2 observed = 50.0%, NOT 47/48!
    assert ov_24h["platformUptimePercent"] == 50.0
    assert ov_24h["platformCoveragePercent"] == pytest.approx(round(2 / 48 * 100, 1))
    # Incident was opened and resolved
    search_incidents = [i for i in ov_24h["incidents"] if i["serviceId"] == "search"]
    assert len(search_incidents) == 1
    assert search_incidents[0]["status"] == "resolved"
    assert search_incidents[0]["durationSeconds"] == 35 * 60

    # 7d and 30d ranges return 56 and 60 segments respectively
    assert len(repo.get_overview("7d", now_ms=t1 + 60_000)["platformTimeline"]) == 56
    assert len(repo.get_overview("30d", now_ms=t1 + 60_000)["platformTimeline"]) == 60


# ---------------------------------------------------------------------------
# 5. Security: Admin Auth & Rate Limits on Status Endpoints
# ---------------------------------------------------------------------------

def test_status_endpoints_require_admin_auth_and_enforce_rate_limits(monkeypatch: pytest.MonkeyPatch):
    reset_status_rate_limits_for_testing()
    repo = InMemoryStatusRepository()
    set_status_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        # Unauthenticated requests must be rejected (401)
        r_unauth_get = client.get("/config/v1/admin/status/overview")
        assert r_unauth_get.status_code == 401
        r_unauth_post = client.post("/config/v1/admin/status/refresh")
        assert r_unauth_post.status_code == 401

        # Authenticated admin
        admin = AdminPrincipal(uid="admin_status_test", email="admin@laterbox.xyz", authTime=1700000000, admin=True)
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: admin

        # Patch run_status_check inside routes to avoid network calls
        import status_monitoring.routes as status_routes

        def _fake_check(prev_streaks=None):
            return run_status_check(
                prev_streaks=prev_streaks,
                analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
                maintenance_state=(False, "none"),
                firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
                ei_sync_state={},
                gateway_metrics={},
                catalogue_probe_fn=_ok_probe(80),
                search_probe_fn=_ok_probe(90),
                firestore_probe_fn=_ok_probe(30),
                auth_ready_fn=_ok_auth(),
            )

        monkeypatch.setattr(status_routes, "run_status_check", _fake_check)

        r_get = client.get("/config/v1/admin/status/overview?range=24h")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["overallStatus"] == "unknown"
        assert body["isStale"] is True

        # Trigger refresh -> persists snapshot
        r_ref = client.post("/config/v1/admin/status/refresh?range=24h")
        assert r_ref.status_code == 200
        ref_body = r_ref.json()
        assert ref_body["refreshed"] is True
        assert ref_body["overview"]["overallStatus"] == "operational"
        assert ref_body["overview"]["isStale"] is False

        # Immediate second refresh hits cooldown (not duplicate probe)
        r_ref2 = client.post("/config/v1/admin/status/refresh?range=24h")
        assert r_ref2.status_code == 200
        assert r_ref2.json()["refreshed"] is False
        assert r_ref2.json()["skippedReason"] == "cooldown"

        # Exhaust rate limit (6 calls per 5 min -> 7th returns 429)
        for _ in range(4):
            res = client.post("/config/v1/admin/status/refresh?range=24h")
            assert res.status_code == 200
        r_rl = client.post("/config/v1/admin/status/refresh?range=24h")
        assert r_rl.status_code == 429
        assert "Retry-After" in r_rl.headers
    finally:
        api.app.dependency_overrides.clear()
        set_status_repository_for_testing(None)
        reset_status_rate_limits_for_testing()


# ---------------------------------------------------------------------------
# 6. Synthetic Stream + CDN Probe, WhatsApp Alerts & Internal Tick Tests
# ---------------------------------------------------------------------------

def test_synthetic_stream_and_cdn_probe_distinguishes_resolution_vs_cdn_delivery():
    now_ms = 1_760_000_000_000

    # Case A: Both synthetic resolution & CDN HEAD check pass even with zero client telemetry
    run_ok = run_status_check(
        now_ms=now_ms,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=lambda: (True, 120, "Catalogue OK", None, "sub_123"),
        search_probe_fn=_ok_probe(110),
        firestore_probe_fn=_ok_probe(40),
        stream_probe_fn=lambda sid: (
            (True, 320, f"Resolved 3 streams for {sid}", None),
            (True, 180, "CDN playback URL reachable (HTTP 206, 180ms).", None),
        ),
        auth_ready_fn=_ok_auth(),
    )
    assert run_ok.services["streaming_resolution"].status == "operational"
    assert run_ok.services["streaming_playback"].status == "operational"
    assert run_ok.overallStatus == "operational"

    # Case B: Resolution succeeds, but CDN returns HTTP 403 on 2nd consecutive check -> partial_outage
    run_cdn_fail = run_status_check(
        prev_streaks={"streaming_playback": 1},
        now_ms=now_ms,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=lambda: (True, 120, "Catalogue OK", None, "sub_123"),
        search_probe_fn=_ok_probe(110),
        firestore_probe_fn=_ok_probe(40),
        stream_probe_fn=lambda sid: (
            (True, 300, "Resolved 2 streams", None),
            (False, 210, "CDN playback URL returned HTTP 403 (210ms).", "cdn_http_403"),
        ),
        auth_ready_fn=_ok_auth(),
    )
    assert run_cdn_fail.services["streaming_resolution"].status == "operational"
    assert run_cdn_fail.services["streaming_playback"].status == "outage"
    assert run_cdn_fail.overallStatus == "partial_outage"


def test_whatsapp_alerts_fire_only_on_confirmed_outage_and_recovery(monkeypatch: pytest.MonkeyPatch):
    from status_monitoring.alerts import evaluate_and_send_transition_alerts

    monkeypatch.setenv("LATERBOX_WHATSAPP_ALERT_PHONE", "+2348012345678")
    monkeypatch.setenv("LATERBOX_WHATSAPP_ALERT_APIKEY", "test_apikey_999")

    sent_urls: List[str] = []

    def _mock_get(url: str, timeout: float):
        sent_urls.append(url)
        return (200, "Message queued")

    now_ms = 1_760_000_000_000
    # 1. Degraded transition -> NO WhatsApp alert
    run_deg = run_status_check(
        now_ms=now_ms,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(100),
        search_probe_fn=_ok_probe(3200),  # degraded
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    ev_deg = evaluate_and_send_transition_alerts({"search": "operational"}, run_deg, http_get_fn=_mock_get)
    assert ev_deg == []
    assert len(sent_urls) == 0

    # 2. Confirmed outage transition (streak=1 -> outage) -> sends 1 WhatsApp outage alert
    run_out = run_status_check(
        prev_streaks={"search": 1},
        now_ms=now_ms,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(100),
        search_probe_fn=_fail_probe("http_503", "Search failed calling https://secret.example.com?token=xyz"),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    ev_out = evaluate_and_send_transition_alerts({"search": "degraded"}, run_out, http_get_fn=_mock_get)
    assert len(ev_out) == 1 and ev_out[0]["transition"] == "outage" and ev_out[0]["sent"] is True
    assert len(sent_urls) == 1
    assert "secret.example.com" not in sent_urls[0]

    # 3. Still in outage -> NO duplicate alert
    ev_dup = evaluate_and_send_transition_alerts({"search": "outage"}, run_out, http_get_fn=_mock_get)
    assert ev_dup == []
    assert len(sent_urls) == 1

    # 4. Recovery (outage -> operational) -> sends 1 recovery alert
    run_rec = run_status_check(
        now_ms=now_ms + 60_000,
        analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(100),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    ev_rec = evaluate_and_send_transition_alerts({"search": "outage"}, run_rec, http_get_fn=_mock_get)
    assert len(ev_rec) == 1 and ev_rec[0]["transition"] == "recovered" and ev_rec[0]["sent"] is True
    assert len(sent_urls) == 2


def test_internal_tick_secret_and_test_alert_endpoints(monkeypatch: pytest.MonkeyPatch):
    import status_monitoring.routes as status_routes

    reset_status_rate_limits_for_testing()
    repo = InMemoryStatusRepository()
    set_status_repository_for_testing(repo)
    client = TestClient(api.app)

    try:
        # Unconfigured secret -> 503
        monkeypatch.delenv("LATERBOX_STATUS_TICK_SECRET", raising=False)
        r_unconf = client.post("/config/v1/admin/status/internal-tick")
        assert r_unconf.status_code == 503

        # Configured secret -> wrong/missing returns 401, valid returns 200
        monkeypatch.setenv("LATERBOX_STATUS_TICK_SECRET", "super-secret-tick-token")
        assert client.post("/config/v1/admin/status/internal-tick").status_code == 401
        assert client.post(
            "/config/v1/admin/status/internal-tick",
            headers={"X-Laterbox-Status-Secret": "wrong-secret"},
        ).status_code == 401

        monkeypatch.setattr(
            status_routes,
            "run_status_check",
            lambda prev_streaks=None: run_status_check(
                prev_streaks=prev_streaks,
                analytics_overview={"kpis": {"totalEvents": 0}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
                maintenance_state=(False, "none"),
                firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
                ei_sync_state={},
                gateway_metrics={},
                catalogue_probe_fn=_ok_probe(90),
                search_probe_fn=_ok_probe(80),
                firestore_probe_fn=_ok_probe(30),
                auth_ready_fn=_ok_auth(),
            ),
        )
        r_ok = client.post(
            "/config/v1/admin/status/internal-tick",
            headers={"X-Laterbox-Status-Secret": "super-secret-tick-token"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["refreshed"] is True
        assert r_ok.json()["overallStatus"] == "operational"

        # test-alert requires admin auth (401 without override)
        assert client.post("/config/v1/admin/status/test-alert").status_code == 401

        admin = AdminPrincipal(uid="admin_alert_test", email="admin@laterbox.xyz", authTime=1700000000, admin=True)
        api.app.dependency_overrides[config_auth.require_admin_auth] = lambda: admin

        monkeypatch.delenv("LATERBOX_WHATSAPP_ALERT_PHONE", raising=False)
        monkeypatch.delenv("LATERBOX_WHATSAPP_ALERT_APIKEY", raising=False)
        r_ta = client.post("/config/v1/admin/status/test-alert")
        assert r_ta.status_code == 200
        assert r_ta.json()["configured"] is False
        assert r_ta.json()["sent"] is False
    finally:
        api.app.dependency_overrides.clear()
        set_status_repository_for_testing(None)
        reset_status_rate_limits_for_testing()


def test_meta_whatsapp_cloud_api_delivery(monkeypatch: pytest.MonkeyPatch):
    from status_monitoring.alerts import get_alerting_status_summary, send_whatsapp_message

    monkeypatch.setenv("LATERBOX_WHATSAPP_ALERT_PHONE", "+2349153060014")
    monkeypatch.setenv("LATERBOX_WHATSAPP_CLOUD_TOKEN", "EAAG_test_token")
    monkeypatch.setenv("LATERBOX_WHATSAPP_PHONE_NUMBER_ID", "123456789012345")
    monkeypatch.delenv("LATERBOX_WHATSAPP_TEMPLATE_NAME", raising=False)

    summary = get_alerting_status_summary()
    assert summary["configured"] is True
    assert summary["provider"] == "meta_whatsapp_cloud"

    captured: List[Dict[str, Any]] = []

    def _mock_post(url: str, headers: Dict[str, str], body: Dict[str, Any], timeout: float):
        captured.append({"url": url, "headers": headers, "body": body})
        return (200, '{"messages":[{"id":"wamid.123"}]}')

    ok, detail = send_whatsapp_message(
        "[LATERBOX OUTAGE] Search failed calling https://secret.example.com?token=abc",
        http_post_fn=_mock_post,
    )
    assert ok is True
    assert "Meta WhatsApp Cloud API" in detail
    assert len(captured) == 1
    assert captured[0]["url"].endswith("/123456789012345/messages")
    assert captured[0]["body"]["to"] == "2349153060014"
    assert "secret.example.com" not in captured[0]["body"]["text"]["body"]


def test_ntfy_push_alert_delivery_and_priority(monkeypatch: pytest.MonkeyPatch):
    from status_monitoring.alerts import get_alerting_status_summary, send_whatsapp_message

    monkeypatch.setenv("LATERBOX_NTFY_TOPIC_URL", "https://ntfy.sh/laterbox-test-topic-xyz")
    monkeypatch.delenv("LATERBOX_NTFY_TOKEN", raising=False)

    summary = get_alerting_status_summary()
    assert summary["configured"] is True
    assert summary["provider"] == "ntfy"

    captured: List[Dict[str, Any]] = []

    def _mock_post(url: str, headers: Dict[str, str], body: Any, timeout: float):
        captured.append({"url": url, "headers": headers, "body": body})
        return (200, "ok")

    ok, detail = send_whatsapp_message(
        "[LATERBOX OUTAGE] Stream failed at https://secret.example.com?token=abc",
        title="Laterbox Outage",
        priority="high",
        tags="rotating_light",
        http_post_fn=_mock_post,
    )
    assert ok is True
    assert "ntfy" in detail
    assert len(captured) == 1
    assert captured[0]["url"] == "https://ntfy.sh/laterbox-test-topic-xyz"
    assert captured[0]["headers"]["Priority"] == "high"
    assert "secret.example.com" not in captured[0]["body"]


def test_client_network_timeouts_alone_never_declare_core_api_major_outage():
    now_ms = 1_760_000_000_000
    # 52 client network_timeout events (e.g. offline mobile users) and 0 api_http_error
    run = run_status_check(
        prev_streaks={"core_api": 2},
        now_ms=now_ms,
        analytics_overview={
            "windowHours": 2,
            "kpis": {"totalEvents": 128},
            "errorBreakdown": [{"id": "network_timeout", "count": 52}],
            "performanceSummary": [],
            "topFeatures": [],
        },
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(120),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    assert run.services["core_api"].status == "operational"
    assert run.overallStatus == "operational"


def test_download_service_fifty_percent_failure_reports_degraded_not_operational():
    now_ms = 1_760_000_000_000
    run = run_status_check(
        prev_streaks={"downloads": 2},
        now_ms=now_ms,
        analytics_overview={
            "windowHours": 2,
            "kpis": {"totalEvents": 10},
            "errorBreakdown": [{"id": "download_error", "count": 1}],
            "performanceSummary": [],
            "topFeatures": [{"id": "media_download", "count": 1}],
        },
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(120),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    assert run.services["downloads"].status == "degraded"
    assert "Elevated download errors" in run.services["downloads"].diagnostic


def test_download_service_isolates_social_and_retry_errors_and_dampens_retry_amplification():
    now_ms = 1_760_000_000_000
    # 1. Social-link and retry errors alone must NOT trigger a global Download Service outage
    run_isolated = run_status_check(
        prev_streaks={"downloads": 2},
        now_ms=now_ms,
        analytics_overview={
            "windowHours": 2,
            "kpis": {"totalEvents": 40},
            "errorBreakdown": [
                {"id": "social_download_error", "count": 15},
                {"id": "download_retry_error", "count": 12},
            ],
            "performanceSummary": [],
            "topFeatures": [{"id": "media_download", "count": 8}],
        },
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(120),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    assert run_isolated.services["downloads"].status == "operational"
    assert "15 social-link" in run_isolated.services["downloads"].diagnostic
    assert "12 retry" in run_isolated.services["downloads"].diagnostic

    # 2. Legacy-client retry/batch amplification (32 errors across only 8 starts) dampens to degraded
    run_amp = run_status_check(
        prev_streaks={"downloads": 3},
        now_ms=now_ms,
        analytics_overview={
            "windowHours": 2,
            "kpis": {"totalEvents": 40},
            "errorBreakdown": [{"id": "download_error", "count": 32}],
            "performanceSummary": [],
            "topFeatures": [{"id": "media_download", "count": 8}],
        },
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot={"quotaBreakerActive": False, "totals": {"quotaErrors": 0}},
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(120),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    assert run_amp.services["downloads"].status == "degraded"
    assert "retry/batch amplified" in run_amp.services["downloads"].diagnostic


def test_firestore_status_uses_rolling_recent_quota_errors(monkeypatch):
    import time
    import firestore_telemetry as ft

    ft.reset_firestore_telemetry_for_testing()
    now_t = [1000.0]
    monkeypatch.setattr(ft.time, "monotonic", lambda: now_t[0])

    ft.record_firestore_op(repository="analytics", collection="events", op_type="quota_error", count=3)
    snap_fresh = ft.get_firestore_telemetry_snapshot()
    assert snap_fresh["totals"]["quotaErrors"] == 3
    assert snap_fresh["recentQuotaErrors"] == 3

    # Advance past the 15-minute rolling window: lifetime total remains 3, recent decays to 0.
    now_t[0] += ft._QUOTA_ERROR_WINDOW_SEC + 1.0
    snap_expired = ft.get_firestore_telemetry_snapshot()
    assert snap_expired["totals"]["quotaErrors"] == 3
    assert snap_expired["recentQuotaErrors"] == 0

    now_ms = int(time.time() * 1000)
    run = run_status_check(
        prev_streaks={"firestore": 1},
        now_ms=now_ms,
        analytics_overview={"windowHours": 2, "kpis": {"totalEvents": 10}, "errorBreakdown": [], "performanceSummary": [], "topFeatures": []},
        maintenance_state=(False, "none"),
        firestore_telemetry_snapshot=snap_expired,
        ei_sync_state={},
        gateway_metrics={},
        catalogue_probe_fn=_ok_probe(120),
        search_probe_fn=_ok_probe(100),
        firestore_probe_fn=_ok_probe(40),
        auth_ready_fn=_ok_auth(),
    )
    assert run.services["firestore"].status == "operational"
    ft.reset_firestore_telemetry_for_testing()
