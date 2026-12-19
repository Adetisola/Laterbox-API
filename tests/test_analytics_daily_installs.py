"""Tests for daily new-install tracking and GET /config/v1/admin/analytics/installs."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from analytics.models import AnalyticsEventInput
from analytics.repository import InMemoryAnalyticsRepository, _format_installs_history_response


def test_in_memory_repo_tracks_daily_new_installs_without_double_counting():
    base_dt = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    base_ms = int(base_dt.timestamp() * 1000)
    day_1_ms = int((base_dt - timedelta(days=2)).timestamp() * 1000)
    day_2_ms = int((base_dt - timedelta(days=1)).timestamp() * 1000)

    repo = InMemoryAnalyticsRepository(clock_ms=lambda: base_ms)
    events = [
        # Two events from same brand-new install on day_1 -> must count as 1 install
        AnalyticsEventInput(
            eventId="evt_i1_1",
            eventType="app_session_started",
            installId="inst_001",
            sessionId="sess_001",
            versionCode=1101,
            versionName="1.1.1",
            timestampMs=day_1_ms,
        ),
        AnalyticsEventInput(
            eventId="evt_i1_2",
            eventType="screen_viewed",
            installId="inst_001",
            sessionId="sess_001",
            versionCode=1101,
            versionName="1.1.1",
            screenId="inbox",
            timestampMs=day_1_ms + 5000,
        ),
        # Returning install on day_2 -> must NOT increment new installs again
        AnalyticsEventInput(
            eventId="evt_i1_3",
            eventType="app_session_started",
            installId="inst_001",
            sessionId="sess_002",
            versionCode=1101,
            versionName="1.1.1",
            timestampMs=day_2_ms,
        ),
        # Brand-new install on day_2
        AnalyticsEventInput(
            eventId="evt_i2_1",
            eventType="app_session_started",
            installId="inst_002",
            sessionId="sess_003",
            versionCode=1101,
            versionName="1.1.1",
            timestampMs=day_2_ms,
        ),
        # Brand-new install today
        AnalyticsEventInput(
            eventId="evt_i3_1",
            eventType="app_session_started",
            installId="inst_003",
            sessionId="sess_004",
            versionCode=1101,
            versionName="1.1.1",
            timestampMs=base_ms - 1000,
        ),
    ]
    repo.ingest_events(events)

    res_7d = repo.get_installs_history(range_key="7d", now_ms=base_ms)
    assert res_7d["range"] == "7d"
    assert res_7d["daysCount"] == 7
    assert len(res_7d["points"]) == 7
    assert res_7d["totalInRange"] == 3
    assert res_7d["peakCount"] == 1
    assert res_7d["lifetimeInstalls"] == 3
    assert res_7d["lifetimeInstallsExact"] is True
    assert res_7d["points"][-1]["day"] == "2026-12-18"
    assert res_7d["points"][-1]["count"] == 1
    assert res_7d["points"][-2]["day"] == "2026-12-17"
    assert res_7d["points"][-2]["count"] == 1
    assert res_7d["points"][-3]["day"] == "2026-12-16"
    assert res_7d["points"][-3]["count"] == 1


def test_format_installs_history_surfaces_honest_historical_gap_note():
    now_dt = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)
    res_30d = _format_installs_history_response(
        range_key="30d",
        now_dt=now_dt,
        counts_by_day={"2026-12-12": 4, "2026-12-17": 9, "2026-12-18": 6},
        lifetime_installs=42,
        lifetime_installs_exact=True,
    )
    assert res_30d["daysCount"] == 30
    assert res_30d["totalInRange"] == 19
    assert res_30d["peakDay"] == "2026-12-17"
    assert res_30d["peakCount"] == 9
    assert res_30d["earliestTrackedDay"] == "2026-12-12"
    assert res_30d["hasHistoricalGap"] is True
    assert "Sat, 12 Dec 2026" in res_30d["coverageNote"]

    res_all = _format_installs_history_response(
        range_key="all",
        now_dt=now_dt,
        counts_by_day={"2026-12-12": 4, "2026-12-17": 9},
        lifetime_installs=42,
        lifetime_installs_exact=True,
    )
    assert res_all["startDay"] == "2026-12-12"
    assert res_all["endDay"] == "2026-12-18"
    assert res_all["daysCount"] == 7
    assert res_all["hasHistoricalGap"] is True


def test_admin_analytics_installs_route_supports_all_ranges():
    import api
    import analytics.routes as analytics_routes

    repo = InMemoryAnalyticsRepository()
    api.app.dependency_overrides[analytics_routes.config_auth.require_admin_auth] = lambda: MagicMock()
    try:
        with patch.object(analytics_routes, "get_analytics_repository", return_value=repo):
            client = TestClient(api.app)
            for rk, expected_min_days in [("7d", 7), ("30d", 30), ("90d", 90), ("all", 7)]:
                resp = client.get(f"/config/v1/admin/analytics/installs?range={rk}")
                assert resp.status_code == 200
                body = resp.json()
                assert body["range"] == rk
                assert body["daysCount"] >= expected_min_days
    finally:
        api.app.dependency_overrides.pop(analytics_routes.config_auth.require_admin_auth, None)
