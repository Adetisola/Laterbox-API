"""Tests for daily new-install tracking and GET /config/v1/admin/analytics/installs."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from analytics.models import AnalyticsEventInput
from analytics.repository import (
    FirestoreAnalyticsRepository,
    InMemoryAnalyticsRepository,
    _format_installs_history_response,
)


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


def test_firestore_repo_get_installs_history_caches_and_overlays_without_attribute_error():
    """Regression test: ensures FirestoreAnalyticsRepository.get_installs_history works end-to-end."""

    class FakeSnap:
        def __init__(self, doc_id: str, data: dict | None):
            self.id = doc_id
            self._data = data
            self.exists = data is not None

        def to_dict(self):
            return dict(self._data) if self._data is not None else None

    class FakeDocRef:
        def __init__(self, col_name: str, doc_id: str, store: dict):
            self._col_name = col_name
            self.id = doc_id
            self._store = store

        def get(self):
            return FakeSnap(self.id, self._store.get(self._col_name, {}).get(self.id))

    class FakeQuery:
        def __init__(self, docs: list[FakeSnap]):
            self._docs = docs

        def limit(self, n: int):
            return FakeQuery(self._docs[:n])

        def stream(self):
            return iter(self._docs)

    class FakeCollection:
        def __init__(self, col_name: str, store: dict):
            self._col_name = col_name
            self._store = store

        def document(self, doc_id: str):
            return FakeDocRef(self._col_name, doc_id, self._store)

        def where(self, field: str, op: str, val):
            docs = [
                FakeSnap(k, v)
                for k, v in self._store.get(self._col_name, {}).items()
                if op == ">=" and int(v.get(field, 0) or 0) >= val
            ]
            return FakeQuery(docs)

        def limit(self, n: int):
            docs = [FakeSnap(k, v) for k, v in list(self._store.get(self._col_name, {}).items())[:n]]
            return FakeQuery(docs)

        def stream(self):
            return iter(FakeSnap(k, v) for k, v in self._store.get(self._col_name, {}).items())

    now_dt = datetime.now(timezone.utc)
    today_key = now_dt.strftime("%Y-%m-%d")
    yesterday_dt = now_dt - timedelta(days=1)
    yesterday_key = yesterday_dt.strftime("%Y-%m-%d")
    yesterday_ms = int(yesterday_dt.timestamp() * 1000)

    store = {
        "laterbox_analytics_daily": {
            today_key: {"newInstalls": 3},
            yesterday_key: {"newInstalls": 1},
        },
        "laterbox_analytics_installs": {
            "inst_a": {"lastSeenAtMs": yesterday_ms, "firstSeenAtMs": yesterday_ms},
            "inst_b": {"lastSeenAtMs": yesterday_ms, "firstSeenAtMs": yesterday_ms},
        },
        "laterbox_analytics_meta": {
            "lifetime_counters": {"seededAtMs": yesterday_ms, "totalInstalls": 25},
        },
    }

    class FakeDb:
        def __init__(self):
            self.get_all_calls = 0

        def collection(self, name: str):
            return FakeCollection(name, store)

        def get_all(self, refs):
            self.get_all_calls += 1
            return [r.get() for r in refs]

    fake_db = FakeDb()
    repo = FirestoreAnalyticsRepository(prefix="laterbox")
    with patch.object(repo, "_db", return_value=fake_db):
        # First call populates cache (exercises the cache_ttl path that previously raised AttributeError)
        first = repo.get_installs_history(range_key="7d")
        assert first["range"] == "7d"
        assert first["totalInRange"] == 5  # today=3 + max(yesterday_daily=1, overlay=2)=2
        assert first["lifetimeInstalls"] == 25
        assert first["lifetimeInstallsExact"] is True
        assert fake_db.get_all_calls == 1

        # Second call hits cache without re-querying Firestore
        second = repo.get_installs_history(range_key="7d")
        assert second == first
        assert fake_db.get_all_calls == 1

        # Exercise "all", "30d", and "90d"
        for rk in ("30d", "90d", "all"):
            res = repo.get_installs_history(range_key=rk)
            assert res["range"] == rk
            assert res["totalInRange"] == 5
