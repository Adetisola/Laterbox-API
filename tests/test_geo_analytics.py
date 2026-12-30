"""Comprehensive unit, privacy, security, and Firestore overhead tests for Nigeria Geographic Activity."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import api
from analytics.geo import (
    GEO_LIVE_TTL_MS,
    NIGERIA_STATES,
    GeoContext,
    extract_trusted_geo_context,
    normalize_nigeria_state_code,
)
from analytics.models import AnalyticsEventInput, LIVE_SESSION_WINDOW_MS
from analytics.repository import (
    FirestoreAnalyticsRepository,
    InMemoryAnalyticsRepository,
)
from config import auth as config_auth
from config import service as config_service
from config.models import AdminPrincipal, AnalyticsControlConfig


def _make_event(
    *,
    event_id: str,
    event_type: str = "screen_viewed",
    install_id: str = "inst-12345678",
    session_id: str = "sess-12345678",
    ts_ms: int,
    screen_id: str | None = "movies",
    feature_id: str | None = None,
    error_category: str | None = None,
    is_offline_replay: bool = False,
) -> AnalyticsEventInput:
    kwargs: Dict[str, Any] = {
        "eventId": event_id,
        "eventType": event_type,
        "installId": install_id,
        "sessionId": session_id,
        "versionCode": 97,
        "versionName": "1.0.97",
        "timestampMs": ts_ms,
        "isOfflineReplay": is_offline_replay,
    }
    if event_type == "screen_viewed":
        kwargs["screenId"] = screen_id or "movies"
    elif event_type == "feature_used":
        kwargs["featureId"] = feature_id or "assistant_chat"
    elif event_type == "app_error_observed":
        kwargs["errorCategory"] = error_category or "playback_error"
    return AnalyticsEventInput(**kwargs)


# ---------------------------------------------------------------------------
# 1-5: Header mapping, all 37 states, unknown, non-NG, invalid, and trust
# ---------------------------------------------------------------------------


def test_all_37_nigeria_states_and_fct_map_correctly(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    assert len(NIGERIA_STATES) == 37
    assert NIGERIA_STATES["NG-FC"] == "Federal Capital Territory"
    assert NIGERIA_STATES["NG-LA"] == "Lagos"

    for full_code, state_name in NIGERIA_STATES.items():
        short_code = full_code.split("-", 1)[1]
        assert normalize_nigeria_state_code(short_code) == full_code
        assert normalize_nigeria_state_code(full_code) == full_code
        assert normalize_nigeria_state_code(short_code.lower()) == full_code

        ctx = extract_trusted_geo_context(
            {
                "x-vercel-id": "sin1::test-123",
                "x-vercel-ip-country": "NG",
                "x-vercel-ip-country-region": short_code,
            }
        )
        assert ctx.kind == "ng_state"
        assert ctx.state_code == full_code
        assert NIGERIA_STATES[ctx.state_code] == state_name


def test_missing_region_non_nigeria_invalid_region_and_untrusted_headers(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    # Missing region -> unmapped
    ctx_missing = extract_trusted_geo_context(
        {"x-vercel-id": "sin1::1", "x-vercel-ip-country": "NG"}
    )
    assert ctx_missing.kind == "unmapped"
    assert ctx_missing.state_code is None

    # Non-Nigerian country -> outside_ng
    ctx_uk = extract_trusted_geo_context(
        {"x-vercel-id": "lhr1::1", "x-vercel-ip-country": "GB", "x-vercel-ip-country-region": "ENG"}
    )
    assert ctx_uk.kind == "outside_ng"
    assert ctx_uk.state_code is None

    # Invalid Nigerian region code -> unmapped
    ctx_invalid = extract_trusted_geo_context(
        {"x-vercel-id": "sin1::1", "x-vercel-ip-country": "NG", "x-vercel-ip-country-region": "ZZ"}
    )
    assert ctx_invalid.kind == "unmapped"
    assert ctx_invalid.state_code is None

    # Untrusted request (no VERCEL=1 even if self-asserted x-vercel-id is sent) -> spoofed headers ignored!
    monkeypatch.delenv("VERCEL", raising=False)
    ctx_spoofed = extract_trusted_geo_context(
        {"x-vercel-id": "sin1::spoof", "x-vercel-ip-country": "NG", "x-vercel-ip-country-region": "LA"}
    )
    assert ctx_spoofed.kind == "unmapped"
    assert ctx_spoofed.state_code is None


# ---------------------------------------------------------------------------
# 6-12: Replays, duplicates, heartbeats, live sessions, errors, time windows
# ---------------------------------------------------------------------------


def test_historical_windows_replays_duplicates_heartbeats_and_errors():
    base_dt = datetime(2026, 12, 13, 14, 30, 0, tzinfo=timezone.utc)
    now_ms = int(base_dt.timestamp() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)

    lagos = GeoContext(kind="ng_state", state_code="NG-LA")
    fct = GeoContext(kind="ng_state", state_code="NG-FC")
    outside = GeoContext(kind="outside_ng", state_code=None)
    unmapped = GeoContext(kind="unmapped", state_code=None)

    # Current hour (inside 2h, 12h, 24h): Lagos session start + screen view + error + heartbeat + duplicate + replay
    repo.ingest_events(
        [
            _make_event(event_id="ev-la-start-1", event_type="app_session_started", ts_ms=now_ms - 10_000),
            _make_event(event_id="ev-la-view-1", event_type="screen_viewed", ts_ms=now_ms - 9_000),
            _make_event(event_id="ev-la-err-1", event_type="app_error_observed", error_category="playback_error", ts_ms=now_ms - 8_000),
            _make_event(event_id="ev-la-hb-1", event_type="app_session_heartbeat", ts_ms=now_ms - 7_000),
            # Duplicate eventId must not inflate state activity
            _make_event(event_id="ev-la-view-1", event_type="screen_viewed", ts_ms=now_ms - 6_000),
            # Offline replay must not create misleading geographical history
            _make_event(event_id="ev-la-replay-1", event_type="screen_viewed", ts_ms=now_ms - 5_000, is_offline_replay=True),
        ],
        now_ms=now_ms,
        geo_context=lagos,
    )

    # 5 hours ago (outside 2h, inside 12h and 24h): FCT feature use
    ts_5h = now_ms - (5 * 3_600_000)
    repo.ingest_events(
        [
            _make_event(
                event_id="ev-fc-feat-1",
                event_type="feature_used",
                install_id="inst-fct-0001",
                session_id="sess-fct-0001",
                ts_ms=ts_5h,
            )
        ],
        now_ms=ts_5h,
        geo_context=fct,
    )

    # 16 hours ago (outside 12h, inside 24h): Lagos + unmapped + outside Nigeria
    ts_16h = now_ms - (16 * 3_600_000)
    repo.ingest_events(
        [
            _make_event(
                event_id="ev-la-16h-1",
                event_type="screen_viewed",
                install_id="inst-la-0002",
                session_id="sess-la-0002",
                ts_ms=ts_16h,
            )
        ],
        now_ms=ts_16h,
        geo_context=lagos,
    )
    repo.ingest_events(
        [
            _make_event(
                event_id="ev-unmap-16h-1",
                event_type="screen_viewed",
                install_id="inst-unm-0001",
                session_id="sess-unm-0001",
                ts_ms=ts_16h,
            )
        ],
        now_ms=ts_16h,
        geo_context=unmapped,
    )
    repo.ingest_events(
        [
            _make_event(
                event_id="ev-out-16h-1",
                event_type="screen_viewed",
                install_id="inst-out-0001",
                session_id="sess-out-0001",
                ts_ms=ts_16h,
            )
        ],
        now_ms=ts_16h,
        geo_context=outside,
    )

    overview = repo.get_overview(range_key="24h", now_ms=now_ms)
    geo = overview["geoActivity"]
    assert geo["supportedStatesCount"] == 37
    assert geo["liveWindowMinutes"] == 5

    # 2h window: only Lagos (3 events: start + view + error; heartbeat/dup/replay excluded)
    w2h = geo["windows"]["2h"]
    assert w2h["totalActiveSessions"] is None
    assert len(w2h["states"]) == 1
    la_2h = w2h["states"][0]
    assert la_2h["code"] == "NG-LA"
    assert la_2h["activityEvents"] == 3
    assert la_2h["sessionsStarted"] == 1
    assert la_2h["screenViews"] == 1
    assert la_2h["errorEvents"] == 1
    assert la_2h["errorRatePercent"] == pytest.approx(33.33, abs=0.05)
    assert la_2h["activeSessions"] is None

    # 12h window: Lagos (3) + FCT (1)
    w12h = geo["windows"]["12h"]
    by_code_12h = {s["code"]: s for s in w12h["states"]}
    assert set(by_code_12h.keys()) == {"NG-LA", "NG-FC"}
    assert by_code_12h["NG-FC"]["featureUses"] == 1

    # 24h window: Lagos (4) + FCT (1), plus 1 unmapped and 1 outside Nigeria
    w24h = geo["windows"]["24h"]
    by_code_24h = {s["code"]: s for s in w24h["states"]}
    assert by_code_24h["NG-LA"]["activityEvents"] == 4
    assert w24h["coverage"]["mappedEvents"] == 5
    assert w24h["coverage"]["unmappedEvents"] == 1
    assert w24h["coverage"]["outsideNigeriaEvents"] == 1
    assert w24h["coverage"]["coveragePercent"] == pytest.approx(83.3, abs=0.1)


def test_active_now_live_sessions_dedup_ended_and_expiry():
    now_ms = int(datetime(2026, 12, 13, 14, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    lagos = GeoContext(kind="ng_state", state_code="NG-LA")
    rivers = GeoContext(kind="ng_state", state_code="NG-RI")

    # Active session 1 in Lagos (multiple heartbeats -> deduplicated to 1)
    repo.ingest_events(
        [
            _make_event(event_id="ev-s1-0001", event_type="app_session_started", session_id="sess-live-0001", install_id="inst-live-0001", ts_ms=now_ms - 60_000),
            _make_event(event_id="ev-s1-0002", event_type="app_session_heartbeat", session_id="sess-live-0001", install_id="inst-live-0001", ts_ms=now_ms - 30_000),
        ],
        now_ms=now_ms,
        geo_context=lagos,
    )
    # Active session 2 in Rivers, then ended -> excluded from Active Now
    repo.ingest_events(
        [
            _make_event(event_id="ev-s2-0001", event_type="app_session_started", session_id="sess-live-0002", install_id="inst-live-0002", ts_ms=now_ms - 50_000),
            _make_event(event_id="ev-s2-0002", event_type="app_session_ended", session_id="sess-live-0002", install_id="inst-live-0002", ts_ms=now_ms - 20_000),
        ],
        now_ms=now_ms,
        geo_context=rivers,
    )
    # Expired session (> 5m old) -> excluded from Active Now
    old_ts = now_ms - LIVE_SESSION_WINDOW_MS - 10_000
    repo.ingest_events(
        [
            _make_event(event_id="ev-s3-0001", event_type="app_session_started", session_id="sess-live-0003", install_id="inst-live-0003", ts_ms=old_ts),
        ],
        now_ms=old_ts,
        geo_context=rivers,
    )

    wlive = repo.get_overview(range_key="24h", now_ms=now_ms)["geoActivity"]["windows"]["live"]
    assert wlive["totalActiveSessions"] == 1
    assert len(wlive["states"]) == 1
    assert wlive["states"][0]["code"] == "NG-LA"
    assert wlive["states"][0]["activeSessions"] == 1

    # Verify temporary geo attribute TTL is <= 15 minutes
    sess_doc = repo._live_sessions["sess-live-0001"]
    assert sess_doc["geoExpireAtMs"] - now_ms <= GEO_LIVE_TTL_MS


# ---------------------------------------------------------------------------
# 13 & Privacy/Security: Collection pause, no PII/IP, auth enforcement
# ---------------------------------------------------------------------------


def test_collection_pause_privacy_and_admin_auth(monkeypatch):
    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    monkeypatch.setattr("analytics.routes.get_analytics_repository", lambda: repo)
    monkeypatch.setattr("analytics.routes.security.require_api_auth", lambda: None)

    app = api.app
    client = TestClient(app)

    # Pause analytics collection -> no new geographic activity collected
    monkeypatch.setattr(
        config_service,
        "get_authoritative_analytics_control_for_ingest",
        lambda: AnalyticsControlConfig(collectionEnabled=False, pausedReason="Maintenance"),
    )
    monkeypatch.setenv("VERCEL", "1")
    app.dependency_overrides[api.security.require_api_auth] = lambda: None
    try:
        resp_paused = client.post(
            "/analytics/v1/ingest",
            headers={
                "x-vercel-id": "sin1::test",
                "x-vercel-ip-country": "NG",
                "x-vercel-ip-country-region": "LA",
                "x-forwarded-for": "102.89.1.23",
            },
            json={
                "events": [
                    {
                        "eventId": "ev-paused-0001",
                        "eventType": "screen_viewed",
                        "installId": "inst-priv-0001",
                        "sessionId": "sess-priv-0001",
                        "versionCode": 97,
                        "versionName": "1.0.97",
                        "screenId": "movies",
                        "timestampMs": now_ms,
                    }
                ]
            },
        )
        assert resp_paused.status_code == 200
        assert resp_paused.json()["paused"] is True
        assert repo._hourly_geo == {}

        # Client-supplied lat/lon/state rejected by strict extra="forbid"
        monkeypatch.setattr(
            config_service,
            "get_authoritative_analytics_control_for_ingest",
            lambda: AnalyticsControlConfig(collectionEnabled=True, pausedReason=""),
        )
        resp_extra = client.post(
            "/analytics/v1/ingest",
            headers={"x-vercel-id": "sin1::test"},
            json={
                "events": [
                    {
                        "eventId": "ev-badgeo-0001",
                        "eventType": "screen_viewed",
                        "installId": "inst-priv-0001",
                        "sessionId": "sess-priv-0001",
                        "versionCode": 97,
                        "versionName": "1.0.97",
                        "screenId": "movies",
                        "timestampMs": now_ms,
                        "latitude": 6.5244,
                        "state": "NG-LA",
                    }
                ]
            },
        )
        assert resp_extra.status_code == 422

        # Valid trusted ingest succeeds, never persists raw IP, and admin overview requires auth
        resp_ok = client.post(
            "/analytics/v1/ingest",
            headers={
                "x-vercel-id": "sin1::test",
                "x-vercel-ip-country": "NG",
                "x-vercel-ip-country-region": "LA",
                "x-forwarded-for": "102.89.1.23",
            },
            json={
                "events": [
                    {
                        "eventId": "ev-valid-0001",
                        "eventType": "screen_viewed",
                        "installId": "inst-priv-0001",
                        "sessionId": "sess-priv-0001",
                        "versionCode": 97,
                        "versionName": "1.0.97",
                        "screenId": "movies",
                        "timestampMs": now_ms,
                    }
                ]
            },
        )
        assert resp_ok.status_code == 200

        # Unauthenticated access to admin overview is denied
        resp_unauth = client.get("/config/v1/admin/analytics/overview?range=24h")
        assert resp_unauth.status_code in (401, 403)

        # Authenticated admin overview returns aggregated geoActivity without any IP/session/install IDs
        app.dependency_overrides[config_auth.require_admin_auth] = lambda: AdminPrincipal(
            uid="admin-1", email="admin@laterbox.xyz"
        )
        monkeypatch.setattr(
            config_service,
            "get_analytics_control_if_configured",
            lambda: AnalyticsControlConfig(collectionEnabled=True, pausedReason=""),
        )
        monkeypatch.setattr(
            config_service,
            "get_enforcement_version_policy_if_configured",
            lambda: None,
        )
        resp_admin = client.get("/config/v1/admin/analytics/overview?range=24h")
        assert resp_admin.status_code == 200
        body = resp_admin.json()
        raw_geo_json = json.dumps(body["geoActivity"])
        assert "102.89.1.23" not in raw_geo_json
        assert "inst-priv-0001" not in raw_geo_json
        assert "sess-priv-0001" not in raw_geo_json
        assert body["geoActivity"]["windows"]["2h"]["states"][0]["code"] == "NG-LA"
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# Performance: Verify ZERO extra Firestore reads/writes for geo enrichment
# ---------------------------------------------------------------------------


class _FakeSnap:
    def __init__(self, doc_id: str, data: Dict[str, Any] | None):
        self.id = doc_id
        self._data = data
        self.exists = data is not None

    def to_dict(self) -> Dict[str, Any] | None:
        return dict(self._data) if self._data is not None else None


class _FakeDocRef:
    def __init__(self, col: "_FakeCollection", doc_id: str):
        self._col = col
        self.id = doc_id

    def get(self, transaction: Any = None) -> _FakeSnap:
        return _FakeSnap(self.id, self._col.docs.get(self.id))

    def set(self, data: Dict[str, Any], merge: bool = False) -> None:
        if not merge or self.id not in self._col.docs:
            self._col.docs[self.id] = _deep_apply({}, data)
        else:
            self._col.docs[self.id] = _deep_apply(self._col.docs[self.id], data)


def _deep_apply(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_apply(out[k], v)
        elif isinstance(v, dict):
            out[k] = _deep_apply({}, v)
        elif hasattr(v, "value"):  # Firestore Increment sentinel
            out[k] = int(out.get(k, 0) or 0) + int(v.value)
        else:
            out[k] = v
    return out


class _FakeQuery:
    def __init__(self, col: "_FakeCollection"):
        self._col = col

    def where(self, *args: Any, **kwargs: Any) -> "_FakeQuery":
        return self

    def limit(self, n: int) -> "_FakeQuery":
        return self

    def stream(self):
        return [_FakeSnap(k, v) for k, v in self._col.docs.items()]


class _FakeCollection:
    def __init__(self):
        self.docs: Dict[str, Dict[str, Any]] = {}

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self, doc_id)

    def where(self, *args: Any, **kwargs: Any) -> _FakeQuery:
        return _FakeQuery(self)


class _FakeBatch:
    def __init__(self):
        self.ops: List[tuple[_FakeDocRef, Dict[str, Any], bool]] = []

    def set(self, ref: _FakeDocRef, data: Dict[str, Any], merge: bool = False) -> None:
        self.ops.append((ref, data, merge))

    def commit(self) -> None:
        for ref, data, merge in self.ops:
            ref.set(data, merge=merge)


class _FakeFirestoreDB:
    def __init__(self):
        self.collections: Dict[str, _FakeCollection] = {}

    def collection(self, name: str) -> _FakeCollection:
        return self.collections.setdefault(name, _FakeCollection())

    def batch(self) -> _FakeBatch:
        return _FakeBatch()

    def get_all(self, refs: List[_FakeDocRef]):
        return [r.get() for r in refs]


def test_firestore_geo_adds_zero_extra_reads_and_writes():
    now_ms = int(datetime(2026, 12, 13, 14, 30, 0, tzinfo=timezone.utc).timestamp() * 1000)

    def _run_scenario(geo_ctx: GeoContext | None) -> tuple[int, int, int, int, Dict[str, Any]]:
        db = _FakeFirestoreDB()
        repo = FirestoreAnalyticsRepository(prefix="test")
        repo._db = lambda: db  # type: ignore[method-assign]
        repo.ingest_events(
            [
                _make_event(event_id="ev-fs-1001", event_type="app_session_started", ts_ms=now_ms - 5_000),
                _make_event(event_id="ev-fs-1002", event_type="screen_viewed", ts_ms=now_ms - 4_000),
                _make_event(event_id="ev-fs-1003", event_type="app_error_observed", error_category="playback_error", ts_ms=now_ms - 3_000),
            ],
            now_ms=now_ms,
            geo_context=geo_ctx,
        )
        ingest_reads, ingest_writes = repo._fs_reads, repo._fs_writes
        overview = repo.get_overview(range_key="24h", now_ms=now_ms)
        overview_reads = repo._fs_reads - ingest_reads
        overview_writes = repo._fs_writes - ingest_writes
        return ingest_reads, ingest_writes, overview_reads, overview_writes, overview

    ir0, iw0, or0, ow0, _ = _run_scenario(None)
    ir1, iw1, or1, ow1, ov1 = _run_scenario(GeoContext(kind="ng_state", state_code="NG-LA"))

    # Exact zero-overhead verification: same Firestore reads & writes with geo enabled!
    assert ir1 == ir0
    assert iw1 == iw0
    assert or1 == or0
    assert ow1 == ow0
    assert ov1["geoActivity"]["windows"]["2h"]["states"][0]["code"] == "NG-LA"
    assert ov1["geoActivity"]["windows"]["2h"]["states"][0]["activityEvents"] == 3
    assert ov1["geoActivity"]["windows"]["live"]["states"][0]["activeSessions"] == 1
