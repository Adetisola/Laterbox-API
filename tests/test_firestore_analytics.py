"""Tests for FirestoreAnalyticsRepository transactional atomicity, fail-closed deduplication, session concurrency, and expiry."""

from __future__ import annotations

import copy
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pytest
from firebase_admin import firestore as fb_firestore

from analytics.models import AnalyticsEventInput, RETENTION_DAYS
from analytics.repository import FirestoreAnalyticsRepository


class _FakeSnapshot:
    def __init__(self, doc_id: str, data: Optional[Dict[str, Any]]) -> None:
        self.id = doc_id
        self._data = copy.deepcopy(data) if data is not None else None
        self.exists = self._data is not None

    def to_dict(self) -> Optional[Dict[str, Any]]:
        return copy.deepcopy(self._data) if self._data is not None else None


class _FakeDocumentRef:
    def __init__(self, store: Dict[str, Dict[str, Dict[str, Any]]], col_name: str, doc_id: str) -> None:
        self._store = store
        self.col_name = col_name
        self.id = doc_id

    def get(self, transaction: Any = None) -> _FakeSnapshot:
        if transaction is not None:
            return transaction.get_doc(self)
        data = self._store.get(self.col_name, {}).get(self.id)
        return _FakeSnapshot(self.id, data)


class _FakeQuery:
    def __init__(self, docs: Dict[str, Dict[str, Any]], field: str, op: str, value: Any) -> None:
        self._docs = docs
        self._field = field
        self._op = op
        self._value = value

    def stream(self) -> List[_FakeSnapshot]:
        out = []
        for doc_id, data in self._docs.items():
            val = data.get(self._field)
            if self._op == ">=" and val is not None and val >= self._value:
                out.append(_FakeSnapshot(doc_id, data))
        return out


class _FakeCollectionRef:
    def __init__(self, store: Dict[str, Dict[str, Dict[str, Any]]], name: str) -> None:
        self._store = store
        self.name = name

    def document(self, doc_id: str) -> _FakeDocumentRef:
        return _FakeDocumentRef(self._store, self.name, doc_id)

    def where(self, field: str, op: str, value: Any) -> _FakeQuery:
        return _FakeQuery(self._store.get(self.name, {}), field, op, value)


class _FakeTransaction:
    def __init__(self, db: "_FakeFirestoreDb") -> None:
        self._db = db
        self._ops: List[tuple[str, _FakeDocumentRef, Dict[str, Any], bool]] = []
        self._wrote = False

    def get_doc(self, ref: _FakeDocumentRef) -> _FakeSnapshot:
        if self._wrote:
            raise AssertionError("Firestore transactions require all reads before writes")
        if self._db.fail_on_read_col == ref.col_name:
            raise RuntimeError("Simulated Firestore read failure")
        data = self._db.store.get(ref.col_name, {}).get(ref.id)
        return _FakeSnapshot(ref.id, data)

    def set(self, ref: _FakeDocumentRef, payload: Dict[str, Any], merge: bool = False) -> None:
        self._wrote = True
        self._ops.append(("set", ref, copy.deepcopy(payload), merge))

    def run(self, fn: Any) -> Any:
        result = fn(self)
        if self._db.fail_on_commit_event_id and any(
            op[1].col_name.endswith("_analytics_events") and op[1].id == self._db.fail_on_commit_event_id
            for op in self._ops
        ):
            raise RuntimeError("Simulated commit failure")
        for _, ref, payload, merge in self._ops:
            col = self._db.store.setdefault(ref.col_name, {})
            existing = copy.deepcopy(col.get(ref.id, {})) if merge else {}
            _apply_merge_update(existing, payload)
            col[ref.id] = existing
        return result


def _apply_merge_update(target: Dict[str, Any], payload: Dict[str, Any]) -> None:
    """
    Accurately mirrors real Firestore `document.set(payload, merge=True)`:
    - Nested dicts are merged recursively into nested maps.
    - Dotted string keys are stored as literal top-level field names (NOT split on '.').
    """
    for key, val in payload.items():
        if isinstance(val, fb_firestore.Increment):
            target[key] = int(target.get(key, 0) or 0) + int(val.value)
        elif isinstance(val, dict):
            existing = target.get(key)
            if not isinstance(existing, dict):
                existing = {}
                target[key] = existing
            _apply_merge_update(existing, val)
        else:
            target[key] = copy.deepcopy(val)


class _FakeFirestoreDb:
    def __init__(self) -> None:
        self.store: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self.fail_on_read_col: Optional[str] = None
        self.fail_on_commit_event_id: Optional[str] = None

    def collection(self, name: str) -> _FakeCollectionRef:
        return _FakeCollectionRef(self.store, name)

    def transaction(self) -> _FakeTransaction:
        return _FakeTransaction(self)

    def get_all(self, refs: List[_FakeDocumentRef]) -> List[_FakeSnapshot]:
        return [ref.get() for ref in refs]


def _make_event(
    event_id: str,
    event_type: str,
    *,
    ts_ms: int,
    install_id: str = "inst_aaaaaaaa",
    session_id: str = "sess_aaaaaaaa",
    version_code: int = 64,
    version_name: str = "1.0.64",
    screen_id: Optional[str] = None,
    feature_id: Optional[str] = None,
    offline_replay: bool = False,
) -> AnalyticsEventInput:
    return AnalyticsEventInput(
        eventId=event_id,
        eventType=event_type,
        installId=install_id,
        sessionId=session_id,
        versionCode=version_code,
        versionName=version_name,
        screenId=screen_id,
        featureId=feature_id,
        timestampMs=ts_ms,
        isOfflineReplay=offline_replay,
    )


def test_firestore_repo_atomic_ingestion_and_duplicate_retries(monkeypatch):
    db = _FakeFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    now_ms = int(time.time() * 1000)
    ev1 = _make_event("ev_fs_0001", "app_session_started", ts_ms=now_ms - 5_000)
    ev2 = _make_event("ev_fs_0002", "screen_viewed", ts_ms=now_ms - 3_000, screen_id="movies")

    res = repo.ingest_events([ev1, ev2], now_ms=now_ms)
    assert res == {"acceptedCount": 2, "skippedDuplicates": 0, "liveUpdated": 2}

    # Same-process retry skipped via committed local + durable check
    retry_local = repo.ingest_events([ev1, ev2], now_ms=now_ms)
    assert retry_local == {"acceptedCount": 0, "skippedDuplicates": 2, "liveUpdated": 0}

    # Fresh repository instance (simulating serverless restart) still dedupes durably from Firestore
    repo_fresh = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo_fresh, "_db", lambda: db)
    retry_fresh = repo_fresh.ingest_events([ev1], now_ms=now_ms)
    assert retry_fresh == {"acceptedCount": 0, "skippedDuplicates": 1, "liveUpdated": 0}

    ov = repo_fresh.get_overview("7d", now_ms=now_ms)
    assert ov["kpis"]["totalEvents"] == 2
    assert ov["kpis"]["totalSessions"] == 1
    assert ov["kpis"]["totalScreenViews"] == 1
    assert ov["kpis"]["liveActiveSessions"] == 1


def test_firestore_repo_fails_closed_and_rolls_back_on_partial_commit_failure(monkeypatch):
    db = _FakeFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    now_ms = int(time.time() * 1000)
    ev1 = _make_event("ev_fs_ok_1", "app_session_started", ts_ms=now_ms - 4_000)
    ev2 = _make_event("ev_fs_fail_2", "feature_used", ts_ms=now_ms - 2_000, feature_id="pip_playback")

    db.fail_on_commit_event_id = "ev_fs_fail_2"
    with pytest.raises(RuntimeError, match="Simulated commit failure"):
        repo.ingest_events([ev1, ev2], now_ms=now_ms)

    # ev_fs_fail_2 was NOT claimed and its aggregates were NOT incremented
    assert "ev_fs_ok_1" in db.store["testlb_analytics_events"]
    assert "ev_fs_fail_2" not in db.store["testlb_analytics_events"]

    # When client retries the failed batch, ev1 is skipped as duplicate and ev2 commits cleanly once!
    db.fail_on_commit_event_id = None
    retry_res = repo.ingest_events([ev1, ev2], now_ms=now_ms)
    assert retry_res == {"acceptedCount": 1, "skippedDuplicates": 1, "liveUpdated": 1}

    ov = repo.get_overview("7d", now_ms=now_ms)
    assert ov["kpis"]["totalEvents"] == 2
    assert ov["kpis"]["totalFeatureUses"] == 1


def test_firestore_repo_read_storage_error_never_fails_open(monkeypatch):
    db = _FakeFirestoreDb()
    db.fail_on_read_col = "testlb_analytics_events"
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    now_ms = int(time.time() * 1000)
    ev = _make_event("ev_fs_err_1", "app_session_started", ts_ms=now_ms)

    with pytest.raises(RuntimeError, match="Simulated Firestore read failure"):
        repo.ingest_events([ev], now_ms=now_ms)

    # Local dedupe cache must NOT remember an uncommitted event
    db.fail_on_read_col = None
    res = repo.ingest_events([ev], now_ms=now_ms)
    assert res["acceptedCount"] == 1


def test_firestore_repo_session_concurrency_ordering_reactivation_and_expiry(monkeypatch):
    db = _FakeFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    now_ms = int(time.time() * 1000)
    sid = "sess_conc_1"

    # 1. Start at t-20s, end at t-10s
    repo.ingest_events(
        [
            _make_event("ev_conc_01", "app_session_started", session_id=sid, ts_ms=now_ms - 20_000),
            _make_event("ev_conc_02", "app_session_ended", session_id=sid, ts_ms=now_ms - 10_000),
        ],
        now_ms=now_ms,
    )
    sess_doc = db.store["testlb_analytics_live_sessions"][sid]
    assert sess_doc["ended"] is True

    # 2. Out-of-order old heartbeat at t-15s must NOT resurrect ended session
    res_old_hb = repo.ingest_events(
        [_make_event("ev_conc_03", "app_session_heartbeat", session_id=sid, ts_ms=now_ms - 15_000)],
        now_ms=now_ms,
    )
    assert res_old_hb["liveUpdated"] == 0
    assert db.store["testlb_analytics_live_sessions"][sid]["ended"] is True

    # 3. Genuine reactivation at t-5s > endedAtMs reactivates cleanly
    res_react = repo.ingest_events(
        [_make_event("ev_conc_04", "app_session_started", session_id=sid, ts_ms=now_ms - 5_000)],
        now_ms=now_ms,
    )
    assert res_react["liveUpdated"] == 1
    assert db.store["testlb_analytics_live_sessions"][sid]["ended"] is False

    # 4. Stale older end event (t-8s < reactivated heartbeat t-5s) must NOT close reactivated session
    repo.ingest_events(
        [_make_event("ev_conc_05", "app_session_ended", session_id=sid, ts_ms=now_ms - 8_000)],
        now_ms=now_ms,
    )
    assert db.store["testlb_analytics_live_sessions"][sid]["ended"] is False

    # 5. Offline replay event does not touch live session, but updates install/version rollups
    res_replay = repo.ingest_events(
        [
            _make_event(
                "ev_conc_06",
                "app_session_started",
                install_id="inst_bbbbbbbb",
                session_id="sess_offline_2",
                version_code=63,
                version_name="1.0.63",
                ts_ms=now_ms - 3_000,
                offline_replay=True,
            )
        ],
        now_ms=now_ms,
    )
    assert res_replay["liveUpdated"] == 0
    assert "sess_offline_2" not in db.store["testlb_analytics_live_sessions"]

    # 6. Verify expireAt timestamps are populated ~45 days out on events, installs, and live sessions
    ev_exp = db.store["testlb_analytics_events"]["ev_conc_01"]["expireAt"]
    inst_exp = db.store["testlb_analytics_installs"]["inst_aaaaaaaa"]["expireAt"]
    sess_exp = db.store["testlb_analytics_live_sessions"][sid]["expireAt"]
    expected_min = datetime.fromtimestamp((now_ms + (RETENTION_DAYS - 1) * 86400 * 1000) / 1000.0, tz=timezone.utc)
    assert ev_exp >= expected_min
    assert inst_exp >= expected_min
    assert sess_exp >= expected_min

    # 7. Version distribution counts distinct installs cleanly
    ov = repo.get_overview("7d", now_ms=now_ms)
    assert ov["kpis"]["activeInstalls"] == 2
    assert sum(v["count"] for v in ov["versionDistribution"]) == 2


def test_firestore_repo_4d_missing_version_expired_read_and_midnight_24h(monkeypatch):
    db = _FakeFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    # Set current clock to 00:30 UTC so 24h range crosses UTC midnight into yesterday
    now_dt = datetime(2026, 11, 22, 0, 30, 0, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)

    yesterday_ev = _make_event(
        "ev_fs_yest_1",
        "app_session_started",
        install_id="inst_mid_01",
        session_id="sess_mid_01",
        version_code=198,
        version_name="1.0.65",
        ts_ms=now_ms - 3 * 3600 * 1000,  # 21:30 UTC yesterday
    )
    upgrade_old = _make_event(
        "ev_fs_upg_1",
        "app_session_started",
        install_id="inst_mid_02",
        session_id="sess_mid_02",
        version_code=195,
        version_name="1.0.64",
        ts_ms=now_ms - 2 * 86400 * 1000,
    )
    upgrade_new = _make_event(
        "ev_fs_upg_2",
        "application_version_seen",
        install_id="inst_mid_02",
        session_id="sess_mid_03",
        version_code=198,
        version_name="1.0.65",
        ts_ms=now_ms - 10 * 60 * 1000,
    )
    repo.ingest_events([yesterday_ev, upgrade_old, upgrade_new], now_ms=now_ms)

    # Simulate one legacy install doc without version metadata and one expired install doc not yet deleted by TTL
    db.store["testlb_analytics_installs"]["inst_no_ver"] = {
        "installId": "inst_no_ver",
        "lastSeenAtMs": now_ms - 60_000,
        "expireAt": datetime(2026, 12, 30, 0, 0, 0, tzinfo=timezone.utc),
    }
    db.store["testlb_analytics_installs"]["inst_expired_unread"] = {
        "installId": "inst_expired_unread",
        "lastSeenAtMs": now_ms - 60_000,
        "versionName": "1.0.10",
        "versionCode": 10,
        "versionLabel": "1.0.10 (10)",
        "expireAt": datetime(2026, 11, 21, 0, 0, 0, tzinfo=timezone.utc),
    }

    ov_24h = repo.get_overview("24h", now_ms=now_ms)
    assert len(ov_24h["trend"]) == 24
    # Yesterday's 21:00 UTC bucket MUST be populated across midnight UTC
    assert sum(p["sessionsStarted"] for p in ov_24h["trend"]) == 1

    ov_4d = repo.get_overview("4d", now_ms=now_ms)
    assert ov_4d["range"] == "4d"
    assert len(ov_4d["trend"]) == 4
    assert ov_4d["kpis"]["activeInstalls"] == 3  # inst_mid_01, inst_mid_02, inst_no_ver (expired excluded!)
    assert ov_4d["missingVersionInstallCount"] == 1
    assert len(ov_4d["versionDistribution"]) == 1
    assert ov_4d["versionDistribution"][0]["versionName"] == "1.0.65"
    assert ov_4d["versionDistribution"][0]["count"] == 2
    assert ov_4d["versionDistribution"][0]["sharePercent"] == 66.7


def test_firestore_repo_writes_nested_maps_reads_legacy_dotted_and_24h_cross_midnight(monkeypatch):
    db = _FakeFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    # 2026-11-23T01:25:00Z -> current partial hour 01, 24h window spans 2026-11-22 02:00..23:00 + 2026-11-23 00:00..01:00
    now_dt = datetime(2026, 11, 23, 1, 25, 0, tzinfo=timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)

    # Seed legacy dotted-key document for yesterday 22:00 UTC (inside 24h) and 00:30 UTC (outside 24h: ~25h ago)
    db.store.setdefault("testlb_analytics_daily", {})["2026-11-22"] = {
        "day": "2026-11-22",
        "eventsCount": 3,
        "rawSignalsCount": 3,
        "sessionsStarted": 1,
        "screenViews": 1,
        "featureUses": 1,
        "features.assistant_chat": 1,
        "screens.inbox": 1,
        # Inside 24h (22:xx UTC yesterday):
        "hourly.22.eventsCount": 2,
        "hourly.22.rawSignalsCount": 2,
        "hourly.22.screenViews": 1,
        "hourly.22.featureUses": 1,
        "hourly.22.screens.inbox": 1,
        "hourly.22.features.assistant_chat": 1,
        # Outside 24h (00:xx UTC yesterday):
        "hourly.00.eventsCount": 1,
        "hourly.00.rawSignalsCount": 1,
        "hourly.00.sessionsStarted": 1,
    }

    # Ingest new nested-map events for current partial hour (01:10 UTC today) & yesterday 23:40 UTC
    yest_2340_ms = int(datetime(2026, 11, 22, 23, 40, 0, tzinfo=timezone.utc).timestamp() * 1000)
    today_0110_ms = int(datetime(2026, 11, 23, 1, 10, 0, tzinfo=timezone.utc).timestamp() * 1000)
    events = [
        _make_event("ev_nested_y1", "app_session_started", ts_ms=yest_2340_ms),
        _make_event("ev_nested_t1", "screen_viewed", ts_ms=today_0110_ms, screen_id="movies"),
        _make_event("ev_nested_t2", "feature_used", ts_ms=today_0110_ms + 1_000, feature_id="youtube_transcripts"),
        AnalyticsEventInput(
            eventId="ev_nested_t3",
            eventType="app_error_observed",
            installId="inst_aaaaaaaa",
            sessionId="sess_aaaaaaaa",
            versionCode=68,
            versionName="1.0.68",
            errorCategory="api_http_error",
            httpStatus=502,
            timestampMs=today_0110_ms + 2_000,
        ),
        AnalyticsEventInput(
            eventId="ev_nested_t4",
            eventType="performance_metric",
            installId="inst_aaaaaaaa",
            sessionId="sess_aaaaaaaa",
            versionCode=68,
            versionName="1.0.68",
            metricName="app_startup_ms",
            durationMs=320,
            timestampMs=today_0110_ms + 3_000,
        ),
    ]
    res = repo.ingest_events(events, now_ms=now_ms)
    assert res["acceptedCount"] == 5

    # Verify stored Firestore document uses GENUINELY nested maps (NOT literal dotted keys!)
    today_doc = db.store["testlb_analytics_daily"]["2026-11-23"]
    assert all("." not in k for k in today_doc.keys())
    assert today_doc["screens"]["movies"] == 1
    assert today_doc["features"]["youtube_transcripts"] == 1
    assert today_doc["errors"]["api_http_error"] == 1
    assert today_doc["perf"]["app_startup_ms"]["sumMs"] == 320
    assert today_doc["perf"]["app_startup_ms"]["count"] == 1
    assert today_doc["perf"]["app_startup_ms"]["buckets"]["le_350"] == 1
    assert today_doc["hourly"]["01"]["screenViews"] == 1
    assert today_doc["hourly"]["01"]["screens"]["movies"] == 1
    assert today_doc["hourly"]["01"]["features"]["youtube_transcripts"] == 1
    assert today_doc["hourly"]["01"]["errors"]["api_http_error"] == 1
    assert today_doc["hourly"]["01"]["perf"]["app_startup_ms"]["buckets"]["le_350"] == 1

    # 24h overview merges yesterday 22:00 (legacy dotted) + yesterday 23:00 (nested) + today 01:00 (nested), excluding 00:00 yesterday
    ov24 = repo.get_overview("24h", now_ms=now_ms)
    assert ov24["kpis"]["totalSessions"] == 1  # yesterday 00:00 excluded
    assert ov24["kpis"]["totalScreenViews"] == 2  # inbox (legacy) + movies (nested)
    assert ov24["kpis"]["totalFeatureUses"] == 2  # assistant_chat (legacy) + youtube_transcripts (nested)
    assert ov24["kpis"]["totalErrorEvents"] == 1
    assert {s["id"]: s["count"] for s in ov24["topScreens"]} == {"inbox": 1, "movies": 1}
    assert {f["id"]: f["count"] for f in ov24["topFeatures"]} == {"assistant_chat": 1, "youtube_transcripts": 1}
    assert ov24["errorBreakdown"] == [{"id": "api_http_error", "label": "Backend Request Error", "count": 1}]
    assert ov24["performanceSummary"][0]["avgMs"] == 320
    assert ov24["performanceSummary"][0]["p95Ms"] == 350

    # 4d overview reads both legacy dotted & nested daily totals without double-counting
    ov4d = repo.get_overview("4d", now_ms=now_ms)
    assert ov4d["kpis"]["totalSessions"] == 2  # 1 legacy yesterday + 1 nested yesterday (0 sessions today)
    assert ov4d["kpis"]["totalScreenViews"] == 2
    assert ov4d["kpis"]["totalFeatureUses"] == 2
    assert ov4d["kpis"]["totalErrorEvents"] == 1
    assert {f["id"]: f["count"] for f in ov4d["topFeatures"]} == {"assistant_chat": 1, "youtube_transcripts": 1}


def test_version_enforcement_check_does_not_block_when_firestore_write_stalls(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setenv("LATERBOX_ENFORCEMENT_FLUSH_INTERVAL_SEC", "0")
    stored: Dict[str, Dict[str, Any]] = {}
    write_started = time.monotonic()

    class _SlowDocRef:
        def __init__(self, col_name: str, doc_id: str) -> None:
            self.col_name = col_name
            self.doc_id = doc_id

        def set(self, payload: Dict[str, Any], merge: bool = False, timeout: float = 3.0) -> None:
            time.sleep(0.35)
            stored.setdefault(self.col_name, {})[self.doc_id] = copy.deepcopy(payload)

    class _SlowColRef:
        def __init__(self, col_name: str) -> None:
            self.col_name = col_name

        def document(self, doc_id: str) -> _SlowDocRef:
            return _SlowDocRef(self.col_name, doc_id)

    class _SlowDb:
        def collection(self, name: str) -> _SlowColRef:
            return _SlowColRef(name)

    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: _SlowDb())

    now_ms = int(datetime(2026, 11, 23, 12, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    t0 = time.monotonic()
    repo.record_version_enforcement_check("supported", now_ms=now_ms)
    repo.record_version_enforcement_check("supported", now_ms=now_ms)
    elapsed = time.monotonic() - t0
    # Must return virtually immediately without blocking the HTTP request thread
    assert elapsed < 0.1

    # Wait briefly for daemon flush to complete and verify coalesced/written nested enforcementChecks
    deadline = time.monotonic() + 2.0
    while "testlb_analytics_daily" not in stored and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "2026-11-23" in stored.get("testlb_analytics_daily", {})
    doc = stored["testlb_analytics_daily"]["2026-11-23"]
    assert "enforcementChecks" in doc
    assert "12" in doc.get("hourly", {})


def test_ingest_events_dedupes_within_single_batch_and_caches_overview(monkeypatch):
    db = _FakeFirestoreDb()
    repo = FirestoreAnalyticsRepository(prefix="testlb")
    monkeypatch.setattr(repo, "_db", lambda: db)

    now_ms = int(time.time() * 1000)
    ev = _make_event("ev_same_batch_1", "screen_viewed", ts_ms=now_ms - 1_000, screen_id="inbox")
    res = repo.ingest_events([ev, ev], now_ms=now_ms)
    assert res == {"acceptedCount": 1, "skippedDuplicates": 1, "liveUpdated": 1}

    # Verify now_ms=None overview call caches across consecutive reads until an accepted ingest invalidates it
    query_calls = 0
    orig_get_all = db.get_all

    def _counting_get_all(refs):
        nonlocal query_calls
        query_calls += 1
        return orig_get_all(refs)

    monkeypatch.setattr(db, "get_all", _counting_get_all)
    ov1 = repo.get_overview("4d")
    ov2 = repo.get_overview("4d")
    assert ov1["kpis"] == ov2["kpis"]
    assert query_calls == 1

    ev2 = _make_event("ev_same_batch_2", "feature_used", ts_ms=int(time.time() * 1000) - 500, feature_id="assistant_chat")
    repo.ingest_events([ev2])
    repo.get_overview("4d")
    assert query_calls == 2

    # Failure during transaction commit for an unpersisted event does not poison _seen_set; retry succeeds cleanly once
    ev_fail = _make_event("ev_batch_rollback_1", "feature_used", ts_ms=now_ms - 400, feature_id="smart_reminders")
    db.fail_on_commit_event_id = "ev_batch_rollback_1"
    with pytest.raises(RuntimeError, match="Simulated commit failure"):
        repo.ingest_events([ev_fail, ev_fail], now_ms=now_ms)
    db.fail_on_commit_event_id = None
    retry_res = repo.ingest_events([ev_fail, ev_fail], now_ms=now_ms)
    assert retry_res == {"acceptedCount": 1, "skippedDuplicates": 1, "liveUpdated": 1}
