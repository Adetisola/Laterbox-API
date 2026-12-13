"""Phase 10 Firestore operation-budget regression tests (strictly in-memory/fake Firestore)."""

from __future__ import annotations

import time

from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository
from config.models import AdminPrincipal, default_config_payload
from config.repository import InMemoryConfigRepository
from config import service as config_service
import firestore_telemetry
from tests.test_firestore_quota_optimizations import _CountingDb


def _make_event(
    event_id: str,
    event_type: str,
    *,
    ts_ms: int,
    install_id: str = "inst-budget-1",
    session_id: str = "sess-budget-1",
    is_offline_replay: bool = False,
) -> AnalyticsEventInput:
    return AnalyticsEventInput(
        eventId=event_id,
        eventType=event_type,
        installId=install_id,
        sessionId=session_id,
        timestampMs=ts_ms,
        versionName="1.0.97",
        versionCode=97,
        isOfflineReplay=is_offline_replay,
        screenId="inbox" if event_type == "screen_viewed" else None,
        featureId="assistant_chat" if event_type == "feature_used" else None,
    )


def test_heartbeat_only_batch_skips_daily_write_and_stale_heartbeat_writes_zero():
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    fake_db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = fake_db
    repo._cached_db_id = ""
    now_ms = int(time.time() * 1000)

    # First heartbeat: 1 read (live_sessions) + 1 write (live_sessions only; 0 analytics_daily writes!)
    res1 = repo.ingest_events([_make_event("hb-budget-01", "app_session_heartbeat", ts_ms=now_ms)], now_ms=now_ms)
    assert res1["acceptedCount"] == 1
    assert res1["liveUpdated"] == 1
    assert repo._fs_reads == 1
    assert repo._fs_writes == 1
    assert fake_db.writes_by_col.get("test_analytics_daily", 0) == 0
    assert fake_db.writes_by_col.get("test_analytics_live_sessions", 0) == 1

    # Stale heartbeat (older timestamp): 1 read + 0 writes
    prev_reads, prev_writes = repo._fs_reads, repo._fs_writes
    res2 = repo.ingest_events([_make_event("hb-budget-02", "app_session_heartbeat", ts_ms=now_ms - 5_000)], now_ms=now_ms)
    assert res2["acceptedCount"] == 1
    assert repo._fs_reads - prev_reads == 1
    assert repo._fs_writes - prev_writes == 0


def test_non_heartbeat_live_session_throttled_within_90s_but_preserves_session_end_and_exact_once_dedupe():
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    fake_db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = fake_db
    repo._cached_db_id = ""
    t0 = int(time.time() * 1000)

    # 1. Session start writes live_session + install + window + daily + event marker + lifetime counter
    repo.ingest_events([_make_event("ev-start-01", "app_session_started", ts_ms=t0)], now_ms=t0)
    live_before = dict(fake_db.collection("test_analytics_live_sessions").docs["sess-budget-1"])
    assert live_before["lastHeartbeatAtMs"] == t0

    # 2. Screen view 30s later (<90s): throttles live_session write while STILL recording per-event dedupe + daily!
    t1 = t0 + 30_000
    writes_before = repo._fs_writes
    res_sv = repo.ingest_events([_make_event("ev-sv-0001", "screen_viewed", ts_ms=t1)], now_ms=t1)
    assert res_sv["acceptedCount"] == 1
    assert res_sv["liveUpdated"] == 0
    # Exactly 2 writes: 1 event dedupe marker + 1 daily rollup (no live_session, no install, no window write)
    assert repo._fs_writes - writes_before == 2
    assert fake_db.collection("test_analytics_live_sessions").docs["sess-budget-1"]["lastHeartbeatAtMs"] == t0

    # 3. Duplicate replay of ev-sv-0001 produces 0 writes (exact-once idempotency preserved)
    writes_before_dup = repo._fs_writes
    res_dup = repo.ingest_events([_make_event("ev-sv-0001", "screen_viewed", ts_ms=t1)], now_ms=t1 + 5_000)
    assert res_dup["skippedDuplicates"] == 1
    assert repo._fs_writes == writes_before_dup

    # 4. Session end 45s later (<90s) is ALWAYS written immediately to live_sessions
    t2 = t0 + 45_000
    repo.ingest_events([_make_event("ev-end-001", "app_session_ended", ts_ms=t2)], now_ms=t2)
    live_after = fake_db.collection("test_analytics_live_sessions").docs["sess-budget-1"]
    assert live_after["ended"] is True
    assert live_after["endedAtMs"] == t2


def test_batch_of_10_and_20_events_budget_assertions():
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    fake_db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = fake_db
    repo._cached_db_id = ""
    t0 = int(time.time() * 1000)

    # Seed session start first
    repo.ingest_events([_make_event("seed-start", "app_session_started", ts_ms=t0)], now_ms=t0)

    # Batch of 10 screen views within 90s: 10 event markers + 1 merged daily = 11 writes
    r0, w0 = repo._fs_reads, repo._fs_writes
    batch10 = [_make_event(f"sv10-ev-{i:02d}", "screen_viewed", ts_ms=t0 + 1000 + i * 100) for i in range(10)]
    res10 = repo.ingest_events(batch10, now_ms=t0 + 10_000)
    assert res10["acceptedCount"] == 10
    assert repo._fs_reads - r0 == 13  # 10 event dedupe reads + 1 install + 1 window + 1 live
    assert repo._fs_writes - w0 == 11  # 10 event markers + 1 merged daily (live throttled!)

    # Batch of 20 feature events within 90s: 20 event markers + 1 merged daily = 21 writes
    r1, w1 = repo._fs_reads, repo._fs_writes
    batch20 = [_make_event(f"fu20-ev-{i:02d}", "feature_used", ts_ms=t0 + 20_000 + i * 100) for i in range(20)]
    res20 = repo.ingest_events(batch20, now_ms=t0 + 30_000)
    assert res20["acceptedCount"] == 20
    assert repo._fs_reads - r1 == 23  # 20 event dedupe reads + 3 state docs
    assert repo._fs_writes - w1 == 21  # 20 event markers + 1 merged daily


def test_remote_config_300s_ttl_with_immediate_publish_invalidation_and_force_refresh_bypass():
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    try:
        # 1. Cold fetch triggers 1 point_read
        rec1, status1 = config_service.get_published_cached()
        assert status1 == "miss"
        snap1 = firestore_telemetry.get_firestore_telemetry_snapshot()
        assert snap1["totals"]["reads"] == 1

        # 2. Warm fetch within 300s hits cache (0 extra reads)
        rec2, status2 = config_service.get_published_cached()
        assert status2 == "hit"
        assert rec2.revision == rec1.revision
        assert firestore_telemetry.get_firestore_telemetry_snapshot()["totals"]["reads"] == 1

        # 3. Urgent maintenance publish immediately invalidates cache (no 300s delay!)
        admin = AdminPrincipal(uid="admin-1", email="admin@laterbox.xyz")
        cand = default_config_payload().model_dump(mode="json")
        cand["maintenance"]["enabled"] = True
        cand["maintenance"]["mode"] = "partial"
        cand["maintenance"]["message"] = "Urgent maintenance active"
        pub = config_service.publish_draft(
            expected_base_revision=rec1.revision,
            summary="Urgent maintenance",
            actor=admin,
            raw_config=cand,
        )
        rec3, status3 = config_service.get_published_cached()
        assert status3 == "miss"
        assert rec3.revision == pub.revision
        assert rec3.config.maintenance.enabled is True

        # 4. Explicit force_refresh bypasses cache immediately
        rec4, status4 = config_service.get_published_cached(force_refresh=True)
        assert status4 == "miss"
        assert rec4.revision == pub.revision
    finally:
        config_service.set_config_repository_for_testing(None)


def test_firestore_telemetry_counts_read_alias_deletes_and_retries():
    firestore_telemetry.reset_firestore_telemetry_for_testing()
    firestore_telemetry.record_firestore_op(repository="ei_v3", collection="serving_pool", op_type="read", count=2)
    firestore_telemetry.record_firestore_op(repository="analytics", collection="events", op_type="delete", count=3)
    firestore_telemetry.record_firestore_op(repository="config", collection="published", op_type="transaction_retry", count=1)
    snap = firestore_telemetry.get_firestore_telemetry_snapshot()
    assert snap["totals"]["reads"] == 2
    assert snap["totals"]["deletes"] == 3
    assert snap["totals"]["transactionRetries"] == 1


def test_ei_v3_unchanged_profile_skip_and_metrics_cache():
    from ei.v3_models import UserUnderstandingProfileV3
    from ei.v3_repository import EiV3Repository
    from tests.test_ei2_sync_durability import _FakeFirestoreDb

    firestore_telemetry.reset_firestore_telemetry_for_testing()
    fake_db = _FakeFirestoreDb()
    repo = EiV3Repository(prefix="test", db_override=fake_db)
    scope = "user:budget-ei-1"

    # First save_profile writes 1 doc
    prof = UserUnderstandingProfileV3(scopeKey=scope, consentActive=True)
    repo.save_profile(scope, prof)
    assert repo._fs_writes == 1

    # Identical save_profile skips Firestore write (0 extra writes)
    repo.save_profile(scope, prof)
    assert repo._fs_writes == 1

    # get_evaluation_metrics reads once even when doc doesn't exist, then serves from cache (0 extra reads)
    r0 = repo._fs_reads
    m1 = repo.get_evaluation_metrics(scope)
    assert repo._fs_reads - r0 == 1
    m2 = repo.get_evaluation_metrics(scope)
    assert repo._fs_reads - r0 == 1
    assert m1 == m2


def test_analytics_overview_cache_hit_within_600s_triggers_zero_reads():
    fake_db = _CountingDb()
    repo = FirestoreAnalyticsRepository(prefix="test")
    repo._cached_db = fake_db
    repo._cached_db_id = ""

    repo.get_overview(range_key="7d")
    reads_after_cold = repo._fs_reads
    # Second call 400s later (<600s default TTL) must serve from cache with 0 Firestore reads
    with repo._overview_lock:
        for k, (val, exp) in list(repo._overview_cache.items()):
            repo._overview_cache[k] = (val, exp - 400.0)
    repo.get_overview(range_key="7d")
    assert repo._fs_reads == reads_after_cold
    assert repo._overview_cache_hits >= 1


def test_notifications_overview_default_ttl_is_600s():
    import inspect
    from notifications_intel.repository import FirestoreNotificationsRepository

    src = inspect.getsource(FirestoreNotificationsRepository.get_overview)
    assert '"600.0"' in src
