"""Tests for SQLite WAL hardening: BEGIN IMMEDIATE transactions, rollup tables,
TTL pruning, and analytics quota-breaker bypass.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

import api
from analytics.repository import InMemoryAnalyticsRepository, set_analytics_repository_for_testing
from ei.v3_repository import EiV3Repository
from storage.sqlite_firestore import SqliteTransaction
from tests.test_support import make_sqlite_client, make_test_client


def test_sqlite_transaction_commit_and_rollback(tmp_path: Path):
    db = make_sqlite_client(tmp_path=tmp_path, filename="tx.db")
    try:
        ref = db.collection("leases").document("scope_1")
        counter_ref = db.collection("counters").document("c1")

        # Commit path + read-your-own-writes
        with db.transaction() as tx:
            assert isinstance(tx, SqliteTransaction)
            assert tx.get(ref).exists is False
            tx.set(ref, {"owner": "w1", "count": 1})
            tx.set(counter_ref, {"val": 10})
            assert ref.get(transaction=tx).to_dict()["owner"] == "w1"
            tx.update(counter_ref, {"val": 15})
            assert tx.get(counter_ref).to_dict()["val"] == 15

        assert ref.get().to_dict() == {"owner": "w1", "count": 1}
        assert counter_ref.get().to_dict() == {"val": 15}

        # Rollback path leaves prior state intact
        with pytest.raises(RuntimeError, match="boom"):
            with db.transaction() as tx:
                tx.update(ref, {"owner": "w2", "count": 99})
                tx.delete(counter_ref)
                assert tx.get(counter_ref).exists is False
                raise RuntimeError("boom")

        assert ref.get().to_dict() == {"owner": "w1", "count": 1}
        assert counter_ref.get().to_dict() == {"val": 15}

        # Delete & create inside committed transaction
        with db.transaction() as tx:
            tx.delete(counter_ref)
            tx.create(db.collection("items").document("i1"), {"ok": True})
        assert counter_ref.get().exists is False
        assert db.collection("items").document("i1").get().to_dict() == {"ok": True}

        # .run(fn) helper
        def _txn_fn(t: SqliteTransaction) -> int:
            snap = t.get(ref)
            nxt = int(snap.to_dict()["count"]) + 4
            t.set(ref, {"count": nxt}, merge=True)
            return nxt

        assert db.transaction().run(_txn_fn) == 5
        assert ref.get().to_dict() == {"owner": "w1", "count": 5}
    finally:
        db.close()


def test_sqlite_transaction_firestore_transactional_decorator_and_concurrent_leases(tmp_path: Path):
    from google.cloud import firestore as fb_fs

    db_path = str(tmp_path / "leases.db")
    db1 = make_sqlite_client(db_path)
    db2 = make_sqlite_client(db_path)
    try:
        # 1. Direct @fb_fs.transactional compatibility including rollback on error
        target = db1.collection("txn_demo").document("d1")

        @fb_fs.transactional
        def _write_ok(tx):
            snap = target.get(transaction=tx)
            val = (snap.to_dict() or {}).get("v", 0) + 1
            tx.set(target, {"v": val}, merge=True)
            return val

        assert _write_ok(db1.transaction(max_attempts=2)) == 1
        assert target.get().to_dict() == {"v": 1}

        @fb_fs.transactional
        def _write_fail(tx):
            tx.set(target, {"v": 999}, merge=True)
            raise ValueError("abort txn")

        with pytest.raises(ValueError, match="abort txn"):
            _write_fail(db1.transaction())
        assert target.get().to_dict() == {"v": 1}

        # 2. Concurrent refresh lease acquisition across threads on a single client
        repo_shared = EiV3Repository(prefix="testlb", db_override=db1)
        barrier_shared = threading.Barrier(6)

        def _try_shared(idx: int):
            barrier_shared.wait()
            return repo_shared.try_acquire_refresh_lease(
                "user:shared_scope",
                owner_id=f"worker_{idx}",
                ttl_sec=60.0,
                max_per_hour=12,
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            shared_results = list(pool.map(_try_shared, range(6)))

        winners = [r for r in shared_results if r[0] is True]
        losers = [r for r in shared_results if r[0] is False]
        assert len(winners) == 1
        assert len(losers) == 5
        assert all(reason == "lease_held" for _, reason in losers)

        # 3. Concurrent refresh lease acquisition across separate connections (simulating multi-worker processes)
        clients = [db1, db2] + [make_sqlite_client(db_path) for _ in range(2)]
        try:
            repos = [EiV3Repository(prefix="testlb", db_override=c) for c in clients]
            barrier_multi = threading.Barrier(len(repos))

            def _try_multi(idx: int):
                barrier_multi.wait()
                return repos[idx].try_acquire_refresh_lease(
                    "user:multi_proc_scope",
                    owner_id=f"proc_{idx}",
                    ttl_sec=60.0,
                    max_per_hour=12,
                )

            with ThreadPoolExecutor(max_workers=len(repos)) as pool:
                multi_results = list(pool.map(_try_multi, range(len(repos))))

            m_winners = [r for r in multi_results if r[0] is True]
            m_losers = [r for r in multi_results if r[0] is False]
            assert len(m_winners) == 1
            assert len(m_losers) == len(repos) - 1
            assert all(reason == "lease_held" for _, reason in m_losers)
        finally:
            for extra in clients[2:]:
                extra.close()
    finally:
        db1.close()
        db2.close()


def test_rollup_tables_schema_indexes_and_sql_helpers(tmp_path: Path):
    db_path = str(tmp_path / "rollups.db")
    db = make_sqlite_client(db_path)
    try:
        tables = {
            row[0]
            for row in db.execute_sql("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
        expected_tables = {
            "lb_docs",
            "lb_watch_qualified_days",
            "lb_watch_install_cohorts",
            "lb_watch_funnel_daily",
            "lb_playback_qos_daily",
            "lb_ei_quality_daily",
            "lb_notif_instances",
            "lb_ei_reaction_daily",
            "lb_rollup_meta",
        }
        assert expected_tables.issubset(tables)

        expected_columns = {
            "lb_watch_qualified_days": {
                "install_hash", "local_day", "first_install_day", "first_watch_day", "updated_at_ms",
            },
            "lb_watch_install_cohorts": {
                "install_hash", "install_day", "first_qualified_watch_day", "last_active_day",
                "last_qualified_watch_day", "app_version", "api_level", "updated_at_ms",
            },
            "lb_watch_funnel_daily": {
                "local_day", "entry_point", "stage", "policy_version", "experiment_id",
                "experiment_arm", "count",
            },
            "lb_playback_qos_daily": {
                "local_day", "metric_key", "dimension_key", "count", "sum_ms", "buckets_json",
            },
            "lb_ei_quality_daily": {
                "local_day", "strategy", "rail", "position_bucket", "impressions", "opens",
                "selected", "playback_starts", "first_frames", "meaningful_watches", "qualified_watches",
                "completions", "watchlist_adds", "dismissals", "likes", "dislikes", "repeat_exposures",
            },
            "lb_notif_instances": {
                "instance_id", "local_day", "category", "domain", "policy_version", "experiment_id",
                "experiment_arm", "evaluated", "eligible", "suppressed", "deferred", "scheduled",
                "posted", "opened", "actioned", "dismissed", "playback_started", "qualified_watch",
                "return_watch", "suppression_reason", "positive_action", "negative_action", "updated_at_ms",
            },
            "lb_ei_reaction_daily": {"local_day", "reaction_type", "count"},
            "lb_rollup_meta": {"meta_key", "meta_value", "updated_at_ms"},
        }
        for table, cols in expected_columns.items():
            actual_cols = {row[1] for row in db.execute_sql(f"PRAGMA table_info({table})")}
            assert actual_cols == cols, f"Column mismatch for {table}: {actual_cols} != {cols}"

        indexes = {
            row[0]
            for row in db.execute_sql("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        for expected_idx in (
            "idx_lb_docs_collection",
            "idx_lb_wqd_local_day",
            "idx_lb_wqd_first_install_day",
            "idx_lb_wqd_first_watch_day",
            "idx_lb_wic_install_day",
            "idx_lb_wic_first_qualified_watch_day",
            "idx_lb_notif_instances_day_category",
        ):
            assert expected_idx in indexes

        # SQL helpers: executemany_sql, sql_transaction commit/rollback, get_connection
        assert db.get_connection() is not None
        inserted = db.executemany_sql(
            "INSERT INTO lb_ei_reaction_daily(local_day, reaction_type, count) VALUES (?, ?, ?)",
            [("2026-12-20", "like", 3), ("2026-12-20", "dislike", 1)],
        )
        assert inserted == 2

        with pytest.raises(RuntimeError, match="rollback"):
            with db.sql_transaction() as conn:
                conn.execute(
                    "UPDATE lb_ei_reaction_daily SET count = 999 WHERE local_day = ? AND reaction_type = ?",
                    ("2026-12-20", "like"),
                )
                raise RuntimeError("rollback")

        rows = db.execute_sql(
            "SELECT reaction_type, count FROM lb_ei_reaction_daily WHERE local_day = ? ORDER BY reaction_type",
            ("2026-12-20",),
        )
        assert rows == [("dislike", 1), ("like", 3)]
    finally:
        db.close()

    # Re-opening verifies idempotent schema init
    db_reopen = make_sqlite_client(db_path)
    try:
        assert len(db_reopen.execute_sql("SELECT * FROM lb_ei_reaction_daily")) == 2
    finally:
        db_reopen.close()


def test_prune_expired_docs_and_hourly_throttle(tmp_path: Path):
    db = make_sqlite_client(tmp_path=tmp_path, filename="prune.db")
    try:
        assert db.get_last_pruned_at_ms() is None

        base_dt = datetime(2026, 12, 23, 6, 0, 0, tzinfo=timezone.utc)
        now_ms = int(base_dt.timestamp() * 1000)

        col = db.collection("events")
        col.document("exp_dt").set({"expireAt": base_dt - timedelta(seconds=1)})
        col.document("exp_iso").set({"expireAt": (base_dt - timedelta(minutes=5)).isoformat()})
        col.document("exp_ms").set({"expireAt": now_ms - 10})
        col.document("exp_sec").set({"expireAt": (now_ms // 1000) - 60})
        col.document("boundary_now").set({"expireAt": now_ms})
        col.document("active_dt").set({"expireAt": base_dt + timedelta(hours=2)})
        col.document("no_ttl").set({"kind": "permanent"})

        # Seed lb_notif_instances: 2 expired (>120d) and 1 active
        old_ms = now_ms - (125 * 86_400_000)
        old_day = (base_dt - timedelta(days=125)).strftime("%Y-%m-%d")
        fresh_day = base_dt.strftime("%Y-%m-%d")
        db.executemany_sql(
            "INSERT INTO lb_notif_instances("
            "instance_id, local_day, category, domain, policy_version, experiment_id, experiment_arm, updated_at_ms"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("n_old_ts", fresh_day, "cat", "movies_tv", "v1", "exp", "ctrl", old_ms),
                ("n_old_day", old_day, "cat", "movies_tv", "v1", "exp", "ctrl", now_ms),
                ("n_active", fresh_day, "cat", "movies_tv", "v1", "exp", "ctrl", now_ms),
            ],
        )

        first = db.prune_expired_docs(now_ms=now_ms)
        assert first["pruned"] is True
        assert first["skipped"] is False
        assert first["docs_deleted"] == 4
        assert first["notif_instances_deleted"] == 2
        assert db.get_last_pruned_at_ms() == now_ms

        remaining_docs = {snap.id for snap in col.stream()}
        assert remaining_docs == {"boundary_now", "active_dt", "no_ttl"}
        remaining_notifs = [row[0] for row in db.execute_sql("SELECT instance_id FROM lb_notif_instances")]
        assert remaining_notifs == ["n_active"]

        # Add a newly expired doc; call 30m later must be throttled
        col.document("exp_later").set({"expireAt": now_ms + 1_000})
        throttled = db.prune_expired_docs(now_ms=now_ms + 1_800_000)
        assert throttled["pruned"] is False
        assert throttled["skipped"] is True
        assert throttled["reason"] == "throttled"
        assert col.document("exp_later").get().exists is True
        assert db.get_last_pruned_at_ms() == now_ms

        # Force overrides throttle immediately (deletes both boundary_now and exp_later)
        forced = db.prune_expired_docs(now_ms=now_ms + 1_800_000, force=True)
        assert forced["pruned"] is True
        assert forced["docs_deleted"] == 2
        assert col.document("boundary_now").get().exists is False
        assert col.document("exp_later").get().exists is False
        assert db.get_last_pruned_at_ms() == now_ms + 1_800_000

        # After >1 hour without force, runs normally again
        col.document("exp_after_hour").set({"expireAt": now_ms + 1_800_000 + 100})
        later = db.prune_expired_docs(now_ms=now_ms + 1_800_000 + 3_600_001)
        assert later["pruned"] is True
        assert later["docs_deleted"] == 1
        assert col.document("exp_after_hour").get().exists is False
    finally:
        db.close()


def test_analytics_ingest_bypasses_firestore_quota_breaker_on_sqlite(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APP_CHECK", "false")

    now_ms = int(time.time() * 1000)
    repo = InMemoryAnalyticsRepository(clock_ms=lambda: now_ms)
    set_analytics_repository_for_testing(repo)
    client = make_test_client(api.app)
    payload = {
        "events": [
            {
                "eventId": "ev_quota_bypass_01",
                "eventType": "app_session_started",
                "installId": "inst_quota_01",
                "sessionId": "sess_quota_01",
                "versionCode": 234,
                "versionName": "1.0.98",
                "timestampMs": now_ms,
            }
        ]
    }

    # 1. SQLite backend bypasses Firestore quota breaker completely
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "sqlite")
    with patch("firestore_telemetry.get_firestore_quota_retry_after", return_value=120) as mock_breaker:
        resp_sqlite = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json=payload)
    assert resp_sqlite.status_code == 200
    assert resp_sqlite.json()["acceptedCount"] == 1
    mock_breaker.assert_not_called()

    # 2. Firestore backend still enforces quota breaker with 429 + Retry-After
    monkeypatch.setenv("LATERBOX_DATA_BACKEND", "firestore")
    with patch("firestore_telemetry.get_firestore_quota_retry_after", return_value=120) as mock_breaker:
        resp_fs = client.post("/analytics/v1/ingest", headers={"X-API-Key": "test-key"}, json=payload)
    assert resp_fs.status_code == 429
    assert resp_fs.headers.get("Retry-After") == "120"
    assert resp_fs.json()["detail"]["code"] == "firestore_quota_exceeded"
    mock_breaker.assert_called_once()
