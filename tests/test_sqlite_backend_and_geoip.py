"""Regression tests for SQLite WAL drop-in Firestore backend and offline EC2 GeoIP."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from analytics.geo import (
    GEO_LOCATION_SOURCE_MMDB,
    UNMAPPED_GEO,
    extract_trusted_geo_context,
    normalize_nigeria_state_code,
    reset_geoip_reader_for_testing,
)
from analytics.models import AnalyticsEventInput
from analytics.repository import FirestoreAnalyticsRepository
from notifications_intel.models import NotificationEventInput
from notifications_intel.repository import FirestoreNotificationsRepository
from status_monitoring.repository import FirestoreStatusRepository
from storage.sqlite_firestore import (
    _GoogleAlreadyExists,
    reset_sqlite_firestore_clients_for_testing,
)
from tests.test_support import make_sqlite_client
from traffic.store import TrafficStore


class _FakeIncrement:
    def __init__(self, value):
        self.value = value


_FakeIncrement.__name__ = "Increment"


def test_sqlite_firestore_client_crud_transforms_subcollections_and_batch(tmp_path: Path):
    db = make_sqlite_client(tmp_path=tmp_path, filename="test.db")
    try:
        ref = db.collection("items").document("doc1")
        assert ref.get().exists is False

        # create & AlreadyExists
        ref.create({"count": 5, "nested": {"a": 1}, "ts": datetime(2026, 12, 21, 4, 0, tzinfo=timezone.utc)})
        snap = ref.get()
        assert snap.exists is True
        data = snap.to_dict()
        assert data["count"] == 5
        assert isinstance(data["ts"], datetime)

        with pytest.raises(_GoogleAlreadyExists):
            ref.create({"count": 99})

        # set merge with Increment preserves literal dotted keys; update() expands dotted paths
        ref.set({"count": _FakeIncrement(3), "literal.key": 2}, merge=True)
        merged = ref.get().to_dict()
        assert merged["count"] == 8
        assert merged["literal.key"] == 2
        assert merged["nested"] == {"a": 1}
        ref.update({"nested.b": 2})
        updated = ref.get().to_dict()
        assert updated["nested"] == {"a": 1, "b": 2}

        # subcollection + query where/order_by/limit
        sub = ref.collection("events")
        sub.document("e1").set({"score": 10, "kind": "a"})
        sub.document("e2").set({"score": 30, "kind": "a"})
        sub.document("e3").set({"score": 20, "kind": "b"})

        res = list(sub.where("kind", "==", "a").order_by("score", direction="DESCENDING").limit(1).stream())
        assert len(res) == 1
        assert res[0].id == "e2"
        assert res[0].to_dict()["score"] == 30

        # atomic batch commit + get_all
        batch = db.batch()
        batch.set(db.collection("items").document("doc2"), {"count": 1})
        batch.set(db.collection("items").document("doc3"), {"count": 2})
        batch.commit()
        snaps = db.get_all([db.collection("items").document("doc2"), db.collection("items").document("missing")])
        assert snaps[0].exists is True and snaps[0].to_dict()["count"] == 1
        assert snaps[1].exists is False
    finally:
        db.close()


def test_analytics_and_notifications_and_status_run_end_to_end_on_sqlite(tmp_path: Path):
    db_path = str(tmp_path / "laterbox-prod.db")
    reset_sqlite_firestore_clients_for_testing()
    with patch.dict(os.environ, {"LATERBOX_DATA_BACKEND": "sqlite", "LATERBOX_SQLITE_DB_PATH": db_path}):
        try:
            # 1. Analytics ingest + overview + installs history
            a_repo = FirestoreAnalyticsRepository(prefix="laterbox")
            now_ms = int(time.time() * 1000)
            ev = AnalyticsEventInput(
                eventId="sq_ev_001",
                eventType="app_session_started",
                installId="sq_inst_001",
                sessionId="sq_sess_001",
                screenId="movies",
                timestampMs=now_ms,
                versionName="1.0.98",
                versionCode=234,
            )
            ev2 = AnalyticsEventInput(
                eventId="sq_ev_002",
                eventType="screen_viewed",
                installId="sq_inst_001",
                sessionId="sq_sess_001",
                screenId="movies",
                timestampMs=now_ms + 100,
                versionName="1.0.98",
                versionCode=234,
            )
            res = a_repo.ingest_events([ev, ev2], now_ms=now_ms)
            assert res["acceptedCount"] == 2
            ov = a_repo.get_overview("4d")
            assert ov["kpis"]["knownInstalls"] >= 1
            assert ov["kpis"]["totalScreenViews"] >= 1

            # 2. Notifications ingest + overview
            n_repo = FirestoreNotificationsRepository(prefix="laterbox")
            nev = NotificationEventInput(
                eventId="sq_nev_001",
                installId="sq_inst_001",
                versionCode=234,
                domain="movies_tv",
                category="movies_watchlist_nudge",
                tier=3,
                outcome="posted",
                timestampMs=now_ms,
            )
            nres = n_repo.ingest_events([nev], now_ms=now_ms)
            assert nres["acceptedCount"] == 1
            nov = n_repo.get_overview("7d")
            assert nov["totals"]["posted"] >= 1

            # 3. System Status meta write/read
            s_repo = FirestoreStatusRepository(prefix="laterbox")
            s_repo.set_alerted_outage_ids(["core_api"])
            assert "core_api" in s_repo.get_alerted_outage_ids()
        finally:
            reset_sqlite_firestore_clients_for_testing()


def test_traffic_store_reads_sibling_staging_sqlite_without_firestore(tmp_path: Path):
    now_ms = int(time.time() * 1000)
    stg_db = str(tmp_path / "traffic-staging.db")
    prod_db = str(tmp_path / "traffic-production.db")

    with patch.dict(os.environ, {"LATERBOX_DATA_BACKEND": "sqlite"}):
        stg_store = TrafficStore(environment="staging", db_path=stg_db, enable_background_thread=False)
        stg_store.record_request(method="GET", path="/movies", status_code=200, latency_ms=42.0, timestamp_ms=now_ms)
        stg_store.flush_local()

        prod_store = TrafficStore(environment="production", db_path=prod_db, enable_background_thread=False)
        assert prod_store._use_firestore() is False
        ov = prod_store.get_overview(range_key="24h", environment="staging", now_ms=now_ms + 1000)
        assert ov["storageMode"] == "sqlite_local"
        assert ov["isStale"] is False
        assert ov["dataAvailable"] is True
        assert ov["summary"]["totalRequests"] == 1


def test_traffic_store_reads_isolated_sibling_dir_env(tmp_path: Path):
    now_ms = int(time.time() * 1000)
    prod_dir = tmp_path / "prod"
    staging_dir = tmp_path / "staging"
    prod_dir.mkdir()
    staging_dir.mkdir()
    stg_db = str(staging_dir / "traffic-staging.db")
    prod_db = str(prod_dir / "traffic-production.db")

    with patch.dict(
        os.environ,
        {
            "LATERBOX_DATA_BACKEND": "sqlite",
            "LATERBOX_TRAFFIC_SIBLING_DIR": str(staging_dir),
        },
    ):
        stg_store = TrafficStore(environment="staging", db_path=stg_db, enable_background_thread=False)
        stg_store.record_request(method="GET", path="/movies", status_code=200, latency_ms=28.0, timestamp_ms=now_ms)
        stg_store.flush_local()

        prod_store = TrafficStore(environment="production", db_path=prod_db, enable_background_thread=False)
        assert prod_store._use_firestore() is False
        ov = prod_store.get_overview(range_key="24h", environment="staging", now_ms=now_ms + 1000)
        assert ov["storageMode"] == "sqlite_local"
        assert ov["isStale"] is False
        assert ov["dataAvailable"] is True
        assert ov["summary"]["totalRequests"] == 1


def test_offline_geoip_nigeria_state_normalization_and_mmdb_lookup():
    assert normalize_nigeria_state_code("Lagos") == "NG-LA"
    assert normalize_nigeria_state_code("Lagos State") == "NG-LA"
    assert normalize_nigeria_state_code("Federal Capital Territory") == "NG-FC"
    assert normalize_nigeria_state_code("Abuja") == "NG-FC"
    assert normalize_nigeria_state_code("Nassarawa") == "NG-NA"
    assert normalize_nigeria_state_code("NG-OY") == "NG-OY"

    class _FakeReader:
        def get(self, ip: str):
            if ip == "102.89.45.10":
                return {"country": {"iso_code": "NG"}, "subdivisions": [{"names": {"en": "Lagos"}}]}
            if ip == "8.8.8.8":
                return {"country": {"iso_code": "US"}, "subdivisions": [{"names": {"en": "California"}}]}
            return None

    reset_geoip_reader_for_testing()
    with patch("analytics.geo._get_mmdb_reader", return_value=_FakeReader()):
        ng = extract_trusted_geo_context({"x-forwarded-for": "102.89.45.10, 10.0.0.1"})
        assert ng.kind == "ng_state"
        assert ng.state_code == "NG-LA"
        assert ng.source == GEO_LOCATION_SOURCE_MMDB

        us = extract_trusted_geo_context({"x-forwarded-for": "8.8.8.8"})
        assert us.kind == "outside_ng"
        assert us.source == GEO_LOCATION_SOURCE_MMDB

        priv = extract_trusted_geo_context({"x-forwarded-for": "127.0.0.1"})
        assert priv == UNMAPPED_GEO
