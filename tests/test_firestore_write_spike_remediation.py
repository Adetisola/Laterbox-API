"""Regression tests for Firestore write-spike remediation across EI v3 and analytics."""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List

import pytest

from ei import v3_catalog
from ei.v3_models import CatalogRecordV3, ProviderPresenceV3
from ei.v3_repository import EiV3Repository
from analytics.repository import FirestoreAnalyticsRepository
import firestore_telemetry


def test_passive_catalog_index_disabled_by_default_on_vercel(monkeypatch):
    v3_catalog.reset_passive_index_cooldown_for_testing()
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", raising=False)
    monkeypatch.delenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", raising=False)

    called = {"count": 0}

    class _BoomRepo:
        def upsert_catalog_records(self, records):
            called["count"] += 1
            return len(records)

    monkeypatch.setattr(v3_catalog, "get_ei_v3_repository", lambda: _BoomRepo())
    payload = {"items": [{"subjectId": "123", "title": "Dune", "subjectType": 1}]}
    assert v3_catalog.index_upstream_payload_safely(payload) == 0
    assert called["count"] == 0

    # Explicit opt-in still works
    monkeypatch.setenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", "1")
    assert v3_catalog.index_upstream_payload_safely(payload) == 1
    assert called["count"] == 1


def test_upsert_catalog_records_ignores_volatile_last_verified_at_ms():
    repo = EiV3Repository()
    rec1 = CatalogRecordV3(
        canonicalId="can_1",
        mediaKey="moviebox:101",
        providerId="moviebox",
        titleId="101",
        title="Arrival",
        contentType="movie",
        releaseYear=2016,
        metadataVersion="v1",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="101",
                mediaKey="moviebox:101",
                metadataVersion="v1",
                lastVerifiedAtMs=1_000_000,
            )
        },
    )
    first_upserted = repo.upsert_catalog_records([rec1])
    assert first_upserted == 1

    # Re-ingest exact same record with a newer lastVerifiedAtMs -> MUST NOT re-upsert (0 writes)
    rec2 = rec1.model_copy(deep=True)
    rec2.providers["moviebox"].lastVerifiedAtMs = 9_999_999
    second_upserted = repo.upsert_catalog_records([rec2])
    assert second_upserted == 0


def test_record_provider_stream_outcome_throttles_unchanged_status_within_6h():
    repo = EiV3Repository()
    rec = CatalogRecordV3(
        canonicalId="can_2",
        mediaKey="moviebox:202",
        providerId="moviebox",
        titleId="202",
        title="Interstellar",
        contentType="movie",
        releaseYear=2014,
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="202",
                mediaKey="moviebox:202",
                streamStatus="UNKNOWN",
            )
        },
    )
    repo.upsert_catalog_records([rec])

    updated1 = repo.record_provider_stream_outcome("moviebox", "202", playable=True)
    assert updated1 is not None
    v1 = updated1.providers["moviebox"].availabilityVersion

    # Repeating identical PLAYABLE outcome immediately must be a no-op (availabilityVersion unchanged)
    updated2 = repo.record_provider_stream_outcome("moviebox", "202", playable=True)
    assert updated2 is not None
    assert updated2.providers["moviebox"].availabilityVersion == v1


def test_enforcement_flush_coalesces_and_respects_quota_breaker(monkeypatch):
    writes: List[Dict[str, Any]] = []

    class _FakeDoc:
        def set(self, payload, merge=True, timeout=None):
            writes.append(payload)

    class _FakeCol:
        def document(self, doc_id):
            return _FakeDoc()

    class _FakeDb:
        def collection(self, name):
            return _FakeCol()

    repo = FirestoreAnalyticsRepository()
    monkeypatch.setattr(repo, "_db", lambda: _FakeDb())
    monkeypatch.setenv("LATERBOX_ENFORCEMENT_FLUSH_INTERVAL_SEC", "60")

    # Queue 10 checks -> background thread sleeps 60s, then direct flush coalesces all 10 into 1 write
    now_ms = int(time.time() * 1000)
    with repo._enforcement_lock:
        repo._enforcement_flush_inflight = True  # suppress background thread in unit test
    for _ in range(10):
        repo.record_version_enforcement_check("supported", now_ms=now_ms, client_kind="android")
    repo.flush_version_enforcement_checks(delay_sec=0.0)
    assert len(writes) == 1

    # When quota breaker is open, flush must short-circuit with 0 Firestore writes
    firestore_telemetry.trip_firestore_quota_breaker(cooldown_sec=30.0, repository="analytics", collection="test")
    with repo._enforcement_lock:
        repo._enforcement_flush_inflight = True
    repo.record_version_enforcement_check("web_exempt", now_ms=now_ms, client_kind="web")
    repo.flush_version_enforcement_checks(delay_sec=0.0)
    assert len(writes) == 1
    # Reset breaker for subsequent tests
    with firestore_telemetry._lock:
        firestore_telemetry._quota_breaker_until = 0.0


def test_passive_catalog_index_is_opt_in_even_without_vercel_env(monkeypatch):
    v3_catalog.reset_passive_index_cooldown_for_testing()
    for k in ("VERCEL", "VERCEL_ENV", "VERCEL_URL", "LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", "LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX"):
        monkeypatch.delenv(k, raising=False)
    calls = {"n": 0}

    class _Repo:
        def upsert_catalog_records(self, records):
            calls["n"] += 1
            return len(records)

    monkeypatch.setattr(v3_catalog, "get_ei_v3_repository", lambda: _Repo())
    # No traversal should happen when disabled.
    monkeypatch.setattr(v3_catalog, "extract_catalog_records_from_payload", lambda *a, **k: (_ for _ in ()).throw(AssertionError("traversed")))
    assert v3_catalog.index_upstream_payload_safely({"items": []}) == 0
    assert calls["n"] == 0


def test_hard_disable_overrides_opt_in(monkeypatch):
    v3_catalog.reset_passive_index_cooldown_for_testing()
    monkeypatch.setenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", "1")
    monkeypatch.setenv("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", "1")
    assert v3_catalog.index_upstream_payload_safely({"items": [{"subjectId": "1", "title": "X", "subjectType": 1}]}) == 0


def test_firestore_enforcement_telemetry_spawns_no_thread_on_serverless(monkeypatch):
    import threading
    monkeypatch.setenv("VERCEL_ENV", "production")
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("LATERBOX_ENABLE_ENFORCEMENT_TELEMETRY", raising=False)
    repo = FirestoreAnalyticsRepository.__new__(FirestoreAnalyticsRepository)
    before = threading.active_count()
    repo.record_version_enforcement_check("supported")
    assert threading.active_count() == before


def test_serverless_default_runs_no_indexing_work(monkeypatch):
    v3_catalog.reset_passive_index_cooldown_for_testing()
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", raising=False)
    monkeypatch.delenv("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", raising=False)

    def _boom(*a, **k):
        raise AssertionError("work performed while disabled")

    monkeypatch.setattr(v3_catalog, "extract_catalog_records_from_payload", _boom)
    monkeypatch.setattr(v3_catalog.hashlib, "sha256", _boom)
    assert v3_catalog.index_upstream_payload_safely({"items": [{"subjectId": "1", "title": "X"}]}) == 0


def test_non_serverless_default_is_also_opt_in(monkeypatch):
    v3_catalog.reset_passive_index_cooldown_for_testing()
    for k in ("VERCEL", "VERCEL_ENV", "VERCEL_URL", "LATERBOX_ENABLE_PASSIVE_CATALOG_INDEX", "LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(v3_catalog, "extract_catalog_records_from_payload", lambda *a, **k: (_ for _ in ()).throw(AssertionError("traversed")))
    assert v3_catalog.index_upstream_payload_safely({"items": []}) == 0


def test_enforcement_telemetry_opt_in_still_spawns_on_serverless(monkeypatch):
    import threading
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("LATERBOX_ENABLE_ENFORCEMENT_TELEMETRY", "1")
    monkeypatch.setenv("LATERBOX_ENFORCEMENT_FLUSH_INTERVAL_SEC", "0")
    repo = FirestoreAnalyticsRepository.__new__(FirestoreAnalyticsRepository)
    repo._enforcement_lock = threading.Lock()
    repo._pending_enforcement = {}
    repo._enforcement_flush_inflight = False
    repo.flush_version_enforcement_checks = lambda delay_sec=0.0: None
    repo.record_version_enforcement_check("supported")
    assert sum(repo._pending_enforcement.values()) == 1
