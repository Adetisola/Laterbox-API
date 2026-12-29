"""Regression tests for audit fixes across admin resilience, cache races, and EI origin preference."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from fastapi.testclient import TestClient

import api
import firestore_telemetry
import metadata_enrichment
from config import auth as config_auth
from config.models import AdminPrincipal
from ei import v3_regional, v3_repository
from ei.repository import EiPersistenceError
from ei.v3_models import CatalogIngestionStatusV3
from ei.v3_repository import EiV3Repository, reset_ei_v3_repository_for_testing
from status_monitoring.repository import (
    FirestoreStatusRepository,
    set_status_repository_for_testing,
)


def _fake_admin() -> AdminPrincipal:
    return AdminPrincipal(uid="admin-audit", email="admin@laterbox.xyz")


def test_admin_catalog_status_degrades_gracefully_under_quota_breaker_and_caches_sync_state(
    monkeypatch,
) -> None:
    """GET /ei/v3/admin/catalog/status must not return 429 when quota breaker is open and must not double-read sync_state."""
    read_calls = {"sync_state": 0}

    class _FakeSnap:
        exists = True

        def to_dict(self) -> Dict[str, Any]:
            return CatalogIngestionStatusV3(
                status="IDLE",
                pagesProcessedTotal=7,
                enrichedCompletedCount=42,
                embeddedCount=40,
            ).model_dump(mode="json")

    class _FakeDocRef:
        def get(self):
            read_calls["sync_state"] += 1
            return _FakeSnap()

    class _FakeCol:
        def document(self, doc_id: str):
            if doc_id == "sync_state":
                return _FakeDocRef()
            raise AssertionError(f"Unexpected doc {doc_id}")

        def stream(self):
            return []

    class _FakeDb:
        def collection(self, name: str):
            return _FakeCol()

    repo = EiV3Repository()
    monkeypatch.setattr(repo, "_require_db", lambda: _FakeDb())
    load_manifests = MagicMock(return_value={})
    monkeypatch.setattr(repo, "_load_catalog_manifests_only", load_manifests)
    reset_ei_v3_repository_for_testing(repo)
    api.app.dependency_overrides[config_auth.require_admin_auth] = _fake_admin
    monkeypatch.setattr("storage.sqlite_firestore.is_sqlite_backend_enabled", lambda: False)
    firestore_telemetry.reset_firestore_quota_breaker()

    try:
        client = TestClient(api.app)
        # First call reads sync_state once (not twice via get_catalog_index_stats).
        res1 = client.get("/ei/v3/admin/catalog/status")
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["status"]["pagesProcessedTotal"] == 7
        assert body1["indexStats"]["enrichedRecords"] == 42
        assert read_calls["sync_state"] == 1

        # Second call within TTL hits the in-memory sync_state cache (0 additional reads).
        res2 = client.get("/ei/v3/admin/catalog/status")
        assert res2.status_code == 200
        assert read_calls["sync_state"] == 1

        # Even with Firestore quota breaker open and cache expired, endpoint returns 200 degraded instead of 429.
        repo._catalog_sync_status_exp = 0.0
        firestore_telemetry.trip_firestore_quota_breaker(repository="ei_v3", collection="ei_v3")
        res3 = client.get("/ei/v3/admin/catalog/status")
        assert res3.status_code == 200
        body3 = res3.json()
        assert body3["status"]["pagesProcessedTotal"] == 7
        assert body3["degraded"] is True
        assert body3["quotaThrottled"] is True
        assert body3["retryAfterSeconds"] > 0
        assert read_calls["sync_state"] == 1
        assert load_manifests.call_count == 2
    finally:
        firestore_telemetry.reset_firestore_quota_breaker()
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        reset_ei_v3_repository_for_testing(None)


def test_status_overview_serves_stale_cache_on_quota_or_store_failure_and_429_when_cold(
    monkeypatch,
) -> None:
    """FirestoreStatusRepository serves stale cached overview on transient/quota errors and route returns 429 when cold."""

    class _ResourceExhausted(Exception):
        pass

    fail_mode = {"mode": None}
    day_reads = []

    class _FakeSnap:
        def __init__(self, payload: Dict[str, Any] | None):
            self.exists = payload is not None
            self._payload = payload or {}

        def to_dict(self) -> Dict[str, Any]:
            return dict(self._payload)

    class _FakeDoc:
        def __init__(self, payload: Dict[str, Any] | None):
            self._payload = payload

        def get(self, timeout=None):
            if fail_mode["mode"] == "quota":
                raise _ResourceExhausted("429 Quota exceeded")
            if fail_mode["mode"] == "timeout":
                raise RuntimeError("deadline exceeded")
            return _FakeSnap(self._payload)

    class _FakeCol:
        def document(self, doc_id: str):
            if doc_id == "latest":
                return _FakeDoc({"incidents": [], "lastRefreshAtMs": int(time.time() * 1000)})
            return _FakeDoc(None)

    class _FakeDb:
        def collection(self, name: str):
            return _FakeCol()

        def get_all(self, refs, timeout=None):
            day_reads.append(len(refs))
            if fail_mode["mode"] == "quota":
                raise _ResourceExhausted("429 Quota exceeded")
            if fail_mode["mode"] == "timeout":
                raise RuntimeError("deadline exceeded")
            return [_FakeSnap(None) for _ in refs]

    repo = FirestoreStatusRepository(prefix="test", db_override=_FakeDb())
    set_status_repository_for_testing(repo)
    api.app.dependency_overrides[config_auth.require_admin_auth] = _fake_admin
    monkeypatch.setattr("storage.sqlite_firestore.is_sqlite_backend_enabled", lambda: False)
    firestore_telemetry.reset_firestore_quota_breaker()

    try:
        client = TestClient(api.app)
        # Warm cache
        res_ok = client.get("/config/v1/admin/status/overview?range=24h")
        assert res_ok.status_code == 200
        assert res_ok.json().get("degraded") is not True

        # Expire 30s fresh cache and simulate Firestore timeout -> serves stale 200 instead of 503
        repo._cached_overview.clear()
        repo._cached_meta = None
        repo._cached_meta_exp = 0.0
        fail_mode["mode"] = "timeout"
        res_stale = client.get("/config/v1/admin/status/overview?range=24h")
        assert res_stale.status_code == 200
        assert res_stale.json()["isStale"] is True
        assert res_stale.json()["degraded"] is True

        # Cold cache + quota exhaustion -> trips breaker and returns 429 with Retry-After instead of 503
        repo._cached_overview.clear()
        repo._stale_overview.clear()
        fail_mode["mode"] = "quota"
        res_quota = client.get("/config/v1/admin/status/overview?range=24h")
        assert res_quota.status_code == 429
        assert "retry-after" in {k.lower() for k in res_quota.headers.keys()}
        assert res_quota.json()["detail"]["code"] == "firestore_quota_exceeded"
        before_retry = list(day_reads)
        fail_mode["mode"] = None
        assert client.get("/config/v1/admin/status/overview?range=24h").status_code == 429
        assert day_reads == before_retry
    finally:
        firestore_telemetry.reset_firestore_quota_breaker()
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)
        set_status_repository_for_testing(None)


def test_cache_warmer_does_not_poison_full_detail_cache_when_tmdb_configured(monkeypatch) -> None:
    """Warmer must not store un-enriched movie details in (sid, False) when TMDB_API_KEY is configured."""
    monkeypatch.setenv("LATERBOX_WARMER_TRENDING_COUNT", "1")
    monkeypatch.setenv("LATERBOX_WARMER_ITEM_PACE_SEC", "0")
    monkeypatch.setenv("TMDB_API_KEY", "test-tmdb-key")

    eng = api.MovieBoxEngine()
    sample_home = {
        "code": 0,
        "data": {
            "operatingList": [
                {
                    "type": "SUBJECTS_MOVIE",
                    "title": "Trending",
                    "subjects": [{"subjectId": "9001", "subjectType": 1, "title": "Unenriched Movie"}],
                }
            ]
        },
    }

    class _FakeResp:
        status_code = 200
        headers: Dict[str, str] = {}

        def json(self) -> Dict[str, Any]:
            return sample_home

    def _fake_get_details(sid: str) -> Dict[str, Any]:
        doc = {"subject_id": sid, "title": "Unenriched Movie", "subject_type": 1, "duration": 0}
        with eng._meta_cache_lock:
            eng._detail_cache[sid] = (time.monotonic() + 300.0, doc)
        return doc

    monkeypatch.setattr(eng, "_v4_visitor_login", lambda **kw: "tok")
    monkeypatch.setattr(eng, "bootstrap_token", lambda **kw: "web")
    monkeypatch.setattr(eng, "_http_get", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(eng, "get_details", _fake_get_details)
    monkeypatch.setattr(metadata_enrichment, "get_cached_movie_runtime_minutes", lambda **kw: (False, None))
    monkeypatch.setattr(metadata_enrichment, "resolve_movie_runtime_minutes", lambda **kw: 118)
    monkeypatch.setattr(api.ei_v3_catalog, "index_upstream_payload_safely", lambda payload: None)

    with api._HOME_CACHE_LOCK:
        api._HOME_FILTERED_CACHE.clear()
    with api._DETAIL_ENCODED_LOCK:
        api._DETAIL_ENCODED_CACHE.clear()

    stop_ev = threading.Event()
    assert api._run_cache_warmer_cycle(eng, stop_ev) is None

    with api._DETAIL_ENCODED_LOCK:
        assert ("9001", False) not in api._DETAIL_ENCODED_CACHE


def test_get_detail_does_not_poison_encoded_cache_when_runtime_callback_finishes_mid_request(
    monkeypatch,
) -> None:
    """If _on_runtime_done bumps _detail_cache before foreground encoding, foreground must adopt enriched payload."""
    eng = api.MovieBoxEngine()
    monkeypatch.setattr(api, "_get_engine", lambda: eng)
    monkeypatch.setattr(api.ei_v3_catalog, "index_upstream_payload_safely", lambda payload: None)
    monkeypatch.setenv("TMDB_API_KEY", "test-tmdb-key")
    monkeypatch.setattr(metadata_enrichment, "get_cached_movie_runtime_minutes", lambda **kw: (False, None))

    # Simulate an instant executor whose callback completes before submit() even returns.
    class _SyncExecutor:
        def submit(self, fn, *args, **kwargs):
            fut: Future = Future()
            fut.set_result(fn(*args, **kwargs))
            return fut

    eng._shared_executor = _SyncExecutor()  # type: ignore[assignment]

    # Patch default resolver identity to exercise the fire-and-forget production branch.
    def _instant_rt(**kw):
        return 124

    monkeypatch.setattr(metadata_enrichment, "resolve_movie_runtime_minutes", _instant_rt)
    monkeypatch.setattr(metadata_enrichment, "_DEFAULT_RESOLVE_MOVIE_RUNTIME_MINUTES", _instant_rt)

    def _fake_get_details(sid: str) -> Dict[str, Any]:
        doc = {"subject_id": sid, "title": "Race Movie", "subject_type": 1, "duration": 0}
        with eng._meta_cache_lock:
            eng._detail_cache[sid] = (time.monotonic() + 300.0, doc)
        return dict(doc)

    monkeypatch.setattr(eng, "get_details", _fake_get_details)
    with api._DETAIL_ENCODED_LOCK:
        api._DETAIL_ENCODED_CACHE.clear()

    api.app.dependency_overrides[api.security.require_api_auth] = lambda: None
    try:
        client = TestClient(api.app)
        res1 = client.get("/detail/7771")
        assert res1.status_code == 200
        assert res1.json()["runtime_minutes"] == 124
        assert res1.json()["duration"] == 124 * 60

        # Subsequent fast-path hit must also return the enriched runtime, never un-enriched bytes.
        res2 = client.get("/detail/7771")
        assert res2.status_code == 200
        assert res2.json()["runtime_minutes"] == 124
    finally:
        api.app.dependency_overrides.pop(api.security.require_api_auth, None)


@pytest.mark.parametrize("has_survivor", [False, True])
def test_async_revalidation_does_not_evict_newer_stream_entry_and_cleans_markers_on_rejection(
    monkeypatch, has_survivor,
) -> None:
    """Late _on_details_revalidate must ignore superseded entries and evict marker/stream_id caches on rejection."""
    # Case 1: Rejection evicts _stream_cache, _marker_cache, and _stream_id_cache for the same stored_exp.
    eng1 = api.MovieBoxEngine()
    release1 = threading.Event()
    done1 = threading.Event()

    def _slow_mismatch_details(sid: str) -> Dict[str, Any]:
        release1.wait(timeout=2.0)
        try:
            return {"id": sid, "title": "Actual Expected Film", "duration_sec": 7200}
        finally:
            done1.set()

    def _fast_v4_mismatch(method: str, path: str, **kw):
        if "play-info" in path:
            return {
                "code": 0,
                "data": {
                    "streams": [
                        {
                            "id": "bad-stream-id-1",
                            "url": "https://bcdn.hakunaymatata.com/completely_different_movie_720.mp4",
                            "resolutions": "720",
                            "format": "MP4",
                            "title": "Completely Unrelated Cartoon",
                            "duration": 1200,
                        }
                    ] + ([{
                        "id": "safe-stream-id-1",
                        "url": "https://bcdn.hakunaymatata.com/expected_film_480.mp4",
                        "resolutions": "480",
                        "format": "MP4",
                        "title": "Actual Expected Film",
                        "duration": 7200,
                    }] if has_survivor else []),
                    "headEnd": 42,
                },
            }
        return {"code": 0, "data": {"list": []}}

    monkeypatch.setattr(eng1, "get_details", _slow_mismatch_details)
    monkeypatch.setattr(eng1, "_v4_api_request", _fast_v4_mismatch)

    res1 = eng1._get_streams_uncached("8801", season=0, episode=0, detail_path="", use_cache=False)
    assert len(res1) == (2 if has_survivor else 1)
    key1 = ("8801", 0, 0)
    with eng1._stream_cache_lock:
        assert key1 in eng1._stream_cache
        assert key1 in eng1._marker_cache
        assert key1 in eng1._stream_id_cache

    eng1._subtitle_cache[(*key1, "")] = (time.monotonic() + 300, [{"language": "Old"}])
    release1.set()
    assert done1.wait(timeout=2.0)
    # Give done_callback a moment to run
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        with eng1._stream_cache_lock:
            if key1 not in eng1._marker_cache:
                break
        time.sleep(0.01)

    with eng1._stream_cache_lock:
        assert key1 not in eng1._marker_cache
        assert (*key1, "") not in eng1._subtitle_cache
        if has_survivor:
            assert [item["id"] for item in eng1._stream_cache[key1][1]] == ["safe-stream-id-1"]
            assert eng1._stream_id_cache[key1][1] == "safe-stream-id-1"
        else:
            assert key1 not in eng1._stream_cache
            assert key1 not in eng1._stream_id_cache

    # Case 2: Superseded _stream_cache entry must NOT be clobbered or evicted by late callback.
    eng2 = api.MovieBoxEngine()
    release2 = threading.Event()
    done2 = threading.Event()

    def _slow_mismatch_details2(sid: str) -> Dict[str, Any]:
        release2.wait(timeout=2.0)
        try:
            return {"id": sid, "title": "Actual Expected Film 2", "duration_sec": 7200}
        finally:
            done2.set()

    monkeypatch.setattr(eng2, "get_details", _slow_mismatch_details2)
    monkeypatch.setattr(eng2, "_v4_api_request", _fast_v4_mismatch)

    eng2._get_streams_uncached("8802", season=0, episode=0, detail_path="", use_cache=False)
    key2 = ("8802", 0, 0)
    newer_item = {"url": "https://cdn.example.com/fresh_1080p.mp4", "quality_value": 1080}
    newer_exp = time.monotonic() + 900.0
    with eng2._stream_cache_lock:
        eng2._stream_cache[key2] = (newer_exp, [newer_item])
        eng2._marker_cache[key2] = (newer_exp, {"intro_end": 99})
        eng2._stream_id_cache[key2] = (newer_exp, "fresh-stream-id")

    release2.set()
    assert done2.wait(timeout=2.0)
    time.sleep(0.05)

    with eng2._stream_cache_lock:
        assert eng2._stream_cache[key2][0] == newer_exp
        assert eng2._stream_cache[key2][1][0]["url"] == "https://cdn.example.com/fresh_1080p.mp4"
        assert eng2._stream_id_cache[key2][1] == "fresh-stream-id"


def test_recommendation_origin_preference_ignores_three_letter_iso_title_substrings() -> None:
    """Common title words matching 3-letter ISO-639-2 codes (chi, ben, dan, pan) must not disable origin caps."""
    prefers = v3_regional.recommendation_origin_preference(
        None,
        queries=["Shang-Chi", "Ben 10", "Dan Da Dan", "Peter Pan"],
    )
    assert prefers("zh", ["CN"], ["CHINESE_CINEMA"]) is False
    assert prefers("bn", ["BD"], []) is False
    assert prefers("da", ["DK"], []) is False
    assert prefers("pa", ["IN"], []) is False

    # Explicit full language names and c-drama still activate preference.
    prefers_zh = v3_regional.recommendation_origin_preference(None, queries=["Chinese action movies"])
    assert prefers_zh("zh", ["CN"], ["CHINESE_CINEMA"]) is True

    prefers_cdrama = v3_regional.recommendation_origin_preference(None, queries=["best c-drama 2026"])
    assert prefers_cdrama("zh", ["CN"], ["CHINESE_CINEMA"]) is True


def test_persisted_catalog_lease_does_not_write_after_transaction_failure(monkeypatch):
    db = MagicMock()
    db.transaction.side_effect = RuntimeError("quota exceeded")
    repo = EiV3Repository()
    monkeypatch.setattr(repo, "_require_db", lambda: db)
    monkeypatch.setattr(v3_repository, "_get_fb_firestore", lambda: MagicMock())
    stale_read = MagicMock(return_value=CatalogIngestionStatusV3(lockOwner="ours"))
    monkeypatch.setattr(repo, "get_catalog_sync_state", stale_read)

    with pytest.raises(EiPersistenceError, match="transaction failed"):
        repo.try_acquire_catalog_sync_lock("ours")
    with pytest.raises(EiPersistenceError, match="transaction failed"):
        repo.release_catalog_sync_lock("ours")
    with pytest.raises(EiPersistenceError, match="transaction failed"):
        repo.save_catalog_sync_state(CatalogIngestionStatusV3(lockOwner="ours"))
    stale_read.assert_not_called()
    db.collection().document().set.assert_not_called()


def test_cold_admin_storage_init_failures_preserve_503(monkeypatch):
    monkeypatch.setattr("storage.sqlite_firestore.is_sqlite_backend_enabled", lambda: False)
    monkeypatch.setattr(v3_repository, "_requires_persistent_storage", lambda: True)
    monkeypatch.setattr("status_monitoring.repository.get_status_firestore_client", lambda: None)
    repo = EiV3Repository()
    monkeypatch.setattr(repo, "_get_db", lambda: None)
    reset_ei_v3_repository_for_testing(repo)
    set_status_repository_for_testing(FirestoreStatusRepository(prefix="test"))
    api.app.dependency_overrides[config_auth.require_admin_auth] = _fake_admin
    firestore_telemetry.trip_firestore_quota_breaker(repository="ei_v3", collection="ei_v3")
    try:
        client = TestClient(api.app)
        assert client.get("/ei/v3/admin/catalog/status").status_code == 503
        assert client.get("/config/v1/admin/status/overview").status_code == 503
    finally:
        firestore_telemetry.reset_firestore_quota_breaker()
        reset_ei_v3_repository_for_testing(None)
        set_status_repository_for_testing(None)
        api.app.dependency_overrides.pop(config_auth.require_admin_auth, None)


@pytest.mark.parametrize("warmer", [False, True])
def test_detail_encoder_cannot_publish_older_document_under_new_snapshot(monkeypatch, warmer):
    eng = api.MovieBoxEngine()
    sid = "7789"
    expires = time.monotonic() + 300
    old = {"subject_id": sid, "title": "Old title", "subject_type": 1, "duration": 0}
    new = {**old, "title": "Corrected title", "duration": 7800}
    eng._detail_cache[sid] = (expires, old)
    monkeypatch.setattr(api, "_get_engine", lambda: eng)
    monkeypatch.setattr(api.ei_v3_catalog, "index_upstream_payload_safely", lambda _: None)
    monkeypatch.setattr(metadata_enrichment, "get_cached_movie_runtime_minutes", lambda **_: (True, 110))
    real_encode = api._preencode_json_bytes

    def replace_before_encoding(payload):
        if payload.get("subject_id") == sid and payload.get("title") == old["title"]:
            eng._detail_cache[sid] = (expires, new)
        return real_encode(payload)

    monkeypatch.setattr(api, "_preencode_json_bytes", replace_before_encoding)
    if warmer:
        class HomeResponse:
            status_code = 200
            headers = {}

            def json(self):
                return {"code": 0, "data": {"operatingList": []}}

        monkeypatch.setattr(api, "_extract_trending_subject_ids_from_home", lambda *_: [sid])
        monkeypatch.setattr(eng, "_v4_visitor_login", lambda **_: "tok")
        monkeypatch.setattr(eng, "bootstrap_token", lambda **_: "web")
        monkeypatch.setattr(eng, "_http_get", lambda *_, **__: HomeResponse())

    api.app.dependency_overrides[api.security.require_api_auth] = lambda: None
    try:
        client = TestClient(api.app)
        if warmer:
            api._run_cache_warmer_cycle(eng, threading.Event())
        else:
            assert client.get(f"/detail/{sid}").json()["title"] == old["title"]
        assert eng._detail_cache[sid][1] == new
        assert client.get(f"/detail/{sid}").json() == new
    finally:
        api.app.dependency_overrides.pop(api.security.require_api_auth, None)


def test_expired_catalog_worker_cannot_checkpoint_over_a_new_owner(tmp_path, monkeypatch):
    from storage.sqlite_firestore import SqliteFirestoreClient

    db = SqliteFirestoreClient(str(tmp_path / "catalog-sync.db"))
    repo = EiV3Repository()
    monkeypatch.setattr(repo, "_require_db", lambda: db)
    acquired, earlier = repo.try_acquire_catalog_sync_lock("earlier", ttl_sec=-1)
    assert acquired
    acquired, later = repo.try_acquire_catalog_sync_lock("later", ttl_sec=60)
    assert acquired
    with pytest.raises(EiPersistenceError, match="superseded"):
        repo.save_catalog_sync_state(earlier)
    assert repo.release_catalog_sync_lock("earlier", earlier) == later
    assert repo.get_catalog_sync_state(force_refresh=True).lockOwner == "later"
