import os
from fastapi.testclient import TestClient

import api
from ei import v3_catalog, v3_composer


def test_diagnostics_cpu_header_only_when_enabled(monkeypatch):
    client = TestClient(api.app)

    monkeypatch.delenv("MOVIEBOX_ENABLE_DIAGNOSTICS", raising=False)
    r_off = client.get("/health")
    assert r_off.status_code == 200
    assert "X-Laterbox-Cpu-Ms" not in r_off.headers

    monkeypatch.setenv("MOVIEBOX_ENABLE_DIAGNOSTICS", "1")
    r_on = client.get("/health")
    assert r_on.status_code == 200
    assert "X-Laterbox-Cpu-Ms" in r_on.headers
    assert float(r_on.headers["X-Laterbox-Cpu-Ms"]) >= 0.0


def test_home_filtered_payload_cached_and_indexed_once(monkeypatch):
    api._HOME_FILTERED_CACHE.clear()
    api._HOME_INDEXED_IDS.clear()

    raw_payload = {
        "data": {
            "operatingList": [
                {
                    "type": "SUBJECTS_MOVIE",
                    "title": "Trending",
                    "subjects": [{"subjectId": "101", "title": "Sample Movie", "subjectType": 1}],
                }
            ]
        }
    }
    filter_calls = 0
    index_calls = 0

    def fake_get_home(_eng=None):
        return raw_payload

    def fake_filter(raw, kind=None):
        nonlocal filter_calls
        filter_calls += 1
        return {"filtered": True, "kind": kind, "raw": raw}

    def fake_index(payload, *, provider_id="moviebox"):
        nonlocal index_calls
        index_calls += 1
        return 1

    monkeypatch.setattr(api, "_get_home_payload_cached", fake_get_home)
    monkeypatch.setattr(api, "_filter_home_payload", fake_filter)
    monkeypatch.setattr(v3_catalog, "index_upstream_payload_safely", fake_index)
    monkeypatch.setattr(api.security, "require_api_auth", lambda: None)

    api.app.dependency_overrides[api.security.require_api_auth] = lambda: None
    try:
        client = TestClient(api.app)
        r1 = client.get("/home")
        r2 = client.get("/home")
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert filter_calls == 1
        assert index_calls == 1
    finally:
        api.app.dependency_overrides.pop(api.security.require_api_auth, None)


def test_passive_catalog_index_kill_switch(monkeypatch):
    monkeypatch.setenv("LATERBOX_DISABLE_PASSIVE_CATALOG_INDEX", "1")
    assert v3_catalog.index_upstream_payload_safely({"items": [{"subjectId": "1"}]}) == 0


def test_non_personalized_composition_cache_avoids_repeated_catalog_scans(monkeypatch):
    v3_composer._NON_PERS_CACHE.clear()
    list_calls = 0

    class FakeRepo:
        def list_all_catalog_records(self):
            nonlocal list_calls
            list_calls += 1
            return []

    repo = FakeRepo()
    c1 = v3_composer._get_or_build_non_personalized_cached(
        repo=repo,
        scope_key="user_a",
        excluded_keys=set(),
        consent_active=False,
        status="NON_PERSONALIZED",
        now_ms=1_700_000_000_000,
    )
    c2 = v3_composer._get_or_build_non_personalized_cached(
        repo=repo,
        scope_key="user_b",
        excluded_keys=set(),
        consent_active=False,
        status="NON_PERSONALIZED",
        now_ms=1_700_000_001_000,
    )
    assert list_calls == 1
    assert c1.scopeKey == "user_a"
    assert c2.scopeKey == "user_b"


def test_serving_pool_cache_hit_avoids_deepcopy_and_preserves_immutability():
    import time
    from ei.v3_models import CatalogRecordV3, ProviderPresenceV3
    from ei.v3_repository import EiV3Repository
    from tests.test_ei2_sync_durability import _FakeFirestoreDb

    repo = EiV3Repository(prefix="test", db_override=_FakeFirestoreDb())
    rec = CatalogRecordV3(
        canonicalId="can_immut_1",
        title="Immutable Film",
        normalizedTitle="immutable film",
        contentType="movie",
        releaseYear=2025,
        genres=["Drama"],
        providerId="moviebox",
        titleId="9001",
        mediaKey="moviebox:9001",
        providers={
            "moviebox": ProviderPresenceV3(
                providerId="moviebox",
                providerItemId="9001",
                mediaKey="moviebox:9001",
                playable=True,
            )
        },
    )
    snapshot_before = rec.model_dump(mode="json")
    repo._serving_pool_records = [rec]
    repo._serving_pool_cache_exp = time.monotonic() + 3600.0

    pool1 = repo.get_catalog_serving_pool()
    pool2 = repo.get_catalog_serving_pool()
    assert pool1 is not pool2  # fresh outer list prevents list.sort() / list.append() aliasing
    assert pool1[0] is rec  # no full-pool deep copy on cache hit
    assert pool2[0] is rec

    # Non-personalized composition reads without mutating cached records
    comp = v3_composer._build_non_personalized_composition(
        "user_immut",
        pool1,
        excluded_keys=set(),
        consent_active=False,
        status="NON_PERSONALIZED",
        now_ms=1_700_000_000_000,
    )
    assert comp.scopeKey == "user_immut"
    assert rec.model_dump(mode="json") == snapshot_before


def test_stream_observation_disabled_on_serverless_by_default_and_opt_in_works(monkeypatch):
    from ei import v3_ingestion
    from ei.v3_repository import EiV3Repository
    from tests.test_ei2_sync_durability import _FakeFirestoreDb

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("LATERBOX_ENABLE_PASSIVE_STREAM_OBSERVATION", raising=False)
    assert v3_ingestion.is_passive_stream_observation_enabled() is False

    fake_db = _FakeFirestoreDb()
    repo = EiV3Repository(prefix="test", db_override=fake_db)
    monkeypatch.setattr(v3_ingestion, "get_ei_v3_repository", lambda: repo)
    v3_ingestion.reset_stream_outcome_cooldown_for_testing()

    v3_ingestion.observe_stream_outcome_safely("12345", playable=True)
    assert repo._fs_reads == 0  # zero cold shard loads on serverless!

    # Explicit opt-in enables observation on serverless
    monkeypatch.setenv("LATERBOX_ENABLE_PASSIVE_STREAM_OBSERVATION", "1")
    assert v3_ingestion.is_passive_stream_observation_enabled() is True

    # Non-serverless keeps passive stream observation enabled by default
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    monkeypatch.delenv("VERCEL_URL", raising=False)
    monkeypatch.delenv("VERCEL_REGION", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.delenv("LAMBDA_TASK_ROOT", raising=False)
    monkeypatch.delenv("LATERBOX_ENABLE_PASSIVE_STREAM_OBSERVATION", raising=False)
    assert v3_ingestion.is_passive_stream_observation_enabled() is True


def test_gzip_middleware_bypassed_on_serverless_and_active_locally(monkeypatch):
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse

    mini = FastAPI()
    mini.add_middleware(api._SelectiveGZipMiddleware, minimum_size=100, compresslevel=4)

    @mini.get("/big")
    def _big():
        return JSONResponse({"data": "x" * 5000})

    @mini.get("/ai/v1/chat/stream")
    def _sse():
        return JSONResponse({"data": "y" * 5000})

    client = TestClient(mini)

    # Serverless: bypass Python GZip (edge compresses)
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("LATERBOX_FORCE_PYTHON_GZIP", raising=False)
    r_sv = client.get("/big", headers={"Accept-Encoding": "gzip"})
    assert r_sv.status_code == 200
    assert r_sv.headers.get("content-encoding") is None

    # Non-serverless: Python GZip active on /big, skipped on /ai/v1/chat/stream
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    monkeypatch.delenv("VERCEL_URL", raising=False)
    monkeypatch.delenv("VERCEL_REGION", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    monkeypatch.delenv("LAMBDA_TASK_ROOT", raising=False)
    r_local = client.get("/big", headers={"Accept-Encoding": "gzip"})
    assert r_local.status_code == 200
    assert r_local.headers.get("content-encoding") == "gzip"

    r_sse = client.get("/ai/v1/chat/stream", headers={"Accept-Encoding": "gzip"})
    assert r_sse.status_code == 200
    assert r_sse.headers.get("content-encoding") is None


def test_status_cdn_byte_probes_disabled_by_default_and_opt_in_works(monkeypatch):
    import httpx
    from status_monitoring import checker

    class _FakeEngine:
        def resolve_streams_with_dub_fallback(self, sid, season=0, episode=0):
            return {"streams": [{"url": "https://cdn.example.invalid/video.mp4", "headers": {}}]}

    monkeypatch.setattr(api, "_get_engine", lambda: _FakeEngine())

    head_called = 0

    def _boom_client(*args, **kwargs):
        nonlocal head_called
        head_called += 1
        raise AssertionError("httpx.Client must not be constructed when LATERBOX_STATUS_PROBE_CDN_BYTES=0")

    monkeypatch.setattr(httpx, "Client", _boom_client)
    monkeypatch.delenv("LATERBOX_STATUS_PROBE_CDN_BYTES", raising=False)

    res_tuple, cdn_tuple = checker._default_stream_and_cdn_probe("99999")
    assert res_tuple is not None and res_tuple[0] is True
    assert cdn_tuple is None
    assert head_called == 0

    # Explicit opt-in attempts CDN probe
    monkeypatch.setenv("LATERBOX_STATUS_PROBE_CDN_BYTES", "1")
    res_tuple2, cdn_tuple2 = checker._default_stream_and_cdn_probe("99999")
    assert head_called == 1


def test_analytics_and_notifications_repositories_configure_rest_transport(monkeypatch):
    from analytics.repository import FirestoreAnalyticsRepository
    from notifications_intel.repository import FirestoreNotificationsRepository
    from config.repository import FirestoreConfigRepository

    configured = []

    def _fake_configure(client):
        configured.append(client)
        return client

    class _FakeFbFirestore:
        def client(self, **kwargs):
            return {"fake_client": True, "kwargs": kwargs}

    monkeypatch.setattr(FirestoreConfigRepository, "_configure_rest_transport", staticmethod(_fake_configure))
    monkeypatch.setattr("analytics.repository._get_fb_firestore", lambda: _FakeFbFirestore())
    monkeypatch.setattr("analytics.repository.get_firebase_app", lambda: "fake_app")
    monkeypatch.setattr("notifications_intel.repository._get_fb_firestore", lambda: _FakeFbFirestore())
    monkeypatch.setattr("notifications_intel.repository.get_firebase_app", lambda: "fake_app")

    a_repo = FirestoreAnalyticsRepository(prefix="test")
    a_repo._db()
    n_repo = FirestoreNotificationsRepository()
    n_repo._get_client()
    assert len(configured) == 2


def test_request_middleware_skips_raw_body_buffering_for_ordinary_requests():
    from fastapi import FastAPI, Request

    mini = FastAPI()
    mini.add_middleware(api._LaterboxRequestMiddleware)

    @mini.post("/echo")
    async def _echo(request: Request):
        body = await request.json()
        return {
            "ok": True,
            "val": body.get("v"),
            "has_raw": hasattr(request.state, "_raw_body"),
            "raw_len": len(getattr(request.state, "_raw_body", b"")),
        }

    client = TestClient(mini)
    r_ord = client.post("/echo", json={"v": 42})
    assert r_ord.status_code == 200
    assert r_ord.json() == {"ok": True, "val": 42, "has_raw": False, "raw_len": 0}

    r_web = client.post("/echo", json={"v": 99}, headers={"X-Laterbox-Web-Service": "laterbox-web"})
    assert r_web.status_code == 200
    assert r_web.json()["val"] == 99
    assert r_web.json()["has_raw"] is True
    assert r_web.json()["raw_len"] > 0


def test_episode_sizes_reuses_shared_executor(monkeypatch):
    eng = api.MovieBoxEngine.__new__(api.MovieBoxEngine)
    eng._meta_cache_lock = api.threading.Lock()
    eng._sizes_cache = {}
    eng._shared_executor = api.ThreadPoolExecutor(max_workers=2)

    def _boom_pool(*args, **kwargs):
        raise AssertionError("Must reuse _shared_executor instead of creating per-request ThreadPoolExecutor")

    monkeypatch.setattr(api, "ThreadPoolExecutor", _boom_pool)
    monkeypatch.setattr(eng, "get_episodes", lambda sid, season=1: {"episodes": [{"episode": 1}, {"episode": 2}]})
    monkeypatch.setattr(
        eng,
        "get_streams",
        lambda subject_id="", season=1, episode=1, detail_path="", use_cache=True: [
            {"quality": "720p", "quality_value": 720, "size_mb": 120.5, "format": "MP4"}
        ],
    )
    try:
        res = eng._get_season_episode_sizes_uncached(
            subject_id="123",
            season=1,
            target_episodes=[1, 2],
            detail_path="sample-show",
        )
        assert res["subject_id"] == "123"
        assert len(res["episodes"]) == 2
        assert res["available_qualities"] == [720]
    finally:
        eng._shared_executor.shutdown(wait=True)
