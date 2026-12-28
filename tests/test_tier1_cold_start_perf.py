"""Unit tests for Tier 1 Backend Performance Overhaul:
1. Cold /api/stream/{id} (lazy httpx check, non-blocking async cold-cache revalidation, 0.25s tail cap).
2. Cold /detail/{id} (synchronous runtime cache hit, 0ms prod fire-and-forget + async cache update).
3. preferred_lang query parameter on /api/stream/{subject_id}.
4. orjson (ORJSONResponse) & _preencode_json_bytes acceleration.
5. Bounded proactive cache warmer & FastAPI lifespan shutdown.
"""

from __future__ import annotations

import gzip
import json
import threading
import time
from typing import Any, Dict, List

import httpx
from fastapi.responses import ORJSONResponse
from fastapi.testclient import TestClient

import api
import metadata_enrichment
import security


def _bypass_auth(monkeypatch) -> None:
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "0")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "0")
    monkeypatch.setattr(security, "get_api_key", lambda: "")
    monkeypatch.setattr(security, "get_firebase_project_number", lambda: "")


# ---------------------------------------------------------------------------
# 1. Cold /api/stream/{id}: Blocker A, Blocker B, Tail-latency cap
# ---------------------------------------------------------------------------


def test_stream_cold_path_does_not_eagerly_construct_httpx_client(monkeypatch) -> None:
    eng = api.MovieBoxEngine()
    constructed = []

    def _boom_client(*args, **kwargs):
        constructed.append(1)
        raise AssertionError("httpx.Client must not be eagerly constructed for _has_real_http_client")

    monkeypatch.setattr(httpx, "Client", _boom_client)
    monkeypatch.setattr(
        eng,
        "_v4_api_request",
        lambda method, path, **kw: (
            {
                "code": 0,
                "data": {
                    "streams": [
                        {
                            "id": "st_720",
                            "subjectId": "mb_lazy_1",
                            "url": "https://bcdn.hakunaymatata.com/lazy_720.mp4",
                            "resolutions": "720",
                            "format": "MP4",
                            "duration": 5400,
                        }
                    ]
                },
            }
            if "play-info" in path
            else {"code": 0, "data": {"list": []}}
        ),
    )
    monkeypatch.setattr(
        eng,
        "get_details",
        lambda sid: {"id": sid, "title": "Lazy Film", "duration_sec": 5400},
    )

    streams = eng._get_streams_uncached("mb_lazy_1", season=0, episode=0, detail_path="", use_cache=False)
    assert len(streams) == 1
    assert constructed == []
    assert eng._shared_httpx_client is None


def test_stream_async_cold_revalidation_promotes_valid_ttl_and_does_not_block(monkeypatch) -> None:
    eng = api.MovieBoxEngine()
    details_release = threading.Event()
    details_done = threading.Event()

    def _slow_matching_details(sid: str) -> Dict[str, Any]:
        details_release.wait(timeout=2.0)
        try:
            return {"id": sid, "title": "Horizon Chronicle", "duration_sec": 5400}
        finally:
            details_done.set()

    def _fast_v4(method: str, path: str, **kw):
        if "play-info" in path:
            return {
                "code": 0,
                "data": {
                    "streams": [
                        {
                            "id": "st_720",
                            "url": "https://bcdn.hakunaymatata.com/horizon_720.mp4",
                            "resolutions": "720",
                            "format": "MP4",
                            "title": "Horizon Chronicle",
                            "duration": 5400,
                        }
                    ]
                },
            }
        return {"code": 0, "data": {"list": []}}

    monkeypatch.setattr(eng, "get_details", _slow_matching_details)
    monkeypatch.setattr(eng, "_v4_api_request", _fast_v4)

    t0 = time.perf_counter()
    streams = eng._get_streams_uncached("mb_async_ok", season=0, episode=0, detail_path="", use_cache=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(streams) == 1
    assert elapsed_ms < 200.0, f"Foreground stream resolve blocked on get_details: {elapsed_ms:.1f}ms"

    # Initial cache entry MUST have short <= 30s TTL
    cache_key = ("mb_async_ok", 0, 0)
    now = time.monotonic()
    with eng._stream_cache_lock:
        init_entry = eng._stream_cache.get(cache_key)
    assert init_entry is not None
    assert (init_entry[0] - now) <= 31.0

    # Release get_details -> callback must promote TTL to full ~900s
    details_release.set()
    assert details_done.wait(timeout=2.0)
    deadline = time.monotonic() + 2.0
    promoted = False
    while time.monotonic() < deadline:
        with eng._stream_cache_lock:
            cur_entry = eng._stream_cache.get(cache_key)
        if cur_entry is not None and (cur_entry[0] - time.monotonic()) > 60.0:
            promoted = True
            break
        time.sleep(0.01)
    assert promoted, "Async revalidation callback did not promote valid stream cache TTL"


def test_stream_async_cold_revalidation_evicts_mismatched_title_from_cache(monkeypatch) -> None:
    eng = api.MovieBoxEngine()
    details_release = threading.Event()

    def _slow_mismatched_details(sid: str) -> Dict[str, Any]:
        details_release.wait(timeout=2.0)
        return {"id": sid, "title": "Expected Space Odyssey", "duration_sec": 7200}

    def _fast_v4(method: str, path: str, **kw):
        if "play-info" in path:
            return {
                "code": 0,
                "data": {
                    "streams": [
                        {
                            "id": "st_bad",
                            "url": "https://bcdn.hakunaymatata.com/wrong_movie_720.mp4",
                            "resolutions": "720",
                            "format": "MP4",
                            "title": "Completely Unrelated Comedy",
                            "duration": 7200,
                        }
                    ]
                },
            }
        return {"code": 0, "data": {"list": []}}

    monkeypatch.setattr(eng, "get_details", _slow_mismatched_details)
    monkeypatch.setattr(eng, "_v4_api_request", _fast_v4)

    streams = eng._get_streams_uncached("mb_async_bad", season=0, episode=0, detail_path="", use_cache=False)
    assert len(streams) == 1
    cache_key = ("mb_async_bad", 0, 0)
    with eng._stream_cache_lock:
        assert cache_key in eng._stream_cache

    details_release.set()
    deadline = time.monotonic() + 2.0
    evicted = False
    while time.monotonic() < deadline:
        with eng._stream_cache_lock:
            if cache_key not in eng._stream_cache:
                evicted = True
                break
        time.sleep(0.01)
    assert evicted, "Async revalidation callback failed to evict mismatched request_scoped stream"


def test_stream_tail_latency_cap_when_play_v2_already_has_progressive_mp4(monkeypatch) -> None:
    eng = api.MovieBoxEngine()

    def _v4_mixed_latency(method: str, path: str, **kw):
        if "play-info" in path:
            time.sleep(0.02)
            return {
                "code": 0,
                "data": {
                    "streams": [
                        {
                            "id": "st_720",
                            "subjectId": "mb_tail_1",
                            "url": "https://bcdn.hakunaymatata.com/fast_720.mp4",
                            "resolutions": "720",
                            "format": "MP4",
                            "duration": 5400,
                        }
                    ]
                },
            }
        # Simulate slow /resource/v2 and /resource (v1) hanging for 2.0s
        time.sleep(2.0)
        return {"code": 0, "data": {"list": []}}

    monkeypatch.setattr(eng, "_v4_api_request", _v4_mixed_latency)
    monkeypatch.setattr(eng, "get_details", lambda sid: {"id": sid, "title": "Tail Cap", "duration_sec": 5400})

    t0 = time.perf_counter()
    streams = eng._get_streams_uncached("mb_tail_1", season=0, episode=0, detail_path="", use_cache=False)
    elapsed_sec = time.perf_counter() - t0

    assert len(streams) == 1
    # Bounded by 0.25s cap on res_v2 + 0.25s cap on res_v1 (well below 2.0s!)
    assert elapsed_sec < 1.1, f"Tail-latency cap did not bound slow resource futures: {elapsed_sec:.2f}s"


# ---------------------------------------------------------------------------
# 2. Cold /detail/{id}: synchronous cache hit & 0ms prod fire-and-forget
# ---------------------------------------------------------------------------


def test_detail_uses_sync_runtime_cache_hit_without_thread_submission(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    metadata_enrichment.clear_caches()
    metadata_enrichment._cache_set(
        metadata_enrichment._movie_runtime_cache,
        "movie_rt:imdb:tt7777777",
        {"runtime_minutes": 148},
        3600,
    )
    found, cached_rt = metadata_enrichment.get_cached_movie_runtime_minutes(
        title="Sync Hit Movie",
        release_year=2024,
        imdb_id="tt7777777",
        kind="movie",
    )
    assert found is True
    assert cached_rt == 148

    eng = api.MovieBoxEngine()
    monkeypatch.setattr(
        eng,
        "get_details",
        lambda sid: {
            "subject_id": sid,
            "subject_type": 1,
            "title": "Sync Hit Movie",
            "release_date": "2024-05-01",
            "imdb_id": "tt7777777",
            "duration": 0,
        },
    )
    submitted = []

    class _NoSubmitExec:
        def submit(self, *args, **kwargs):
            submitted.append(args)
            raise AssertionError("Should not submit to executor on synchronous runtime cache hit")

    eng._shared_executor = _NoSubmitExec()
    monkeypatch.setattr(api, "_get_engine", lambda: eng)

    client = TestClient(api.app)
    resp = client.get("/detail/mb_sync_hit_1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["runtime_minutes"] == 148
    assert body["duration"] == 148 * 60
    assert submitted == []


def test_detail_prod_uncached_miss_returns_0ms_wait_and_updates_cache_async(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    metadata_enrichment.clear_caches()
    monkeypatch.setenv("TMDB_API_KEY", "test_v3_key")

    lookup_started = threading.Event()
    lookup_release = threading.Event()

    def _slow_lookup(*args, **kwargs):
        lookup_started.set()
        lookup_release.wait(timeout=2.0)
        return 132

    monkeypatch.setattr(metadata_enrichment, "_lookup_tmdb_movie_runtime", _slow_lookup)
    monkeypatch.setattr(metadata_enrichment, "_get_shared_enrichment_client", lambda: object())

    eng = api.MovieBoxEngine()
    base_doc = {
        "subject_id": "mb_async_det_1",
        "subject_type": 1,
        "title": "Async Runtime Film",
        "release_date": "2024-09-10",
        "imdb_id": "tt8888888",
        "duration": 0,
    }
    eng._detail_cache["mb_async_det_1"] = (time.monotonic() + 300.0, dict(base_doc))
    with api._DETAIL_ENCODED_LOCK:
        api._DETAIL_ENCODED_CACHE.clear()
    monkeypatch.setattr(api, "_get_engine", lambda: eng)

    client = TestClient(api.app)
    t0 = time.perf_counter()
    resp1 = client.get("/detail/mb_async_det_1")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert resp1.status_code == 200
    assert elapsed_ms < 80.0, f"Production uncached /detail blocked foreground: {elapsed_ms:.1f}ms"
    assert resp1.json().get("duration") == 0

    assert lookup_started.wait(timeout=2.0)
    lookup_release.set()

    # Wait for _on_runtime_done callback to enrich _detail_cache and pop _DETAIL_ENCODED_CACHE
    deadline = time.monotonic() + 2.0
    updated = False
    while time.monotonic() < deadline:
        with eng._meta_cache_lock:
            cur = eng._detail_cache.get("mb_async_det_1")
        if cur is not None and cur[1].get("runtime_minutes") == 132:
            updated = True
            break
        time.sleep(0.01)
    assert updated, "Async runtime callback did not update eng._detail_cache"

    resp2 = client.get("/detail/mb_async_det_1")
    assert resp2.status_code == 200
    assert resp2.json()["runtime_minutes"] == 132
    assert resp2.json()["duration"] == 132 * 60


# ---------------------------------------------------------------------------
# 3. preferred_lang Query Parameter on /api/stream/{subject_id}
# ---------------------------------------------------------------------------


def test_preferred_lang_resolves_dub_in_single_roundtrip_and_validates_param(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    eng = api.MovieBoxEngine()
    stream_calls: List[str] = []
    detail_calls: List[str] = []

    def _fake_details(sid: str) -> Dict[str, Any]:
        detail_calls.append(sid)
        return {
            "subject_id": sid,
            "title": "Action Blockbuster",
            "language": "English",
            "duration_sec": 7000,
            "dubs": [
                {"subject_id": sid, "lang_name": "English"},
                {"subject_id": "dub_hi_1", "lang_name": "Hindi Dub", "detail_path": "action-hi"},
                {"subject_id": "dub_tl_1", "lang_name": "Tagalog Dub", "detail_path": "action-tl"},
            ],
        }

    def _fake_streams(sid: str, season: int = 0, episode: int = 0, detail_path=None, use_cache: bool = True):
        stream_calls.append(sid)
        if sid in ("dub_hi_1", "dub_tl_1", "orig_100"):
            return [
                {
                    "url": f"https://bcdn.hakunaymatata.com/{sid}_720.mp4",
                    "quality": "720p",
                    "quality_value": 720,
                    "subject_id": sid,
                    "returned_subject_id": sid,
                    "verification_tier": "verified_explicit",
                }
            ]
        return []

    monkeypatch.setattr(eng, "get_details", _fake_details)
    monkeypatch.setattr(eng, "get_streams", _fake_streams)
    monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **kw: {"intro_start_ms": None})
    monkeypatch.setattr(api, "_get_engine", lambda: eng)

    client = TestClient(api.app)

    # 1. Hindi preferred_lang skips primary stream fetch and emits preferred_lang_matched=True
    r_hi = client.get("/api/stream/orig_100?preferred_lang=Hindi")
    assert r_hi.status_code == 200
    assert r_hi.headers.get("cache-control") == "no-store"
    body_hi = r_hi.json()
    assert body_hi["preferred_lang_matched"] is True
    assert body_hi["fallback_dub"] == "Hindi"
    assert body_hi["fallback_dub_subject_id"] == "dub_hi_1"
    assert stream_calls == ["dub_hi_1"]

    # 2. ISO alias 'fil' matches 'Tagalog Dub'
    stream_calls.clear()
    r_fil = client.get("/api/stream/orig_100?preferred_lang=fil")
    assert r_fil.status_code == 200
    body_fil = r_fil.json()
    assert body_fil["preferred_lang_matched"] is True
    assert body_fil["fallback_dub"] == "Tagalog"
    assert body_fil["fallback_dub_subject_id"] == "dub_tl_1"
    assert stream_calls == ["dub_tl_1"]

    # 3. Invalid preferred_lang returns HTTP 400
    r_bad = client.get("/api/stream/orig_100?preferred_lang=hi%3Bdrop")
    assert r_bad.status_code == 400

    # 4. Omitting preferred_lang NEVER calls get_details when primary returns streams
    stream_calls.clear()
    detail_calls.clear()
    r_default = client.get("/api/stream/orig_100")
    assert r_default.status_code == 200
    body_def = r_default.json()
    assert "preferred_lang_matched" not in body_def
    assert detail_calls == []
    assert stream_calls == ["orig_100"]


def test_preferred_lang_falls_back_to_primary_when_preferred_dub_empty(monkeypatch) -> None:
    eng = api.MovieBoxEngine()
    probed: List[str] = []

    monkeypatch.setattr(
        eng,
        "get_details",
        lambda sid: {
            "subject_id": sid,
            "title": "Fallback Film",
            "language": "English",
            "dubs": [
                {"subject_id": "dub_hi_empty", "lang_name": "Hindi"},
                {"subject_id": "dub_es_ok", "lang_name": "Spanish"},
            ],
        },
    )

    def _fake_streams(sid: str, season: int = 0, episode: int = 0, detail_path=None, use_cache: bool = True):
        probed.append(sid)
        if sid == "orig_200":
            return [
                {
                    "url": "https://bcdn.hakunaymatata.com/orig_720.mp4",
                    "quality": "720p",
                    "quality_value": 720,
                    "subject_id": sid,
                    "returned_subject_id": sid,
                    "verification_tier": "verified_explicit",
                }
            ]
        return []

    monkeypatch.setattr(eng, "get_streams", _fake_streams)
    monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **kw: {})

    res = eng.resolve_streams_with_dub_fallback("orig_200", preferred_lang="hi")
    assert probed == ["dub_hi_empty", "orig_200"]
    assert res["fallback_dub"] is None
    assert res.get("preferred_lang_matched") is None
    assert len(res["streams"]) == 1
    assert res["streams"][0]["subject_id"] == "orig_200"


# ---------------------------------------------------------------------------
# 4. orjson (ORJSONResponse) & _preencode_json_bytes
# ---------------------------------------------------------------------------


def test_orjson_response_and_preencode_json_bytes() -> None:
    assert api._orjson is not None
    assert api._DefaultJSONResponse is ORJSONResponse
    assert api.app.router.default_response_class is ORJSONResponse

    # Small payload with non-str keys and unicode
    small_payload = {1: "café", 2: ["a", "b"]}
    raw_small, gz_small = api._preencode_json_bytes(small_payload)
    assert gz_small == b""
    assert json.loads(raw_small.decode("utf-8")) == {"1": "café", "2": ["a", "b"]}

    # Large payload >= 2048 bytes produces valid gzipped bytes
    large_payload = {"items": [{"idx": i, "text": "hello world " * 5} for i in range(60)]}
    raw_large, gz_large = api._preencode_json_bytes(large_payload)
    assert len(raw_large) >= 2048
    assert len(gz_large) > 0
    assert gzip.decompress(gz_large) == raw_large


# ---------------------------------------------------------------------------
# 5. Proactive Cache Warmer & Lifespan
# ---------------------------------------------------------------------------


def test_should_run_cache_warmer_flags(monkeypatch) -> None:
    monkeypatch.delenv("LATERBOX_ENABLE_CACHE_WARMER", raising=False)
    # Under pytest, default must be False
    assert api._should_run_cache_warmer() is False

    # Explicit opt-in overrides pytest guard
    monkeypatch.setenv("LATERBOX_ENABLE_CACHE_WARMER", "1")
    assert api._should_run_cache_warmer() is True

    # Explicit opt-out disables even if set to 0/false
    monkeypatch.setenv("LATERBOX_ENABLE_CACHE_WARMER", "false")
    assert api._should_run_cache_warmer() is False


def test_cache_warmer_single_cycle_populates_tokens_home_and_trending_details(monkeypatch) -> None:
    monkeypatch.setenv("LATERBOX_WARMER_TRENDING_COUNT", "2")
    monkeypatch.setenv("LATERBOX_WARMER_ITEM_PACE_SEC", "0")

    eng = api.MovieBoxEngine()
    v4_logins: List[bool] = []
    bootstraps: List[bool] = []
    detail_fetches: List[str] = []

    def _fake_v4_login(force: bool = False, **kw) -> str:
        v4_logins.append(force)
        eng._native_v4_token = "v4_warm_tok"
        return "v4_warm_tok"

    def _fake_bootstrap(force: bool = False, **kw) -> str:
        bootstraps.append(force)
        eng.bearer_token = "web_warm_tok"
        return "web_warm_tok"

    sample_home = {
        "code": 0,
        "data": {
            "operatingList": [
                {
                    "type": "SUBJECTS_MOVIE",
                    "title": "Trending",
                    "subjects": [
                        {"subjectId": "5001", "subjectType": 1, "title": "Movie A"},
                        {"subjectId": "5002", "subjectType": 2, "title": "Series B"},
                        {"subjectId": "5003", "subjectType": 1, "title": "Movie C"},
                    ],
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
        detail_fetches.append(sid)
        doc = {"subject_id": sid, "title": f"Title {sid}", "subject_type": 1}
        with eng._meta_cache_lock:
            eng._detail_cache[sid] = (time.monotonic() + 300.0, doc)
        return doc

    monkeypatch.setattr(eng, "_v4_visitor_login", _fake_v4_login)
    monkeypatch.setattr(eng, "bootstrap_token", _fake_bootstrap)
    monkeypatch.setattr(eng, "_http_get", lambda *a, **kw: _FakeResp())
    monkeypatch.setattr(eng, "get_details", _fake_get_details)

    with api._HOME_CACHE_LOCK:
        api._HOME_FILTERED_CACHE.clear()
    with api._DETAIL_ENCODED_LOCK:
        api._DETAIL_ENCODED_CACHE.clear()

    stop_ev = threading.Event()
    backoff = api._run_cache_warmer_cycle(eng, stop_ev)
    assert backoff is None
    assert v4_logins == [False]
    assert bootstraps == [False]
    assert eng._home_cache is not None
    assert detail_fetches == ["5001", "5002"]

    raw_id = id(eng._home_cache[1])
    with api._HOME_CACHE_LOCK:
        for k_opt in (None, "movie", "tv"):
            assert (raw_id, k_opt) in api._HOME_FILTERED_CACHE

    with api._DETAIL_ENCODED_LOCK:
        assert ("5001", False) in api._DETAIL_ENCODED_CACHE
        assert ("5002", False) in api._DETAIL_ENCODED_CACHE
        assert ("5003", False) not in api._DETAIL_ENCODED_CACHE


def test_cache_warmer_lifespan_starts_and_stops_promptly(monkeypatch) -> None:
    monkeypatch.setenv("LATERBOX_ENABLE_CACHE_WARMER", "1")
    monkeypatch.setenv("LATERBOX_WARMER_INITIAL_DELAY_SEC", "0.01")
    monkeypatch.setenv("LATERBOX_WARMER_INTERVAL_SEC", "60")

    cycle_ran = threading.Event()

    def _fake_cycle(eng, stop_ev):
        cycle_ran.set()
        return None

    monkeypatch.setattr(api, "_run_cache_warmer_cycle", _fake_cycle)

    t0 = time.perf_counter()
    with TestClient(api.app) as client:
        assert client.get("/health").status_code == 200
        assert cycle_ran.wait(timeout=1.5), "Cache warmer thread did not run cycle during lifespan"
        assert api._WARMER_THREAD is not None and api._WARMER_THREAD.name == "laterbox-cache-warmer"
    shutdown_elapsed = time.perf_counter() - t0
    assert shutdown_elapsed < 1.5
    assert api._WARMER_THREAD is None
