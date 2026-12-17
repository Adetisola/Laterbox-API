"""Deterministic backend perceived-latency benchmark suite for the Laterbox 5x speedup initiative.

Measures real production code paths in `security.py`, `api.py`, and `metadata_enrichment.py`:
1. `auth_verify_10x_ms`: 10 requests carrying a Firebase ID token through `_verify_firebase_id_token_common`
   with simulated 60ms Google Identity Toolkit `verify_id_token` latency.
2. `stream_resolve_ms`: `MovieBoxEngine._get_streams_uncached` when Native v4 responds in 50ms
   while `get_details`, `bootstrap_token`, and web CDN probes are slow (120-200ms each).
3. `detail_enrichment_ms`: `GET /detail/{id}` on a movie missing duration with simulated 180ms
   external TMDB lookup.
4. `home_swr_expired_ms`: `_get_home_payload_cached` when 120s fresh TTL has expired (within stale window)
   with simulated 180ms upstream `/home` fetch.
"""

from __future__ import annotations

import time
import types
from unittest.mock import MagicMock

import api
import metadata_enrichment
import security
from fastapi.testclient import TestClient


def _measure_ms(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0


def test_5x_backend_latency_benchmark(monkeypatch):
    # =========================================================================
    # 1. Auth token verification (10 consecutive requests, 60ms simulated Google RPC)
    # =========================================================================
    from config import auth as config_auth

    fake_fb_auth = types.SimpleNamespace(
        ExpiredIdTokenError=type("ExpiredIdTokenError", (Exception,), {}),
        RevokedIdTokenError=type("RevokedIdTokenError", (Exception,), {}),
        InvalidIdTokenError=type("InvalidIdTokenError", (Exception,), {}),
        verify_id_token=None,
    )

    def _slow_verify(token, app=None, check_revoked=True):
        time.sleep(0.06)
        return {
            "uid": "user_bench_123",
            "email": "bench@laterbox.xyz",
            "exp": int(time.time()) + 3600,
            "firebase": {"sign_in_provider": "google.com"},
        }

    fake_fb_auth.verify_id_token = _slow_verify
    monkeypatch.setattr(config_auth, "firebase_admin", object())
    monkeypatch.setattr(config_auth, "fb_auth", fake_fb_auth)
    monkeypatch.setattr(config_auth, "get_firebase_app", lambda: object())

    if hasattr(security, "_clear_verified_id_token_cache_for_tests"):
        security._clear_verified_id_token_cache_for_tests()

    def _run_auth_10x():
        for _ in range(10):
            claims = security._verify_firebase_id_token_common(
                "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.bench_token_payload.sig",
                require_anonymous=False,
            )
            assert claims["uid"] == "user_bench_123"

    auth_verify_10x_ms = _measure_ms(_run_auth_10x)

    # =========================================================================
    # 2. /api/stream/{id} resolution when Native v4 is fast (50ms) & Web CDN is slow (180ms+)
    # =========================================================================
    eng = api.MovieBoxEngine()

    def _slow_details(subject_id):
        time.sleep(0.10)
        return {"id": subject_id, "detail_path": "horizon-chronicle", "title": "Horizon"}

    def _slow_bootstrap():
        time.sleep(0.08)
        return "web_tok"

    def _fast_v4_request(path, params=None, **kwargs):
        time.sleep(0.05)
        if "resource" in path:
            return {
                "code": 0,
                "data": {
                    "downloads": [
                        {
                            "id": "dl_1080",
                            "url": "https://cdn.example.com/native_1080.mp4",
                            "resolution": 1080,
                            "size": 1024 * 1024 * 850,
                        }
                    ]
                },
            }
        return {
            "code": 0,
            "data": {
                "streams": [
                    {
                        "id": "st_720",
                        "url": "https://cdn.example.com/native_720.mp4",
                        "resolutions": "720",
                        "format": "MP4",
                        "duration": 5400,
                    }
                ]
            },
        }

    def _slow_web_get(url, **kwargs):
        time.sleep(0.18)
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {}
        resp.json.return_value = {"code": 0, "data": {"streams": [], "downloads": []}}
        return resp

    monkeypatch.setattr(eng, "get_details", _slow_details)
    monkeypatch.setattr(eng, "bootstrap_token", _slow_bootstrap)
    monkeypatch.setattr(eng, "_v4_api_request", _fast_v4_request)
    monkeypatch.setattr(eng, "_http_get", _slow_web_get)
    monkeypatch.setattr(api, "WEB_DOMAINS", ["https://web1.example.com", "https://web2.example.com"])

    def _run_stream():
        res = eng._get_streams_uncached("mb_bench_1", season=0, episode=0, detail_path="", use_cache=False)
        assert len(res) >= 1

    stream_resolve_ms = _measure_ms(_run_stream)

    # =========================================================================
    # 3. GET /detail/{id} on movie missing duration (simulated 180ms TMDB lookup)
    # =========================================================================
    detail_eng = api.MovieBoxEngine()
    monkeypatch.setattr(
        detail_eng,
        "get_details",
        lambda sid: {
            "id": sid,
            "subject_type": 1,
            "title": "Horizon Movie",
            "release_date": "2024-05-01",
            "duration": 0,
            "imdb_id": "tt1234567",
            "seasons": [],
        },
    )

    def _slow_tmdb_runtime(**kwargs):
        time.sleep(0.18)
        return 124

    monkeypatch.setattr(metadata_enrichment, "resolve_movie_runtime_minutes", _slow_tmdb_runtime)
    monkeypatch.setattr(api, "_get_engine", lambda: detail_eng)
    monkeypatch.setattr(security, "require_api_auth", lambda *a, **kw: None)
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    try:
        client = TestClient(api.app)

        def _run_detail():
            r = client.get("/detail/mb_detail_bench_1")
            assert r.status_code == 200
            assert r.json()["title"] == "Horizon Movie"

        detail_enrichment_ms = _measure_ms(_run_detail)
    finally:
        api.app.dependency_overrides.pop(security.require_api_auth, None)

    # =========================================================================
    # 4. _get_home_payload_cached when 120s fresh TTL just expired (180ms upstream)
    # =========================================================================
    home_eng = api.MovieBoxEngine()
    stale_payload = {"code": 0, "data": {"operatingList": [{"title": "Trending", "subjects": []}]}}
    now = time.monotonic()
    # Expired 5 seconds ago, well within any SWR stale window
    home_eng._home_cache = (now - 5.0, stale_payload)

    def _slow_home_get(url, **kwargs):
        time.sleep(0.18)
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {}
        resp.json.return_value = {"code": 0, "data": {"operatingList": [{"title": "Fresh Trending", "subjects": []}]}}
        return resp

    monkeypatch.setattr(home_eng, "_http_get", _slow_home_get)

    def _run_home_swr():
        data = api._get_home_payload_cached(home_eng)
        assert isinstance(data, dict) and "data" in data

    home_swr_expired_ms = _measure_ms(_run_home_swr)

    total_ms = auth_verify_10x_ms + stream_resolve_ms + detail_enrichment_ms + home_swr_expired_ms
    print(
        f"\nBACKEND_5X_BENCHMARK | auth_verify_10x={auth_verify_10x_ms:.2f}ms | "
        f"stream_resolve={stream_resolve_ms:.2f}ms | detail_enrichment={detail_enrichment_ms:.2f}ms | "
        f"home_swr_expired={home_swr_expired_ms:.2f}ms | TOTAL={total_ms:.2f}ms"
    )
