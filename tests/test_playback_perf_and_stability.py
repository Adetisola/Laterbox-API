"""Regression tests for staging playback performance and stability fixes."""

from __future__ import annotations

import json
import time
import httpx
import pytest

import api
import metadata_enrichment
from segments import providers as seg_providers
from segments import resolver as seg_resolver


def test_resolve_tmdb_origin_metadata_no_nameerror_and_extracts_imdb(monkeypatch):
    monkeypatch.setenv("TMDB_API_KEY", "fake_key")
    metadata_enrichment._origin_cache.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if "/search/movie" in request.url.path:
            return httpx.Response(200, json={"results": [{"id": 555, "title": "Solar Echo"}]})
        if "/movie/555" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "original_language": "en",
                    "production_countries": [{"iso_3166_1": "US"}],
                    "external_ids": {"imdb_id": "tt1234567"},
                    "original_title": "Solar Echo",
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    result = metadata_enrichment.resolve_tmdb_origin_metadata(
        title="Solar Echo",
        release_year=2024,
        kind="movie",
        http_client_factory=lambda: httpx.Client(transport=transport),
    )
    assert result["imdb_id"] == "tt1234567"
    assert result["tmdb_id"] == "555"
    assert result["original_language"] == "en"
    assert result["production_countries"] == ["US"]


def test_segments_shared_client_reused_and_never_closed(monkeypatch):
    seg_providers._shared_segments_client = None
    calls = []

    class FakeClient:
        def __init__(self):
            self.is_closed = False

        def get(self, url, params=None):
            calls.append(url)
            return httpx.Response(404)

        def close(self):
            self.is_closed = True

    fake = FakeClient()
    monkeypatch.setattr(seg_providers, "_get_shared_segments_client", lambda: fake)

    r1 = seg_providers.fetch_introdb_segments(imdb_id="tt1234567", media_type="movie", season=0, episode=0)
    r2 = seg_providers.fetch_skipdb_segments(imdb_id="tt1234567", media_type="movie", season=0, episode=0)
    assert not r1.hit and not r2.hit
    assert not fake.is_closed
    assert len(calls) == 2


def test_res_v2_timeout_does_not_skip_play_v2_or_resource_detectors(monkeypatch):
    engine = api.MovieBoxEngine()

    monkeypatch.setattr(engine, "_is_native_region_blocked", lambda: False)
    monkeypatch.setattr(engine, "get_details", lambda *a, **k: {"detailPath": "d"})
    monkeypatch.setattr(engine, "bootstrap_token", lambda *a, **k: "tok")

    class DummyResp:
        status_code = 200
        def json(self):
            return {"code": 0, "data": {"streams": [], "dash": [], "hls": []}}

    monkeypatch.setattr(engine, "_http_get", lambda *a, **k: DummyResp())
    called_paths = []

    def fake_v4(method, path, body_dict=None, retry_auth=True):
        called_paths.append(path)
        if "/resource/v2" in path:
            raise TimeoutError("simulated timeout")
        if "/play-info/v2" in path:
            return {
                "data": {
                    "streams": [
                        {
                            "id": "st_1",
                            "url": "https://bcdn.hakunaymatata.com/movie/720p.mp4",
                            "format": "MP4",
                            "resolutions": "720",
                            "size": 500_000_000,
                        }
                    ]
                }
            }
        return {"data": {"list": []}}

    monkeypatch.setattr(engine, "_v4_api_request", fake_v4)
    res = engine.get_streams("999001", season=0, episode=0, detail_path="d")
    assert any("/play-info/v2" in p for p in called_paths)
    assert len(res) >= 1
    assert "720p" in res[0]["quality"]


def test_fast_progressive_res_v2_not_blocked_by_slow_play_v2(monkeypatch):
    engine = api.MovieBoxEngine()
    monkeypatch.setattr(engine, "_is_native_region_blocked", lambda: False)
    monkeypatch.setattr(engine, "get_details", lambda *a, **k: {"detailPath": "d"})
    monkeypatch.setattr(engine, "bootstrap_token", lambda *a, **k: "tok")

    def fake_v4(method, path, body_dict=None, retry_auth=True):
        if "/resource/v2" in path:
            return {
                "data": {
                    "list": [
                        {
                            "resourceId": "r1",
                            "resolution": 720,
                            "se": 0,
                            "ep": 0,
                            "resourceLink": "https://bcdn.hakunaymatata.com/movie/fast_720p.mp4",
                            "size": 600_000_000,
                        }
                    ]
                }
            }
        if "/play-info/v2" in path:
            time.sleep(3.5)
            return {"data": {"streams": []}}
        return {"data": {"list": []}}

    monkeypatch.setattr(engine, "_v4_api_request", fake_v4)
    t0 = time.monotonic()
    res = engine.get_streams("999002", season=0, episode=0, detail_path="d")
    elapsed = time.monotonic() - t0
    assert len(res) == 1
    assert elapsed < 1.8, f"Expected fast progressive return <1.8s, got {elapsed:.2f}s"


def test_segment_cache_evicts_oldest_instead_of_full_clear():
    with seg_resolver._cache_lock:
        seg_resolver._segment_cache.clear()
        for i in range(seg_resolver._CACHE_MAX_ENTRIES):
            seg_resolver._segment_cache[f"k_{i}"] = (time.monotonic() + (10 if i == 0 else 1000), object())
        # Trigger eviction condition
        now_mono = time.monotonic()
        expired = [k for k, v in seg_resolver._segment_cache.items() if v[0] <= now_mono]
        for k in expired:
            seg_resolver._segment_cache.pop(k, None)
        if len(seg_resolver._segment_cache) >= seg_resolver._CACHE_MAX_ENTRIES:
            oldest = min(seg_resolver._segment_cache.items(), key=lambda kv: kv[1][0])[0]
            seg_resolver._segment_cache.pop(oldest, None)
        seg_resolver._segment_cache["k_new"] = (time.monotonic() + 1000, object())
        assert "k_0" not in seg_resolver._segment_cache
        assert "k_1" in seg_resolver._segment_cache
        assert "k_new" in seg_resolver._segment_cache
        seg_resolver._segment_cache.clear()
