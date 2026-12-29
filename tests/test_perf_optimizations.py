"""Phase 5 backend optimization regressions (C1 lazy imports, GZip, A2 v1.0.80 slimming, A3 Cache-Control: private, A9 15s SWR policy cache, parallel detail)."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from typing import Any, Dict

from fastapi.testclient import TestClient

import api
from config import service as config_service
from config.models import AdminPrincipal
from config.repository import InMemoryConfigRepository


def _bypass_auth(monkeypatch) -> None:
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)


def test_cold_import_defers_heavy_sdks_in_fresh_subprocess() -> None:
    code = (
        "import sys, api; "
        "loaded = [m for m in ('firebase_admin', 'google.cloud.firestore', 'requests', 'httpx', 'curl_cffi') if m in sys.modules]; "
        "print(','.join(loaded))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert out == "", f"Unexpected heavy SDKs imported at module load: {out}"


def test_home_gzip_and_v1_0_80_additive_safe_slimming(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    eng = api._get_engine()
    eng._home_cache = None

    class _FakeResp:
        status_code = 200

        def json(self) -> Dict[str, Any]:
            subjects = [
                {
                    "subjectId": str(1000 + i),
                    "subjectType": 1,
                    "title": f"Movie {i}",
                    "detailPath": f"movie-{i}",
                    "description": "Synopsis text " * 6,
                    "releaseDate": "2025-02-01",
                    "duration": 7200,
                    "imdbRatingValue": "8.1",
                    "imdbRatingCount": 99999,
                    "genre": "Action,Drama",
                    "language": "English",
                    "countryName": "United States",
                    "imdbId": f"tt10000{i}",
                    "hasResource": True,
                    "cover": {
                        "url": f"https://cdn.example/c{i}.jpg",
                        "width": 400,
                        "height": 600,
                        "blurHash": "L00",
                        "avgHueLight": "#111",
                        "avgHueDark": "#222",
                        "gif": None,
                    },
                    "stills": {
                        "url": f"https://cdn.example/s{i}.jpg",
                        "width": 1280,
                        "height": 720,
                        "blurHash": "L01",
                    },
                    "trailer": {
                        "cover": {"url": "https://cdn.example/tc.jpg", "width": 1280, "height": 720},
                        "videoAddress": {
                            "url": "https://cdn.example/t.mp4",
                            "videoId": "vid-1",
                            "codecName": "h264",
                            "size": 12345,
                            "duration": 90,
                        },
                    },
                    "ops": '{"bloat":true}',
                    "corner": "HD",
                    "postTitle": "Extra",
                    "subtitles": "en,fr",
                    "resourceDetial": {"mirrors": [1, 2, 3]},
                    "staffList": [{"name": "Ignored"}],
                }
                for i in range(1, 12)
            ]
            return {
                "code": 0,
                "data": {
                    "operatingList": [
                        {
                            "type": "BANNER",
                            "title": "Hero",
                            "banner": {
                                "items": [
                                    {
                                        "id": "b1",
                                        "subjectId": "1001",
                                        "subjectType": 1,
                                        "title": "Movie 1",
                                        "image": {"url": "https://cdn.example/hero.jpg", "width": 1920, "height": 1080, "blurHash": "LHERO"},
                                        "subject": subjects[0],
                                        "ops": '{"banner":true}',
                                    }
                                ]
                            },
                        },
                        {
                            "type": "SUBJECTS_MOVIE",
                            "opId": "trending",
                            "title": "Trending",
                            "subTitle": "Top picks",
                            "subjects": subjects,
                        },
                    ]
                },
            }

    monkeypatch.setattr(eng, "_http_get", lambda *a, **kw: _FakeResp())
    client = TestClient(api.app)
    resp = client.get("/home", headers={"Accept-Encoding": "gzip"})
    assert resp.status_code == 200
    assert resp.headers.get("content-encoding") == "gzip"
    cache_hdr = resp.headers.get("cache-control", "")
    assert "private" in cache_hdr and "public" not in cache_hdr

    body = resp.json()
    ops = body["data"]["operatingList"]
    banner_item = ops[0]["banner"]["items"][0]
    assert banner_item["image"] == {"url": "https://cdn.example/hero.jpg", "blurHash": "LHERO", "width": 1920, "height": 1080}
    assert "ops" not in banner_item
    sub0 = ops[1]["subjects"][0]
    # v1.0.80 required fields stay intact
    assert sub0["subjectId"] == "1001"
    assert sub0["cover"] == {"url": "https://cdn.example/c1.jpg", "blurHash": "L00"}
    assert sub0["stills"] == {"url": "https://cdn.example/s1.jpg", "blurHash": "L01", "width": 1280, "height": 720}
    assert sub0["trailer"] == {
        "url": "https://cdn.example/t.mp4", "videoAddress": {"url": "https://cdn.example/t.mp4"},
    }
    assert sub0["imdbRatingValue"] == "8.1"
    assert sub0["hasResource"] is True
    # Dead upstream fields dropped
    for dead_key in ("ops", "corner", "postTitle", "subtitles", "imdbRatingCount", "resourceDetial", "staffList"):
        assert dead_key not in sub0


def test_parallel_detail_and_cache_control_headers(monkeypatch) -> None:
    _bypass_auth(monkeypatch)
    eng = api._get_engine()
    with eng._meta_cache_lock:
        eng._detail_cache.clear()
        eng._episodes_cache.clear()
        eng._suggest_cache.clear()
    with eng._catalogue_cache_lock:
        eng._catalogue_cache.clear()

    active = {"count": 0, "max": 0}
    lock = threading.Lock()

    def _enter():
        with lock:
            active["count"] += 1
            active["max"] = max(active["max"], active["count"])
        time.sleep(0.05)

    def _exit():
        with lock:
            active["count"] -= 1

    def fake_api_request(method: str, url: str, **_kw):
        _enter()
        try:
            return {
                "data": {
                    "subjectId": "777001",
                    "subjectType": 1,
                    "title": "Parallel Test Film",
                    "duration": 6000,
                    "cover": {"url": "https://cdn.example/cover.jpg", "width": 300, "height": 450},
                }
            }
        finally:
            _exit()

    def fake_h5_detail(sid: str):
        _enter()
        try:
            return {
                "subject": {"subjectId": sid, "stills": {"url": "https://cdn.example/s.jpg", "width": 1280, "height": 720}},
                "stars": [{"staffId": "11", "name": "Lead Actor"}],
                "resource": {"seasons": []},
            }
        finally:
            _exit()

    def fake_h5_related(sid: str):
        _enter()
        try:
            return [{"subjectId": "777002", "subjectType": 1, "title": "Related Movie"}]
        finally:
            _exit()

    monkeypatch.setattr(eng, "api_request", fake_api_request)
    monkeypatch.setattr(eng, "_fetch_h5_detail", fake_h5_detail)
    monkeypatch.setattr(eng, "_fetch_h5_related", fake_h5_related)
    monkeypatch.setattr(eng, "get_streams", lambda *a, **kw: [])
    monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **kw: {})
    monkeypatch.setattr(eng, "get_subtitles", lambda *a, **kw: [])

    client = TestClient(api.app)
    detail_resp = client.get("/detail/777001")
    assert detail_resp.status_code == 200
    assert active["max"] >= 2, "Expected native + h5_detail + h5_related to execute concurrently"
    assert "private" in detail_resp.headers.get("cache-control", "")
    assert detail_resp.json()["cover_width"] == 300

    stream_resp = client.get("/api/stream/777001")
    assert stream_resp.status_code == 200
    assert stream_resp.headers.get("cache-control") == "no-store"

    cap_resp = client.get("/api/stream/777001/captions")
    assert cap_resp.status_code == 200
    assert cap_resp.headers.get("cache-control") == "no-store"


def test_policy_cache_15s_swr_refreshes_in_background_within_30s(monkeypatch) -> None:
    repo = InMemoryConfigRepository()
    config_service.set_config_repository_for_testing(repo)
    try:
        monkeypatch.setenv("LATERBOX_POLICY_CACHE_TTL_SEC", "0.05")
        monkeypatch.setenv("LATERBOX_POLICY_CACHE_HARD_TTL_SEC", "5.0")

        rec1 = config_service.get_published_policy_cached()
        assert rec1.revision == 0

        # Advance published config in repo; age is < hard_ttl (5.0s) and > soft_ttl (0.05s)
        actor = AdminPrincipal(uid="a1", email="ops@laterbox.app", claims={"admin": True})
        draft = repo.get_draft()
        draft.config.versionPolicy.minimumSupportedVersionCode = 80
        repo.publish_draft(
            expected_base_revision=0,
            summary="bump min version",
            actor=actor,
            config=draft.config,
        )

        time.sleep(0.08)
        # Should return stale revision 0 immediately without blocking, while kicking background SWR refresh
        swr_rec = config_service.get_published_policy_cached()
        assert swr_rec.revision == 0

        # Background refresh completes quickly
        deadline = time.monotonic() + 2.0
        refreshed_rev = swr_rec.revision
        while time.monotonic() < deadline:
            time.sleep(0.03)
            refreshed_rev = config_service.get_published_policy_cached().revision
            if refreshed_rev == 1:
                break
        assert refreshed_rev == 1
    finally:
        config_service.set_config_repository_for_testing(None)
