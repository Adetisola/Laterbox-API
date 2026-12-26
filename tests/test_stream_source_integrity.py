"""Tests for backend stream source integrity validation, ranking, and cache hardening."""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import api


class _MockResp:
    def __init__(self, status_code: int, payload: Any = None, headers: Dict[str, str] | None = None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.content = b"{}" if status_code == 200 else b""

    def json(self):
        return self._payload


def _fresh_engine() -> api.MovieBoxEngine:
    api.MovieBoxEngine.reset_instance()
    eng = api.MovieBoxEngine.get_instance()
    eng.bearer_token = "test-web-token"
    return eng


def _make_edge_cookie(prefix: str, exp: int = 1899999999, sig: str = "sig_test") -> str:
    b64_prefix = base64.urlsafe_b64encode(prefix.encode("utf-8")).decode("ascii").rstrip("=")
    return f"Edge-Cache-Cookie=urlprefix={b64_prefix}:Expires={exp}:Signature={sig}"


def _seed_detail_cache(
    eng: api.MovieBoxEngine,
    subject_id: str,
    title: str,
    duration_sec: int | None = None,
) -> None:
    entry: Dict[str, Any] = {"subject_id": str(subject_id), "title": title}
    if duration_sec is not None:
        entry["duration_sec"] = duration_sec
    with eng._meta_cache_lock:
        eng._detail_cache[str(subject_id)] = (time.monotonic() + 300.0, entry)


class _EmptyH5Sess:
    def __init__(self):
        self.calls: List[str] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        return _MockResp(200, {"code": 0, "data": {"streams": [], "dash": [], "hls": [], "downloads": []}})


# ---------------------------------------------------------------------------
# 1. Direct _validate_stream_identity unit tests
# ---------------------------------------------------------------------------


def test_validate_stream_identity_subject_id_mismatch_and_normalization():
    # Hard-reject mismatch on item and response_data
    ok, tier, reason, meta = api._validate_stream_identity(
        {"subjectId": "99999", "se": 1, "ep": 1},
        {},
        expected_subject_id="12345",
        expected_season=1,
        expected_episode=1,
        origin_pathway="native_play_info_v2",
    )
    assert not ok
    assert reason == "subject_id_mismatch"
    assert meta["returned_subject_id"] == "99999"

    ok, tier, reason, meta = api._validate_stream_identity(
        {"se": 1, "ep": 1},
        {"subject_id": "88888"},
        expected_subject_id="12345",
        expected_season=1,
        expected_episode=1,
        origin_pathway="native_resource_v2",
    )
    assert not ok
    assert reason == "response_subject_id_mismatch"
    assert meta["returned_subject_id"] == "88888"

    # Case/trim normalized match yields verified_explicit
    ok, tier, reason, meta = api._validate_stream_identity(
        {"subjectId": "  ABC123  "},
        {},
        expected_subject_id="abc123",
        expected_season=0,
        expected_episode=0,
        origin_pathway="native_resource_v2",
    )
    assert ok
    assert tier == "verified_explicit"
    assert reason is None
    assert meta["returned_subject_id"] == "ABC123"

    # Empty, "0", "None" subjectIds are ignored (request_scoped)
    for junk_sid in ("", "   ", "0", "None", "none", None):
        ok, tier, reason, meta = api._validate_stream_identity(
            {"subjectId": junk_sid},
            {"subject_id": junk_sid},
            expected_subject_id="12345",
            expected_season=0,
            expected_episode=0,
            origin_pathway="native_play_info_v2",
        )
        assert ok
        assert tier == "request_scoped"
        assert reason is None
        assert meta["returned_subject_id"] is None


def test_validate_stream_identity_episode_and_movie_guards():
    # Episodic mismatch
    ok, _, reason, _ = api._validate_stream_identity(
        {"se": 1, "ep": 2},
        {},
        expected_subject_id="100",
        expected_season=1,
        expected_episode=1,
        origin_pathway="native_play_info_v2",
    )
    assert not ok and reason == "episode_mismatch"

    # Response-level episodic mismatch
    ok, _, reason, _ = api._validate_stream_identity(
        {},
        {"se": 2, "ep": 1},
        expected_subject_id="100",
        expected_season=1,
        expected_episode=1,
        origin_pathway="web_play_streams",
    )
    assert not ok and reason == "response_episode_mismatch"

    # Movie rejects positive se or ep
    for bad in ({"se": 1, "ep": 0}, {"se": 0, "ep": 3}):
        ok, _, reason, _ = api._validate_stream_identity(
            bad,
            {},
            expected_subject_id="100",
            expected_season=0,
            expected_episode=0,
            origin_pathway="native_play_info_v2",
        )
        assert not ok and reason == "movie_episode_mismatch"

    # Policy extracted always lands on lowest trust tier
    ok, tier, _, _ = api._validate_stream_identity(
        {"subjectId": "100", "se": 1, "ep": 1},
        {},
        expected_subject_id="100",
        expected_season=1,
        expected_episode=1,
        origin_pathway="native_play_info_v2",
        policy_extracted=True,
    )
    assert ok and tier == "policy_extracted"


def test_validate_stream_identity_title_overlap_and_duration_rules():
    # Dub/year/season tags stripped -> overlap succeeds
    ok, tier, reason, _ = api._validate_stream_identity(
        {"title": "Big Mouth (Hindi Dub) (2022) Season 1"},
        {},
        expected_subject_id="bm1",
        expected_season=1,
        expected_episode=1,
        expected_title="Big Mouth",
        origin_pathway="native_play_info_v2",
    )
    assert ok and tier == "request_scoped" and reason is None

    # Zero-overlap title without subjectId -> rejected
    ok, _, reason, _ = api._validate_stream_identity(
        {"title": "기생충 Parasite 2019"},
        {},
        expected_subject_id="bm1",
        expected_season=1,
        expected_episode=1,
        expected_title="Big Mouth",
        origin_pathway="native_play_info_v2",
        policy_extracted=True,
    )
    assert not ok and reason == "title_mismatch"

    # Zero-overlap title with matching se+ep but NO duration -> rejected
    ok, _, reason, _ = api._validate_stream_identity(
        {"se": 1, "ep": 1},
        {"title": "Unrelated Korean Drama"},
        expected_subject_id="bm1",
        expected_season=1,
        expected_episode=1,
        expected_title="Big Mouth",
        expected_duration_sec=1620,
        origin_pathway="native_resource_v2",
    )
    assert not ok and reason == "title_mismatch"

    # Zero-overlap title with matching se+ep AND consistent duration -> allowed
    ok, tier, reason, _ = api._validate_stream_identity(
        {"se": 1, "ep": 1, "duration": 1600},
        {"title": "Unrelated Korean Drama"},
        expected_subject_id="bm1",
        expected_season=1,
        expected_episode=1,
        expected_title="Big Mouth",
        expected_duration_sec=1620,
        origin_pathway="native_resource_v2",
    )
    assert ok and tier == "verified_explicit" and reason is None

    # 90-min (5400s) vs 27-min (1620s) -> duration mismatch rejected even with matching subjectId
    ok, _, reason, _ = api._validate_stream_identity(
        {"subjectId": "bm1", "se": 1, "ep": 1, "duration": 5400},
        {},
        expected_subject_id="bm1",
        expected_season=1,
        expected_episode=1,
        expected_title="Big Mouth",
        expected_duration_sec=1620,
        origin_pathway="native_play_info_v2",
    )
    assert not ok and reason == "duration_mismatch"

    # Stub duration (< 60s) ignored for duration check
    ok, tier, reason, _ = api._validate_stream_identity(
        {"duration": 21},
        {},
        expected_subject_id="bm1",
        expected_season=1,
        expected_episode=1,
        expected_title="Big Mouth",
        expected_duration_sec=1620,
        origin_pathway="native_play_info_v2",
        policy_extracted=True,
    )
    assert ok and tier == "policy_extracted" and reason is None

    # Corroborated episode title on episodic /play-info/v2 is accepted and omits mismatched series title
    ok, tier, reason, meta = api._validate_stream_identity(
        {"duration": 3127},
        {"title": "Map B**tch"},
        expected_subject_id="8124018725868688152",
        expected_season=1,
        expected_episode=1,
        expected_title="Heartbreak High",
        expected_duration_sec=3128,
        origin_pathway="native_play_info_v2",
        expected_episode_title="Map B**tch",
    )
    assert ok and tier == "request_scoped" and reason is None
    assert meta["returned_title"] is None

    # Unrelated series title is STILL rejected even when an episode title hint is present
    ok, _, reason, _ = api._validate_stream_identity(
        {"duration": 3127},
        {"title": "환혼 Alchemy of Souls"},
        expected_subject_id="8124018725868688152",
        expected_season=1,
        expected_episode=1,
        expected_title="Heartbreak High",
        expected_duration_sec=3128,
        origin_pathway="native_play_info_v2",
        expected_episode_title="Map B**tch",
    )
    assert not ok and reason == "title_mismatch"


# ---------------------------------------------------------------------------
# 2. Big Mouth S1E1 /play-info/v2 regression tests (all 4 mismatch vectors)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_dash_overrides",
    [
        {"se": 3, "ep": 9},  # explicit wrong se/ep
        {"subjectId": "korean_other_999"},  # explicit wrong subjectId
        {"title": "환혼 Alchemy of Souls"},  # zero-overlap title
        {"duration": 5400},  # 90-min vs cached 27-min (1620s)
    ],
)
def test_play_info_v2_rejects_unrelated_korean_dash_and_keeps_big_mouth_mp4(
    monkeypatch,
    bad_dash_overrides: Dict[str, Any],
):
    eng = _fresh_engine()
    try:
        sid = "bigmouth_1"
        _seed_detail_cache(eng, sid, title="Big Mouth", duration_sec=1620)
        cookie = _make_edge_cookie("https://sbcdnw.hakunaymatata.com/dash/korean_90m/")
        bad_dash = {
            "id": "bad-dash",
            "url": "https://sbcdnw.hakunaymatata.com/dash/korean_90m/index.mpd",
            "format": "DASH",
            "resolutions": "720",
            "signCookie": cookie,
            **bad_dash_overrides,
        }
        good_mp4 = {
            "id": "bm-mp4",
            "url": "https://bcdn.hakunaymatata.com/resource/big_mouth_s1e1_480.mp4?sign=ok",
            "format": "MP4",
            "resolution": 480,
            "se": 1,
            "ep": 1,
            "size": 180_000_000,
            "duration": 1620,
        }

        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "play-info/v2" in path_or_url:
                return {"data": {"streams": [bad_dash, good_mp4]}}
            return {"data": {"list": []}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)
        streams = eng.get_streams(sid, season=1, episode=1, detail_path="big-mouth", use_cache=False)

        assert len(streams) == 1
        assert streams[0]["url"] == good_mp4["url"]
        assert streams[0]["subject_id"] == sid
        assert streams[0]["returned_se"] == 1
        assert streams[0]["returned_ep"] == 1
        assert streams[0]["verification_tier"] == "verified_explicit"
        assert streams[0]["origin_pathway"] == "native_play_info_v2"
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------------------------------------------------------------------
# 3. Native /resource/v2, /resource v1, /resource-position/v2, resourceDetectors
# ---------------------------------------------------------------------------


def test_resource_v2_and_v1_validate_identity_per_response_envelope(monkeypatch):
    eng = _fresh_engine()
    try:
        sid = "show_42"
        _seed_detail_cache(eng, sid, title="Arcane", duration_sec=2400)

        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "/resource/v2?" in path_or_url:
                return {
                    "data": {
                        "collectionResolutions": [{"resolution": 1080}, {"resolution": 720}, {"resolution": 480}],
                        "list": [
                            {
                                "resourceId": "v2-bad-sid",
                                "subjectId": "other_show",
                                "se": 1,
                                "ep": 2,
                                "resolution": 720,
                                "resourceLink": "https://bcdn.hakunaymatata.com/bad_v2.mp4",
                                "size": 200_000_000,
                            },
                            {
                                "resourceId": "v2-good",
                                "se": 1,
                                "ep": 2,
                                "resolution": 480,
                                "resourceLink": "https://bcdn.hakunaymatata.com/good_v2_480.mp4",
                                "size": 120_000_000,
                                "duration": 2400,
                            },
                        ],
                    }
                }
            if "/resource?" in path_or_url:
                if "resolution=720" in path_or_url:
                    return {
                        "data": {
                            "title": "Completely Different Series",
                            "list": [
                                {
                                    "resourceId": "v1-bad-title",
                                    "resolution": 720,
                                    "resourceLink": "https://bcdn.hakunaymatata.com/bad_v1_720.mp4",
                                    "size": 300_000_000,
                                }
                            ],
                        }
                    }
                return {
                    "data": {
                        "title": "Arcane (Season 1)",
                        "list": [
                            {
                                "resourceId": "v1-good",
                                "se": 1,
                                "ep": 2,
                                "resolution": 1080,
                                "resourceLink": "https://bcdn.hakunaymatata.com/good_v1_1080.mp4",
                                "size": 300_000_000,
                                "duration": 2380,
                            }
                        ],
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)
        streams = eng.get_streams(sid, season=1, episode=2, detail_path="arcane", use_cache=False)

        urls = [s["url"] for s in streams]
        assert "https://bcdn.hakunaymatata.com/bad_v2.mp4" not in urls
        assert "https://bcdn.hakunaymatata.com/bad_v1_720.mp4" not in urls
        assert "https://bcdn.hakunaymatata.com/good_v1_1080.mp4" in urls
        assert "https://bcdn.hakunaymatata.com/good_v2_480.mp4" in urls
        by_url = {s["url"]: s for s in streams}
        assert by_url["https://bcdn.hakunaymatata.com/good_v2_480.mp4"]["origin_pathway"] == "native_resource_v2"
        assert by_url["https://bcdn.hakunaymatata.com/good_v1_1080.mp4"]["origin_pathway"] == "native_resource_v1"
        assert by_url["https://bcdn.hakunaymatata.com/good_v1_1080.mp4"]["returned_title"] == "Arcane (Season 1)"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_resource_position_v2_blocks_episodic_without_explicit_se_ep_and_preserves_movie(monkeypatch):
    eng = _fresh_engine()
    try:
        stub_url = "https://macdn.aoneroom.com/other/2026/10/10/80da52722ee7de7a4303290af6783424.mp4"

        def fake_api_episodic(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "/resource/v2?" in path_or_url:
                return {
                    "data": {
                        "list": [
                            {
                                "resourceId": "rid-ep",
                                "se": 1,
                                "ep": 3,
                                "resolution": 720,
                                "resourceLink": stub_url,
                                "size": 500_000,
                                "duration": 21,
                            }
                        ]
                    }
                }
            if "/resource-position/v2?" in path_or_url:
                return {
                    "data": {
                        "list": [
                            {
                                "resourceId": "rp-no-ep",
                                "resolution": 720,
                                "resourceLink": "https://bcdn.hakunaymatata.com/rp_missing_ep.mp4",
                                "size": 200_000_000,
                            },
                            {
                                "resourceId": "rp-only-se",
                                "se": 1,
                                "resolution": 720,
                                "resourceLink": "https://bcdn.hakunaymatata.com/rp_only_se.mp4",
                                "size": 200_000_000,
                            },
                            {
                                "resourceId": "rp-exact",
                                "se": 1,
                                "ep": 3,
                                "resolution": 720,
                                "resourceLink": "https://bcdn.hakunaymatata.com/rp_exact_s1e3.mp4",
                                "size": 200_000_000,
                            },
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api_episodic)
        ep_streams = eng.get_streams("ep_rec_1", season=1, episode=3, detail_path="show", use_cache=False)
        assert [s["url"] for s in ep_streams] == ["https://bcdn.hakunaymatata.com/rp_exact_s1e3.mp4"]
        assert ep_streams[0]["origin_pathway"] == "native_resource_position_v2"
        assert ep_streams[0]["verification_tier"] == "verified_explicit"

        # Movie recovery preserves items even when se/ep are omitted
        def fake_api_movie(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "/resource/v2?" in path_or_url:
                return {
                    "data": {
                        "list": [
                            {
                                "resourceId": "rid-mv",
                                "resolution": 1080,
                                "resourceLink": stub_url,
                                "size": 500_000,
                                "duration": 21,
                            }
                        ]
                    }
                }
            if "/resource-position/v2?" in path_or_url:
                return {
                    "data": {
                        "list": [
                            {
                                "resourceId": "rp-mv-ok",
                                "resolution": 1080,
                                "resourceLink": "https://bcdn.hakunaymatata.com/rp_movie_1080.mp4",
                                "size": 800_000_000,
                            }
                        ]
                    }
                }
            return {"data": {}}

        monkeypatch.setattr(eng, "api_request", fake_api_movie)
        mv_streams = eng.get_streams("mv_rec_1", season=0, episode=0, detail_path="movie", use_cache=False)
        assert [s["url"] for s in mv_streams] == ["https://bcdn.hakunaymatata.com/rp_movie_1080.mp4"]
        assert mv_streams[0]["origin_pathway"] == "native_resource_position_v2"
        assert mv_streams[0]["verification_tier"] == "request_scoped"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_resource_detectors_validates_subject_and_episode(monkeypatch):
    eng = _fresh_engine()
    try:
        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "/subject-api/get?" in path_or_url:
                return {
                    "data": {
                        "resourceDetectors": [
                            {
                                "resolutionList": [
                                    {
                                        "subjectId": "wrong_sid",
                                        "se": 1,
                                        "ep": 1,
                                        "resolution": 720,
                                        "resourceLink": "https://cdn.example.com/det_wrong_sid_720p.mp4",
                                        "size": 100_000_000,
                                    },
                                    {
                                        "se": 1,
                                        "ep": 1,
                                        "resolution": 480,
                                        "resourceLink": "https://cdn.example.com/det_good_480p.mp4",
                                        "size": 80_000_000,
                                    },
                                ]
                            }
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)
        streams = eng.get_streams("det_show", season=1, episode=1, detail_path="det-show", use_cache=False)
        assert [s["url"] for s in streams] == ["https://cdn.example.com/det_good_480p.mp4"]
        assert streams[0]["origin_pathway"] == "native_detector"
        assert streams[0]["verification_tier"] == "verified_explicit"
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------------------------------------------------------------------
# 4. Web /subject/play (streams, dash, hls) & H5 /subject/download
# ---------------------------------------------------------------------------


def test_web_play_streams_dash_hls_and_h5_download_validation(monkeypatch):
    eng = _fresh_engine()
    try:
        sid = "web_101"
        _seed_detail_cache(eng, sid, title="Severance", duration_sec=3000)
        bad_cookie = _make_edge_cookie("https://sbcdnw.hakunaymatata.com/dash/bad/")
        good_cookie = _make_edge_cookie("https://sbcdnw.hakunaymatata.com/dash/good/")

        class _WebSess:
            def get(self, url, headers=None, timeout=None):
                if "/subject/play" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "streams": [
                                    {
                                        "id": "w-bad-sid",
                                        "subjectId": "other_999",
                                        "url": "https://bcdnxw.hakunaymatata.com/bad_web.mp4",
                                        "format": "MP4",
                                        "resolutions": "1080",
                                        "size": 400_000_000,
                                    }
                                ],
                                "dash": [
                                    {
                                        "url": "",
                                        "resolutions": "1080",
                                        "title": "Totally Unrelated Movie",
                                        "signCookie": bad_cookie,
                                    },
                                    {
                                        "url": "",
                                        "resolutions": "720",
                                        "signCookie": good_cookie,
                                    },
                                ],
                                "hls": [
                                    {
                                        "url": "https://cdn.example.com/bad_ep.m3u8",
                                        "se": 2,
                                        "ep": 5,
                                        "resolutions": "1080",
                                    },
                                    {
                                        "url": "https://cdn.example.com/good_hls.m3u8",
                                        "se": 1,
                                        "ep": 1,
                                        "resolutions": "720",
                                    },
                                ],
                            }
                        },
                    )
                if "/subject/download" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "downloads": [
                                    {
                                        "subjectId": "wrong_dl",
                                        "url": "https://bcdnxw.hakunaymatata.com/bad_dl.mp4",
                                        "resolutions": "720",
                                        "size": 250_000_000,
                                    },
                                    {
                                        "se": 1,
                                        "ep": 1,
                                        "url": "https://bcdnxw.hakunaymatata.com/good_dl.mp4",
                                        "resolutions": "480",
                                        "size": 150_000_000,
                                    },
                                ]
                            }
                        },
                    )
                return _MockResp(404)

        eng.session = _WebSess()
        monkeypatch.setattr(eng, "api_request", lambda *a, **kw: {"data": {}})
        streams = eng.get_streams(sid, season=1, episode=1, detail_path="severance", use_cache=False)

        by_url = {s["url"]: s for s in streams}
        assert "https://bcdnxw.hakunaymatata.com/bad_web.mp4" not in by_url
        assert "https://sbcdnw.hakunaymatata.com/dash/bad/index.mpd" not in by_url
        assert "https://cdn.example.com/bad_ep.m3u8" not in by_url
        assert "https://bcdnxw.hakunaymatata.com/bad_dl.mp4" not in by_url

        assert by_url["https://sbcdnw.hakunaymatata.com/dash/good/index.mpd"]["origin_pathway"] == "web_play_dash"
        assert by_url["https://sbcdnw.hakunaymatata.com/dash/good/index.mpd"]["verification_tier"] == "policy_extracted"
        assert by_url["https://cdn.example.com/good_hls.m3u8"]["origin_pathway"] == "web_play_hls"
        assert by_url["https://cdn.example.com/good_hls.m3u8"]["verification_tier"] == "verified_explicit"
        assert by_url["https://bcdnxw.hakunaymatata.com/good_dl.mp4"]["origin_pathway"] == "h5_download"
        assert by_url["https://bcdnxw.hakunaymatata.com/good_dl.mp4"]["verification_tier"] == "verified_explicit"

        # policy_extracted DASH MUST sort after verified streams
        assert streams[-1]["verification_tier"] == "policy_extracted"
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------------------------------------------------------------------
# 5. Dub fallback & _get_details_uncached dub sanitization
# ---------------------------------------------------------------------------


def test_get_details_ignores_invalid_dub_subject_ids(monkeypatch):
    eng = _fresh_engine()
    try:
        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            return {
                "data": {
                    "subjectId": "main_1",
                    "title": "Sample Show",
                    "subjectType": 2,
                    "dubs": [
                        {"subjectId": "", "lanName": "Empty"},
                        {"subjectId": "0", "lanName": "Zero"},
                        {"subjectId": "None", "lanName": "NoneStr"},
                        {"subjectId": None, "lanName": "NullVal"},
                        {"subjectId": "dub_valid_7", "lanName": "Hindi dub", "detailPath": "sample-hindi"},
                    ],
                }
            }

        monkeypatch.setattr(eng, "api_request", fake_api)
        monkeypatch.setattr(eng, "_fetch_h5_detail", lambda sid, dp=None: {})
        details = eng.get_details("main_1")
        assert [d["subject_id"] for d in details["dubs"]] == ["dub_valid_7"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_resolve_streams_with_dub_fallback_tags_verified_dub_and_skips_invalid(monkeypatch):
    eng = _fresh_engine()
    try:
        def fake_get_streams(subject_id, season=0, episode=0, detail_path=None, use_cache=True):
            if subject_id == "orig_1":
                return []
            if subject_id == "dub_ok":
                return [
                    {
                        "source": "Mobile Native CDN",
                        "format": "MP4",
                        "quality": "720p",
                        "quality_value": 720,
                        "url": "https://bcdn.hakunaymatata.com/dub_720.mp4",
                        "headers": {"User-Agent": "okhttp/4.9.3"},
                        "subject_id": "dub_ok",
                        "returned_subject_id": "dub_ok",
                        "verification_tier": "verified_explicit",
                        "origin_pathway": "native_resource_v2",
                    },
                    {
                        "source": "Mobile Native CDN",
                        "format": "MP4",
                        "quality": "1080p",
                        "quality_value": 1080,
                        "url": "https://bcdn.hakunaymatata.com/mismatched_sid.mp4",
                        "headers": {"User-Agent": "okhttp/4.9.3"},
                        "subject_id": "dub_ok",
                        "returned_subject_id": "some_other_title",
                        "verification_tier": "verified_explicit",
                        "origin_pathway": "native_play_info_v2",
                    },
                ]
            return []

        monkeypatch.setattr(eng, "get_streams", fake_get_streams)
        monkeypatch.setattr(
            eng,
            "get_details",
            lambda sid: {
                "subject_id": sid,
                "title": "Sample Show",
                "dubs": [
                    {"subject_id": "0", "lang_name": "Bad Zero"},
                    {"subject_id": "None", "lang_name": "Bad None"},
                    {"subject_id": "", "lang_name": "Bad Empty"},
                    {"subject_id": "dub_ok", "lang_name": "Hindi dub", "detail_path": "sample-hi"},
                ],
            },
        )
        res = eng.resolve_streams_with_dub_fallback("orig_1", season=1, episode=1)
        assert res["fallback_dub"] == "Hindi"
        assert res["fallback_dub_subject_id"] == "dub_ok"
        assert len(res["streams"]) == 1
        st = res["streams"][0]
        assert st["url"] == "https://bcdn.hakunaymatata.com/dub_720.mp4"
        assert st["verification_tier"] == "verified_dub"
        assert st["verified_dub_subject_id"] == "dub_ok"
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------------------------------------------------------------------
# 6. Ranking, cookie dedup isolation, and native fast-path guard
# ---------------------------------------------------------------------------


def test_policy_extracted_ranks_below_verified_and_rejected_does_not_pollute_cookies(monkeypatch):
    eng = _fresh_engine()
    try:
        prefix = "https://sbcdnw.hakunaymatata.com/dash/pol_only/"
        good_cookie = _make_edge_cookie(prefix, sig="good_sig")
        bad_cookie = "Edge-Cache-Cookie=POISON"

        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "play-info/v2" in path_or_url:
                return {
                    "data": {
                        "streams": [
                            {
                                "id": "pol-dash",
                                "url": "https://macdn.aoneroom.com/other/notice.mp4",
                                "format": "DASH",
                                "resolution": 0,  # would become quality_value=999
                                "size": 0,
                                "duration": 21,
                                "signCookie": good_cookie,
                            },
                            {
                                "id": "req-mp4",
                                "url": "https://bcdn.hakunaymatata.com/shared_ep.mp4",
                                "format": "MP4",
                                "resolution": 480,
                                "size": 100_000_000,
                            },
                            {
                                # Same URL, mismatched subjectId -> MUST NOT attach bad_cookie
                                "id": "bad-dup",
                                "subjectId": "wrong_id",
                                "url": "https://bcdn.hakunaymatata.com/shared_ep.mp4",
                                "format": "MP4",
                                "resolution": 480,
                                "size": 100_000_000,
                                "signCookie": bad_cookie,
                                "signHeaderKey": "X-Poison",
                            },
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)
        streams = eng.get_streams("rank_1", season=0, episode=0, detail_path="rank", use_cache=False)

        assert len(streams) == 2
        # Verified / request_scoped MP4 (480p) MUST outrank policy_extracted DASH (quality_value=999)
        assert streams[0]["format"] == "MP4"
        assert streams[0]["verification_tier"] == "request_scoped"
        assert "cookie" not in streams[0]
        assert "Cookie" not in streams[0]["headers"]
        assert "X-Poison" not in streams[0]["headers"]

        assert streams[1]["format"] == "DASH"
        assert streams[1]["verification_tier"] == "policy_extracted"
        assert streams[1]["cookie"] == good_cookie
        assert streams[1]["headers"]["Cookie"] == good_cookie
    finally:
        api.MovieBoxEngine.reset_instance()


def test_mismatched_native_v4_future_does_not_skip_web_probe(monkeypatch):
    eng = _fresh_engine()
    try:
        sid = "fastpath_guard"
        _seed_detail_cache(eng, sid, title="Breaking Bad", duration_sec=2800)
        web_probed = False

        class _WebFallbackSess:
            headers = {}

            def get(self, url, headers=None, timeout=None):
                nonlocal web_probed
                if "/subject/play" in url:
                    web_probed = True
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "streams": [
                                    {
                                        "id": "web-ok",
                                        "se": 1,
                                        "ep": 1,
                                        "url": "https://bcdnxw.hakunaymatata.com/bb_s1e1.mp4",
                                        "format": "MP4",
                                        "resolutions": "720",
                                        "size": 250_000_000,
                                        "duration": 2800,
                                    }
                                ]
                            }
                        },
                    )
                return _MockResp(404)

        def fake_v4(method, path, body_dict=None, retry_auth=True):
            if "/resource/v2" in path:
                return {
                    "data": {
                        "list": [
                            {
                                "subjectId": "wrong_show_999",
                                "se": 1,
                                "ep": 1,
                                "resolution": 1080,
                                "resourceLink": "https://bcdn.hakunaymatata.com/wrong_show.mp4",
                                "size": 500_000_000,
                            }
                        ]
                    }
                }
            return {"data": {"streams": []}}

        eng.session = _WebFallbackSess()
        monkeypatch.setattr(eng, "_v4_api_request", fake_v4)
        streams = eng.get_streams(sid, season=1, episode=1, detail_path="breaking-bad", use_cache=False)

        assert web_probed is True
        assert [s["url"] for s in streams] == ["https://bcdnxw.hakunaymatata.com/bb_s1e1.mp4"]
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------------------------------------------------------------------
# 7. Cache hardening: deep-copy headers, reset_session, 512 cap, separation
# ---------------------------------------------------------------------------


def test_stream_cache_deep_copies_headers_and_separates_keys(monkeypatch):
    eng = _fresh_engine()
    try:
        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "se=1&ep=1" in path_or_url:
                return {
                    "data": {
                        "streams": [
                            {
                                "id": "s1e1",
                                "se": 1,
                                "ep": 1,
                                "url": "https://bcdn.hakunaymatata.com/s1e1.mp4",
                                "format": "MP4",
                                "resolution": 720,
                                "size": 100_000_000,
                            }
                        ]
                    }
                }
            if "se=1&ep=2" in path_or_url:
                return {
                    "data": {
                        "streams": [
                            {
                                "id": "s1e2",
                                "se": 1,
                                "ep": 2,
                                "url": "https://bcdn.hakunaymatata.com/s1e2.mp4",
                                "format": "MP4",
                                "resolution": 720,
                                "size": 100_000_000,
                            }
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)

        first = eng.get_streams("sep_1", season=1, episode=1, detail_path="sep", use_cache=True)
        first[0]["headers"]["X-Mutated"] = "evil"
        first[0]["url"] = "https://evil.example/hijacked.mp4"

        cached_again = eng.get_streams("sep_1", season=1, episode=1, detail_path="sep", use_cache=True)
        assert cached_again[0]["url"] == "https://bcdn.hakunaymatata.com/s1e1.mp4"
        assert "X-Mutated" not in cached_again[0]["headers"]

        ep2 = eng.get_streams("sep_1", season=1, episode=2, detail_path="sep", use_cache=True)
        assert ep2[0]["url"] == "https://bcdn.hakunaymatata.com/s1e2.mp4"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_reset_session_clears_stream_caches_and_512_cap_evicts_oldest(monkeypatch):
    eng = _fresh_engine()
    try:
        now = time.monotonic()
        with eng._stream_cache_lock:
            for i in range(512):
                key = (f"sid_{i}", 0, 0)
                exp = now + (5.0 if i == 0 else 500.0 + i)
                eng._stream_id_cache[key] = (exp, f"id_{i}")
                eng._marker_cache[key] = (exp, {"intro_start_ms": i, "intro_end_ms": None, "recap_start_ms": None, "recap_end_ms": None})

        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "play-info/v2" in path_or_url:
                return {
                    "data": {
                        "streams": [
                            {
                                "id": "new_512",
                                "url": "https://bcdn.hakunaymatata.com/new_512.mp4",
                                "format": "MP4",
                                "resolution": 720,
                                "size": 100_000_000,
                            }
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)
        eng.get_streams("sid_new", season=0, episode=0, detail_path="new", use_cache=True)

        with eng._stream_cache_lock:
            assert len(eng._stream_id_cache) == 512
            assert len(eng._marker_cache) == 512
            assert ("sid_0", 0, 0) not in eng._stream_id_cache
            assert ("sid_0", 0, 0) not in eng._marker_cache
            assert ("sid_new", 0, 0) in eng._stream_id_cache
            assert ("sid_new", 0, 0) in eng._marker_cache

        eng.reset_session()
        with eng._stream_cache_lock:
            assert len(eng._stream_cache) == 0
            assert len(eng._stream_id_cache) == 0
            assert len(eng._marker_cache) == 0
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------------------------------------------------------------------
# 8. Top-level /api/stream/{subject_id} additive identity metadata
# ---------------------------------------------------------------------------


def test_stream_endpoint_includes_additive_identity_metadata(monkeypatch):
    eng = _fresh_engine()
    try:
        sid = "meta_77"
        _seed_detail_cache(eng, sid, title="Dune", duration_sec=9300)
        monkeypatch.setattr(api, "_DEFAULT_ENGINE", eng)
        monkeypatch.setattr(api, "engine", eng)
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)

        def fake_api(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "play-info/v2" in path_or_url:
                return {
                    "data": {
                        "title": "Dune (2021)",
                        "subjectId": sid,
                        "streams": [
                            {
                                "id": "dune-1080",
                                "url": "https://bcdn.hakunaymatata.com/dune_1080.mp4",
                                "format": "MP4",
                                "resolution": 1080,
                                "size": 900_000_000,
                                "duration": 9320,
                            }
                        ],
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api)

        client = TestClient(api.app)
        resp = client.get(f"/api/stream/{sid}?detail_path=dune")
        assert resp.status_code == 200
        body = resp.json()
        assert body["returned_title"] == "Dune (2021)"
        assert body["expected_duration_sec"] == 9300.0
        st = body["streams"][0]
        assert st["subject_id"] == sid
        assert st["returned_subject_id"] == sid
        assert st["returned_title"] == "Dune (2021)"
        assert st["verification_tier"] == "verified_explicit"
        assert st["origin_pathway"] == "native_play_info_v2"
    finally:
        api.MovieBoxEngine.reset_instance()
