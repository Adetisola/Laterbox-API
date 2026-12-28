import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api


class _MockResp:
    def __init__(self, status_code=200, json_data=None, headers=None, url="https://h5-api.aoneroom.com/", text=""):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.headers = headers or {"Content-Type": "application/json"}
        self.url = url
        self.history = []
        self.text = text

    def json(self):
        return self._json


def _fresh_engine():
    api.MovieBoxEngine.reset_instance()
    eng = api.MovieBoxEngine.get_instance()
    eng.bearer_token = "warm-tok"
    return eng


def test_build_stream_headers_omits_referer_origin_on_direct_signed_mp4():
    direct_url = "https://bcdnxw.hakunaymatata.com/resource/a.mp4?sign=abc123&t=1763900000"
    headers = api.MovieBoxEngine._build_stream_headers(
        domain="https://h5-api.aoneroom.com",
        stream_url=direct_url,
        sign_header_key=None,
        sign_cookie=None,
    )
    assert headers == {
        "User-Agent": api.WEB_USER_AGENT,
        "Accept": "*/*",
    }
    assert "Referer" not in headers
    assert "Origin" not in headers

    cookie_headers = api.MovieBoxEngine._build_stream_headers(
        domain="https://h5-api.aoneroom.com",
        stream_url="https://valiw.hakunaymatata.com/dash/index.mpd",
        sign_header_key="X-MB-Token",
        sign_cookie="Edge-Cache-Cookie=xyz",
    )
    assert cookie_headers["Referer"] == "https://moviebox.ph/"
    assert cookie_headers["Origin"] == "https://moviebox.ph"
    assert cookie_headers["Cookie"] == "Edge-Cache-Cookie=xyz"
    assert cookie_headers["X-MB-Token"] == "Edge-Cache-Cookie=xyz"


def test_h5_bootstrap_clears_stale_token_cookie_and_accepts_set_cookie_fallback():
    eng = _fresh_engine()
    eng.bearer_token = None
    try:
        deleted_cookies = []

        class _CookieJar:
            def delete(self, name):
                deleted_cookies.append(name)

        class _Sess:
            cookies = _CookieJar()

            def get(self, url, headers=None, timeout=None):
                if url == api.BOOTSTRAP_URL:
                    return _MockResp(status_code=403, url=url, text='{"reason":"FORBIDDEN"}')
                # Return Set-Cookie without x-user to verify cookie fallback works too
                return _MockResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "Set-Cookie": "token=cookie-tok-123; Path=/; HttpOnly"},
                )

        eng.session = _Sess()
        token = eng.bootstrap_token()
        assert token == "cookie-tok-123"
        assert deleted_cookies == ["token"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_streams_single_flight_coalesces_concurrent_requests(monkeypatch):
    eng = _fresh_engine()
    try:
        eng._mark_native_region_blocked()
        play_calls = 0
        calls_lock = threading.Lock()
        barrier = threading.Barrier(4)

        class _SlowSess:
            def get(self, url, headers=None, timeout=None):
                nonlocal play_calls
                if "/wefeed-h5api-bff/subject/play" in url:
                    with calls_lock:
                        play_calls += 1
                    time.sleep(0.05)
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "streams": [
                                    {
                                        "id": "st-1",
                                        "url": "https://bcdnxw.hakunaymatata.com/video_720.mp4?sign=ok",
                                        "format": "MP4",
                                        "resolution": 720,
                                        "size": 120_000_000,
                                        "duration": 3600,
                                    }
                                ]
                            }
                        },
                    )
                return _MockResp(404)

        monkeypatch.setattr(eng, "_create_session", lambda: _SlowSess())
        eng.reset_session()

        def _worker():
            barrier.wait(timeout=2.0)
            return eng.get_streams("7701", season=0, episode=0, detail_path="sample-movie")

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda _: _worker(), range(4)))

        assert play_calls == 1
        assert all(len(r) == 1 and "video_720.mp4" in r[0]["url"] for r in results)
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_streams_propagates_429_and_enforces_host_cooldown():
    eng = _fresh_engine()
    try:
        eng._mark_native_region_blocked()
        called_urls = []

        class _RateLimitedSess:
            def get(self, url, headers=None, timeout=None):
                called_urls.append(url)
                return _MockResp(429, headers={"Retry-After": "12", "Content-Type": "text/html"})

        eng.session = _RateLimitedSess()

        with pytest.raises(HTTPException) as exc:
            eng.get_streams("8802", season=1, episode=1, detail_path="show")
        assert exc.value.status_code == 429
        assert exc.value.headers.get("Retry-After") == "12"
        first_call_count = len(called_urls)
        assert first_call_count == len(api.WEB_DOMAINS)

        # Immediate second call must respect host cooldown without re-hitting rate-limited WEB_DOMAINS
        with pytest.raises(HTTPException) as exc2:
            eng.get_streams("8802", season=1, episode=1, detail_path="show")
        assert exc2.value.status_code == 429
        assert len(called_urls) == first_call_count
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_streams_falls_back_to_subject_download_for_progressive_mp4():
    eng = _fresh_engine()
    try:
        eng._mark_native_region_blocked()

        class _DlFallbackSess:
            def get(self, url, headers=None, timeout=None):
                if "/subject/play" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "hls": [
                                    {"url": "https://cdn.example/master.m3u8", "resolution": 1080}
                                ]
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
                                        "url": "https://bcdnw.hakunaymatata.com/dl_720.mp4?sign=dl1",
                                        "resolution": 720,
                                        "size": 310_000_000,
                                    }
                                ]
                            }
                        },
                    )
                return _MockResp(404)

        eng.session = _DlFallbackSess()
        streams = eng.get_streams("9911", detail_path="fallback-dl")
        urls = [s["url"] for s in streams]
        assert "https://bcdnw.hakunaymatata.com/dl_720.mp4?sign=dl1" in urls
        assert "https://cdn.example/master.m3u8" in urls
    finally:
        api.MovieBoxEngine.reset_instance()


def test_extract_stream_expiry_ttl_respects_future_expiry_and_ignores_past_issue_timestamps():
    now = int(time.time())
    past_issue_t = now - 600
    future_exp = now + 180
    ttl = api.MovieBoxEngine._extract_stream_expiry_ttl(
        [
            {"url": f"https://bcdnxw.hakunaymatata.com/a.mp4?sign=s1&t={past_issue_t}"},
            {"url": f"https://bcdnxw.hakunaymatata.com/b.mp4?sign=s2&exp={future_exp}"},
        ],
        default_ttl=900.0,
    )
    assert 130.0 <= ttl <= 155.0

    # When only past issue timestamps are present, retain default TTL
    default_ttl = api.MovieBoxEngine._extract_stream_expiry_ttl(
        [{"url": f"https://bcdnxw.hakunaymatata.com/a.mp4?sign=s1&t={past_issue_t}"}],
        default_ttl=900.0,
    )
    assert default_ttl == 900.0


def test_get_subtitles_reuses_stream_id_cached_by_get_streams(monkeypatch):
    eng = _fresh_engine()
    try:
        native_paths = []

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            native_paths.append(path_or_url)
            if "get-stream-captions" in path_or_url:
                return {"data": [{"id": "c1", "lan": "en", "lanName": "English", "url": "https://cdn.example/en.srt"}]}
            if "play-info" in path_or_url:
                return {"data": {"streams": []}}
            return {"data": {}}

        class _PlaySess:
            def get(self, url, headers=None, timeout=None):
                if "/subject/play" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "streams": [
                                    {
                                        "id": "cached-stream-id-42",
                                        "url": "https://bcdnxw.hakunaymatata.com/v.mp4?sign=1",
                                        "resolution": 720,
                                        "size": 100_000_000,
                                        "duration": 1800,
                                    }
                                ]
                            }
                        },
                    )
                return _MockResp(404)

        monkeypatch.setattr(eng, "api_request", fake_api_request)
        eng.session = _PlaySess()
        eng.get_streams("4410", season=0, episode=0, detail_path="subs-test")
        native_paths.clear()

        # Simulate native play-info would only be needed if stream_id wasn't cached
        subs = eng.get_subtitles("4410", season=0, episode=0)
        assert len(subs) == 1
        assert subs[0]["language"] == "English"
        assert not any("play-info" in p for p in native_paths)
        assert any("streamId=cached-stream-id-42" in p for p in native_paths)
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_season_episode_sizes_aborts_cleanly_on_429(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setenv("MOVIEBOX_EPISODE_SIZES_CONCURRENCY", "1")
        calls = []

        def fake_get_streams(subject_id, season=0, episode=0, detail_path=None, use_cache=True):
            calls.append(episode)
            raise HTTPException(status_code=429, detail="rate limited", headers={"Retry-After": "9"})

        monkeypatch.setattr(eng, "get_streams", fake_get_streams)
        with pytest.raises(HTTPException) as exc:
            eng.get_season_episode_sizes("5501", season=1, episodes=[1, 2, 3, 4, 5], detail_path="series")
        assert exc.value.status_code == 429
        assert calls == [1]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_search_suggest_caches_and_preserves_multiple_keyword_items(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        post_calls = 0

        class _SuggestSess:
            def post(self, url, headers=None, json=None, data=None, timeout=None):
                nonlocal post_calls
                post_calls += 1
                return _MockResp(
                    200,
                    {
                        "data": {
                            "items": [
                                {"word": "avatar"},
                                {"word": "avatar the last airbender"},
                                {"word": "avatar the way of water"},
                                {"word": "avatar fire and ash"},
                                {"word": "avatar"},  # duplicate word
                                {"invalid": "entry"},  # malformed item
                            ]
                        }
                    },
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _SuggestSess())
        eng.reset_session()
        client = TestClient(api.app)

        resp1 = client.get("/search/suggest?q=avatar")
        assert resp1.status_code == 200
        items1 = resp1.json()["suggestions"]
        assert [i["title"] for i in items1] == [
            "avatar",
            "avatar the last airbender",
            "avatar the way of water",
            "avatar fire and ash",
        ]
        assert all(i["subject_id"] is None for i in items1)
        assert post_calls == 1

        # Whitespace/case normalized query hits cache without second upstream call
        resp2 = client.get("/search/suggest?q=  Avatar ")
        assert resp2.status_code == 200
        assert len(resp2.json()["suggestions"]) == 4
        assert post_calls == 1
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_season_episode_sizes_caps_omitted_episodes_at_12_and_coalesces(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setenv("MOVIEBOX_EPISODE_SIZES_CONCURRENCY", "2")
        monkeypatch.setattr(eng, "get_episodes", lambda sid: [{"season": 1, "episode_count": 30, "all_ep": list(range(1, 31))}])
        stream_calls = []
        lock = threading.Lock()

        def fake_get_streams(subject_id, season=0, episode=0, detail_path=None, use_cache=True):
            time.sleep(0.02)
            with lock:
                stream_calls.append(episode)
            return [{"format": "MP4", "quality_value": 720, "size_mb": 200.0, "size_bytes": 200 * 1024 * 1024}]

        monkeypatch.setattr(eng, "get_streams", fake_get_streams)
        barrier = threading.Barrier(2)

        def _worker():
            barrier.wait(timeout=2.0)
            return eng.get_season_episode_sizes("5599", season=1, episodes=None, detail_path="big-season")

        with ThreadPoolExecutor(max_workers=2) as pool:
            r1, r2 = list(pool.map(lambda _: _worker(), range(2)))

        assert len(r1["episodes"]) == 12
        assert r1 == r2
        assert sorted(stream_calls) == list(range(1, 13))
    finally:
        api.MovieBoxEngine.reset_instance()


def test_search_suggest_propagates_429_and_survives_non_200(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        next_status = 429

        class _ErrSess:
            def post(self, url, headers=None, json=None, data=None, timeout=None):
                return _MockResp(
                    next_status,
                    json_data={"data": {"items": []}},
                    headers={"Retry-After": "14", "Content-Type": "application/json"},
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _ErrSess())
        eng.reset_session()
        client = TestClient(api.app)

        next_status = 502
        r502 = client.get("/search/suggest?q=err_test")
        assert r502.status_code == 200
        assert r502.json() == {"suggestions": []}

        next_status = 429
        r429 = client.get("/search/suggest?q=rate_test")
        assert r429.status_code == 429
        assert r429.headers.get("Retry-After") == "14"

        # Host cooldown skips redundant upstream post immediately while active
        r_cool = client.get("/search/suggest?q=cooldown_test")
        assert r_cool.status_code == 429
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_play_info_preserves_sign_cookie_and_recovers_policy_from_stub_raw_url(monkeypatch):
    import base64

    eng = _fresh_engine()
    try:
        prefix = "https://sbcdnw.hakunaymatata.com/dash/native_test_42/"
        b64_prefix = base64.urlsafe_b64encode(prefix.encode("utf-8")).decode("ascii").rstrip("=")
        sign_cookie = f"Edge-Cache-Cookie=urlprefix={b64_prefix}:Expires=1799999999:Signature=sig123"

        class _EmptyH5Sess:
            def get(self, url, headers=None, timeout=None):
                return _MockResp(200, {"data": {"streams": []}})

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "play-info" in path_or_url:
                return {
                    "data": {
                        "streams": [
                            {
                                "id": "nat-dash-1",
                                "url": "https://macdn.aoneroom.com/other/notice.mp4",
                                "format": "MP4",
                                "resolution": 1080,
                                "size": 0,
                                "duration": 21,
                                "signCookie": sign_cookie,
                                "signHeaderKey": "X-MB-Token",
                            },
                            {
                                "id": "nat-mp4-1",
                                "url": "https://bcdnxw.hakunaymatata.com/resource/native_720.mp4?sign=ok",
                                "format": "MP4",
                                "resolution": 720,
                                "size": 250_000_000,
                                "duration": 3600,
                            },
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api_request)
        streams = eng.get_streams("6101", season=1, episode=2, detail_path="native-test", use_cache=False)

        dash_stream = next(s for s in streams if s["format"] == "DASH")
        assert dash_stream["url"] == f"{prefix}index.mpd"
        assert dash_stream["cookie"] == sign_cookie
        assert dash_stream["headers"]["Cookie"] == sign_cookie
        assert dash_stream["headers"]["X-MB-Token"] == sign_cookie
        assert dash_stream["headers"]["User-Agent"] == api.MODERN_USER_AGENT
        assert dash_stream["headers"]["Referer"] == f"{api.NATIVE_API_BASE}/"

        mp4_stream = next(s for s in streams if s["format"] == "MP4")
        assert mp4_stream["headers"] == {"User-Agent": api.MODERN_USER_AGENT, "Accept": "*/*"}
        assert "Referer" not in mp4_stream["headers"]
        assert "Origin" not in mp4_stream["headers"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_play_info_enriches_seen_url_when_h5_lacked_cookie(monkeypatch):
    import base64

    eng = _fresh_engine()
    try:
        prefix = "https://sbcdnw.hakunaymatata.com/dash/shared_99/"
        manifest_url = f"{prefix}index.mpd"
        b64_prefix = base64.urlsafe_b64encode(prefix.encode("utf-8")).decode("ascii").rstrip("=")
        sign_cookie = f"Edge-Cache-Cookie=urlprefix={b64_prefix}:Expires=1799999999:Signature=sig999"

        class _H5Sess:
            def get(self, url, headers=None, timeout=None):
                if "/subject/play" in url:
                    return _MockResp(
                        200,
                        {"data": {"streams": [{"id": "h5-1", "url": manifest_url, "format": "DASH", "resolution": 1080}]}},
                    )
                return _MockResp(404)

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            if "play-info" in path_or_url:
                return {
                    "data": {
                        "streams": [
                            {
                                "id": "nat-1",
                                "url": manifest_url,
                                "format": "DASH",
                                "resolution": 1080,
                                "signCookie": sign_cookie,
                            }
                        ]
                    }
                }
            return {"data": {}}

        eng.session = _H5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api_request)
        streams = eng.get_streams("6102", season=0, episode=0, detail_path="shared-test", use_cache=False)

        matched = [s for s in streams if s["url"] == manifest_url]
        assert len(matched) == 1
        assert matched[0]["cookie"] == sign_cookie
        assert matched[0]["headers"]["Cookie"] == sign_cookie
    finally:
        api.MovieBoxEngine.reset_instance()


def test_h5_and_native_preserve_valid_non_stub_dash_manifest_url(monkeypatch):
    import base64

    eng = _fresh_engine()
    try:
        prefix = "https://sbcdnw.hakunaymatata.com/dash/beast_1/"
        web_mpd = f"{prefix}index_web.mpd"
        native_mpd = f"{prefix}index_native.mpd"
        b64_prefix = base64.urlsafe_b64encode(prefix.encode("utf-8")).decode("ascii").rstrip("=")
        future_exp = int(time.time()) + 120
        sign_cookie = f"Edge-Cache-Cookie=URLPrefix={b64_prefix}:Expires={future_exp}:Signature=sig_dash"

        class _H5DashSess:
            def get(self, url, headers=None, timeout=None):
                if "/subject/play" in url:
                    return _MockResp(
                        200,
                        {
                            "data": {
                                "streams": [
                                    {
                                        "id": "mp4-720",
                                        "url": "https://bcdnxw.hakunaymatata.com/resource/ok.mp4?sign=1&t=1",
                                        "format": "MP4",
                                        "resolution": 720,
                                        "size": 100_000_000,
                                    }
                                ],
                                "dash": [
                                    {
                                        "url": web_mpd,
                                        "resolutions": "1080,720",
                                        "signCookie": sign_cookie,
                                        "signHeaderKey": "X-MB-Token",
                                    }
                                ],
                            }
                        },
                    )
                return _MockResp(404)

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            return {
                "data": {
                    "streams": [
                        {
                            "id": "nat-dash-explicit",
                            "url": native_mpd,
                            "format": "DASH",
                            "resolution": 1080,
                            "signCookie": sign_cookie,
                            "signHeaderKey": "X-MB-Token",
                        }
                    ]
                }
            }

        eng.session = _H5DashSess()
        monkeypatch.setattr(eng, "api_request", fake_api_request)
        streams = eng.get_streams("6103", season=0, episode=0, detail_path="beast", use_cache=True)

        urls = {s["url"] for s in streams}
        assert web_mpd in urls
        assert native_mpd in urls
        assert f"{prefix}index.mpd" not in urls
        # Cookie Expires=+120s should cap stream cache TTL below default 900s
        ttl = eng._extract_stream_expiry_ttl(streams, 900.0)
        assert 30.0 <= ttl <= 120.0
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_cookieless_bcdn_uses_minimal_okhttp_headers(monkeypatch):
    eng = _fresh_engine()
    try:
        bcdn_url = "https://bcdn.hakunaymatata.com/resource/h265/res-777.mp4"

        class _EmptyH5Sess:
            def get(self, url, headers=None, timeout=None):
                return _MockResp(200, {"data": {"streams": []}})

        def fake_api_request(method, path_or_url, body_dict=None, use_token=True, retry_auth=True):
            return {
                "data": {
                    "streams": [
                        {
                            "id": "bcdn-h265",
                            "url": bcdn_url,
                            "format": "MP4",
                            "resolutions": "720",
                            "codecName": "hevc",
                            "size": "177211849",
                        }
                    ]
                }
            }

        eng.session = _EmptyH5Sess()
        monkeypatch.setattr(eng, "api_request", fake_api_request)
        streams = eng.get_streams("777", season=0, episode=0, detail_path="beast", use_cache=False)

        matched = [s for s in streams if s["url"] == bcdn_url]
        assert len(matched) == 1
        assert matched[0]["headers"] == {"User-Agent": "okhttp/4.9.3"}
        assert "Cookie" not in matched[0]["headers"]
        assert "Referer" not in matched[0]["headers"]
        assert "Origin" not in matched[0]["headers"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_build_auth_headers_attaches_x_client_build_and_decodes_fail_url():
    import json

    headers = api.build_auth_headers(
        "GET",
        "https://api6.aoneroom.com/wefeed-mobile-bff/subject-api/resource-position/v2?subjectId=123&resourceId=456&failUrl=https%3A%2F%2Fmacdn.aoneroom.com%2Fother%2Fnotice.mp4&failCode=404&resourceNum=0&isVip=true",
        v4_profile=True,
    )
    tag = headers.get("x-client-build", "")
    assert "." in tag
    stamp, md5_part = tag.split(".", 1)
    assert stamp.isdigit() and 17 <= len(stamp) <= 19
    assert len(md5_part) == 32
    info = json.loads(headers["x-client-info"])
    assert info["X-Client-Build"] == tag
    assert info["package_name"] == "com.community.oneroom"
    assert info["sp_code"] == "40401"
    assert info["X-Play-Mode"] == "2"

    canon = api.build_canonical_string(
        "GET",
        "application/json",
        "application/json",
        "https://api6.aoneroom.com/wefeed-mobile-bff/subject-api/resource-position/v2?subjectId=123&resourceId=456&failUrl=https%3A%2F%2Fmacdn.aoneroom.com%2Fother%2Fnotice.mp4&failCode=404&resourceNum=0&isVip=true",
        None,
        1700000000000,
    )
    assert "failUrl=https://macdn.aoneroom.com/other/notice.mp4" in canon
    assert "%3A%2F%2F" not in canon


def test_native_v4_resource_v2_and_resource_position_v2_recover_bcdn_mp4_and_reject_stubs():
    eng = _fresh_engine()
    try:
        calls = []

        class _V4RecoverySess:
            def get(self, url, headers=None, timeout=None):
                calls.append(("GET", url, dict(headers or {})))
                if "/wefeed-h5api-bff/" in url or "/subject/play" in url:
                    return _MockResp(429, headers={"Retry-After": "10"})
                if "/wefeed-mobile-bff/subject-api/resource/v2" in url:
                    assert "se=0&epFrom=0&epTo=0&isVip=true" in url
                    assert headers and "x-client-build" in {k.lower() for k in headers}
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "list": [
                                    {
                                        "resourceId": "rid-stub-1080",
                                        "resolution": 1080,
                                        "size": "824720",
                                        "duration": 23,
                                        "resourceLink": "https://macdn.aoneroom.com/other/2026/10/10/80da52722ee7de7a4303290af6783424.mp4",
                                    }
                                ]
                            },
                        },
                    )
                if "/wefeed-mobile-bff/subject-api/resource-position/v2" in url:
                    assert "resourceId=rid-stub-1080" in url
                    assert "failCode=404" in url
                    assert "isVip=true" in url
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "list": [
                                    {
                                        "resourceId": "rid-stub-1080",
                                        "resolution": 1080,
                                        "size": "1206633838",
                                        "duration": 6394,
                                        "codecName": "h265",
                                        "resourceLink": "https://bcdn.hakunaymatata.com/resource/h265/real_1080.mp4?sign=ok",
                                    }
                                ]
                            },
                        },
                    )
                if "/wefeed-mobile-bff/subject-api/play-info/v2" in url:
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "streams": [
                                    {
                                        "id": "st-stub",
                                        "size": "824720",
                                        "duration": 23,
                                        "url": "https://macdn.aoneroom.com/other/notice.mp4",
                                    }
                                ]
                            },
                        },
                    )
                return _MockResp(404)

            def post(self, url, headers=None, data=None, json=None, timeout=None):
                calls.append(("POST", url, dict(headers or {})))
                if "/wefeed-mobile-bff/user-api/visitor-login" in url:
                    return _MockResp(200, {"code": 0, "data": {"token": "vis_tok_v4"}})
                return _MockResp(404)

        eng.session = _V4RecoverySess()
        streams = eng.get_streams("9168495427082149592", season=0, episode=0, detail_path="steps", use_cache=False)

        assert len(streams) == 1
        st = streams[0]
        assert st["url"] == "https://bcdn.hakunaymatata.com/resource/h265/real_1080.mp4?sign=ok"
        assert st["quality"] == "1080p"
        assert st["headers"] == {"User-Agent": "okhttp/4.9.3"}
        assert "Referer" not in st["headers"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_v4_api_request_rotates_visitor_session_on_403_and_respects_429_cooldown():
    eng = _fresh_engine()
    try:
        login_tokens = ["tok_1", "tok_2"]
        seen_auth = []

        class _RotateSess:
            def post(self, url, headers=None, data=None, json=None, timeout=None):
                return _MockResp(200, {"code": 0, "data": {"token": login_tokens.pop(0)}})

            def get(self, url, headers=None, timeout=None):
                seen_auth.append((headers or {}).get("authorization"))
                if (headers or {}).get("authorization") == "Bearer tok_1":
                    return _MockResp(403, {"code": 403})
                return _MockResp(200, {"code": 0, "data": {"list": []}})

        eng.session = _RotateSess()
        res = eng._v4_api_request("GET", "/wefeed-mobile-bff/subject-api/resource/v2?subjectId=1")
        assert res == {"code": 0, "data": {"list": []}}
        assert "Bearer tok_1" in seen_auth
        assert "Bearer tok_2" in seen_auth
    finally:
        api.MovieBoxEngine.reset_instance()


def test_stream_endpoint_auto_falls_back_to_playable_dub_when_primary_empty(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setattr(api, "_DEFAULT_ENGINE", eng)
        monkeypatch.setattr(api, "engine", eng)
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)

        stream_calls = []

        def fake_get_streams(subject_id, season=0, episode=0, detail_path=None, use_cache=True):
            stream_calls.append(subject_id)
            if subject_id == "1512813957701091280":
                return []
            if subject_id == "1560762024479573272":
                return [{"source": "Web CDN", "format": "MP4", "quality": "1080p", "quality_value": 1080, "url": "https://bcdnxw.hakunaymatata.com/dub.mp4"}]
            return []

        monkeypatch.setattr(eng, "get_streams", fake_get_streams)
        monkeypatch.setattr(
            eng,
            "get_details",
            lambda sid: {
                "subject_id": sid,
                "title": "The Techniques of Fighting",
                "dubs": [{"subject_id": "1560762024479573272", "lang_name": "Hindi dub", "detail_path": "the-techniques-of-fighting-ihOQEG0jiR1"}],
            },
        )
        monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **kw: {"intro_start_ms": None, "intro_end_ms": None, "recap_start_ms": None, "recap_end_ms": None})

        client = TestClient(api.app)
        resp = client.get("/api/stream/1512813957701091280")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 1
        assert body["streams"][0]["url"] == "https://bcdnxw.hakunaymatata.com/dub.mp4"
        assert body["fallback_dub"] == "Hindi"
        assert body["fallback_dub_subject_id"] == "1560762024479573272"
        assert stream_calls == ["1512813957701091280", "1560762024479573272"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_stream_endpoint_keeps_working_primary_streams_without_fallback(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setattr(api, "_DEFAULT_ENGINE", eng)
        monkeypatch.setattr(api, "engine", eng)
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)

        monkeypatch.setattr(
            eng,
            "get_streams",
            lambda subject_id, **kw: [{"source": "Web CDN", "format": "MP4", "quality": "720p", "quality_value": 720, "url": "https://bcdnxw.hakunaymatata.com/primary.mp4"}],
        )
        detail_called = False

        def fail_if_called(_sid):
            nonlocal detail_called
            detail_called = True
            return {}

        monkeypatch.setattr(eng, "get_details", fail_if_called)
        monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **kw: {"intro_start_ms": None, "intro_end_ms": None, "recap_start_ms": None, "recap_end_ms": None})

        client = TestClient(api.app)
        resp = client.get("/api/stream/999001")
        assert resp.status_code == 200
        body = resp.json()
        assert body["count"] == 1
        assert "fallback_dub" not in body
        assert "fallback_dub_subject_id" not in body
        assert detail_called is False
    finally:
        api.MovieBoxEngine.reset_instance()


def test_captions_endpoint_returns_empty_without_opensubtitles_when_native_unavailable(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setattr(api, "_DEFAULT_ENGINE", eng)
        monkeypatch.setattr(api, "engine", eng)
        monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
        monkeypatch.delenv("MOVIEBOX_REQUIRE_AUTH", raising=False)
        monkeypatch.setenv("OPENSUBTITLES_API_KEY", "unused-key")
        monkeypatch.setattr(eng, "_is_native_region_blocked", lambda: True)

        client = TestClient(api.app)
        resp = client.get("/api/stream/555111/captions")
        assert resp.status_code == 200
        body = resp.json()
        assert body["captions"] == []
        assert body["count"] == 0
    finally:
        api.MovieBoxEngine.reset_instance()


def test_resource_v1_fallback_recovers_bcdn_mp4_when_resource_v2_returns_empty_links():
    eng = _fresh_engine()
    try:
        class _V1FallbackSess:
            def get(self, url, headers=None, timeout=None):
                if "/wefeed-h5api-bff/" in url or "/subject/play" in url:
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "streams": [
                                    {
                                        "format": "MP4",
                                        "resolutions": "480",
                                        "size": "58666800",
                                        "url": "https://bcdnxw.hakunaymatata.com/resource/throttled-480.mp4?sign=x&t=1999999999",
                                    }
                                ]
                            },
                        },
                    )
                if "/wefeed-mobile-bff/subject-api/resource/v2" in url:
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "collectionResolutions": [{"resolution": 480}, {"resolution": 720}],
                                "list": [
                                    {
                                        "se": 4,
                                        "ep": 15,
                                        "resolution": 480,
                                        "size": "58666800",
                                        "resourceId": "0",
                                        "resourceLink": "",
                                    }
                                ],
                            },
                        },
                    )
                if "/wefeed-mobile-bff/subject-api/resource?" in url:
                    if "resolution=480" in url:
                        return _MockResp(
                            200,
                            {
                                "code": 0,
                                "data": {
                                    "list": [
                                        {
                                            "se": 4,
                                            "ep": 15,
                                            "resolution": 480,
                                            "size": "58666800",
                                            "resourceId": "r-480",
                                            "resourceLink": "https://bcdn.hakunaymatata.com/resource/h264/ep415-480.mp4?sign=ok&t=1999999999",
                                        }
                                    ]
                                },
                            },
                        )
                    if "resolution=720" in url:
                        return _MockResp(
                            200,
                            {
                                "code": 0,
                                "data": {
                                    "list": [
                                        {
                                            "se": 4,
                                            "ep": 15,
                                            "resolution": 720,
                                            "size": "348819649",
                                            "resourceId": "r-720",
                                            "resourceLink": "https://bcdn.hakunaymatata.com/resource/h264/ep415-720.mp4?sign=ok&t=1999999999",
                                        }
                                    ]
                                },
                            },
                        )
                    return _MockResp(200, {"code": 0, "data": {"list": []}})
                if "/wefeed-mobile-bff/subject-api/play-info/v2" in url:
                    return _MockResp(200, {"code": 0, "data": {"streams": []}})
                return _MockResp(404, {})

        eng.session = _V1FallbackSess()
        eng._get_web_token = lambda: "tok"
        res = eng.resolve_streams_with_dub_fallback("3606022413219152976", season=4, episode=15)["streams"]
        mp4s = [s for s in res if s["format"] == "MP4"]
        assert len(mp4s) >= 2
        # Primary 720p and 480p must be bcdn.hakunaymatata.com with okhttp UA (ahead of bcdnxw)
        first_720 = next(s for s in mp4s if s["quality"] == "720p")
        first_480 = next(s for s in mp4s if s["quality"] == "480p")
        assert "bcdn.hakunaymatata.com" in first_720["url"]
        assert first_720["headers"]["User-Agent"] == "okhttp/4.9.3"
        assert "bcdn.hakunaymatata.com" in first_480["url"]
        assert first_480["headers"]["User-Agent"] == "okhttp/4.9.3"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_v4_stub_only_rotates_identity_recovers_and_never_sets_global_cooldown():
    eng = _fresh_engine()
    try:
        login_tokens = ["tok_burned", "tok_fresh"]
        seen_login_devices = []
        seen_login_gaids = []
        seen_hosts = []

        class _ShadowStubSess:
            def post(self, url, headers=None, data=None, json=None, timeout=None):
                if "/wefeed-mobile-bff/user-api/visitor-login" in url:
                    import json as _json
                    info = _json.loads((headers or {}).get("x-client-info", "{}"))
                    seen_login_devices.append(info.get("device_id"))
                    seen_login_gaids.append(info.get("gaid"))
                    return _MockResp(200, {"code": 0, "data": {"token": login_tokens.pop(0)}})
                return _MockResp(404)

            def get(self, url, headers=None, timeout=None):
                if "/wefeed-h5api-bff/" in url or "/subject/play" in url or "/subject/download" in url:
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "streams": [
                                    {
                                        "id": "stub-web",
                                        "url": "https://macdn.aoneroom.com/other/2026/10/10/80da52722ee7de7a4303290af6783424.mp4",
                                        "size": 824720,
                                        "duration": 23,
                                    }
                                ]
                            },
                        },
                    )
                auth = (headers or {}).get("authorization")
                seen_hosts.append((auth, url.split("/wefeed-mobile-bff/")[0]))
                if auth == "Bearer tok_burned":
                    if "/resource/v2" in url:
                        return _MockResp(
                            200,
                            {
                                "code": 0,
                                "data": {
                                    "list": [
                                        {
                                            "resourceId": "rid-1",
                                            "resolution": 480,
                                            "size": "824720",
                                            "duration": 23,
                                            "resourceLink": "https://macdn.aoneroom.com/other/notice.mp4",
                                        }
                                    ]
                                },
                            },
                        )
                    if "/play-info/v2" in url:
                        return _MockResp(
                            200,
                            {
                                "code": 0,
                                "data": {
                                    "streams": [
                                        {
                                            "id": "st-stub",
                                            "size": "824720",
                                            "duration": 23,
                                            "url": "https://macdn.aoneroom.com/other/notice.mp4",
                                        }
                                    ]
                                },
                            },
                        )
                    return _MockResp(200, {"code": 0, "data": {"list": []}})

                # Rotated fresh visitor identity returns real streams
                if "/resource/v2" in url:
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "subjectId": "8124018725868688152",
                                "list": [
                                    {
                                        "resourceId": "rid-real",
                                        "se": 3,
                                        "ep": 2,
                                        "resolution": 480,
                                        "size": "145954353",
                                        "duration": 2776,
                                        "resourceLink": "https://bcdn.hakunaymatata.com/resource/h265/real_ep.mp4?sign=ok",
                                    }
                                ],
                            },
                        },
                    )
                if "/play-info/v2" in url:
                    return _MockResp(200, {"code": 0, "data": {"streams": []}})
                return _MockResp(200, {"code": 0, "data": {}})

        eng.session = _ShadowStubSess()
        streams = eng.get_streams("8124018725868688152", season=3, episode=2, detail_path="heartbreak-high", use_cache=False)

        assert len(streams) == 1
        assert "real_ep.mp4" in streams[0]["url"]
        # Must rotate device_id + gaid and NEVER set global 15-minute blackout
        assert len(seen_login_devices) == 2
        assert seen_login_devices[0] != seen_login_devices[1]
        assert seen_login_gaids[0] != seen_login_gaids[1]
        assert eng._native_stub_cooldown_until == 0.0
        # Fresh token advanced to next host in NATIVE_HOST_POOL
        fresh_hosts = [h for a, h in seen_hosts if a == "Bearer tok_fresh"]
        assert fresh_hosts and fresh_hosts[0] == api.NATIVE_HOST_POOL[1]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_v4_genuinely_stubbed_title_does_not_blackhole_subsequent_titles():
    eng = _fresh_engine()
    try:
        tok_counter = 0

        class _SingleBadTitleSess:
            def post(self, url, headers=None, data=None, json=None, timeout=None):
                nonlocal tok_counter
                if "/visitor-login" in url:
                    tok_counter += 1
                    return _MockResp(200, {"code": 0, "data": {"token": f"tok_{tok_counter}"}})
                return _MockResp(404)

            def get(self, url, headers=None, timeout=None):
                if "/wefeed-h5api-bff/" in url or "/subject/play" in url or "/subject/download" in url:
                    return _MockResp(200, {"code": 0, "data": {"streams": []}})
                if "subjectId=bad_title" in url:
                    if "/play-info/v2" in url:
                        return _MockResp(
                            200,
                            {
                                "code": 0,
                                "data": {
                                    "streams": [
                                        {"url": "https://macdn.aoneroom.com/other/notice.mp4", "size": 824720, "duration": 23}
                                    ]
                                },
                            },
                        )
                    return _MockResp(200, {"code": 0, "data": {"list": []}})
                if "subjectId=good_title" in url and "/resource/v2" in url:
                    return _MockResp(
                        200,
                        {
                            "code": 0,
                            "data": {
                                "subjectId": "good_title",
                                "list": [
                                    {
                                        "resourceId": "rid-good",
                                        "resolution": 720,
                                        "size": "400000000",
                                        "duration": 5400,
                                        "resourceLink": "https://bcdn.hakunaymatata.com/resource/good.mp4?sign=ok",
                                    }
                                ],
                            },
                        },
                    )
                return _MockResp(200, {"code": 0, "data": {"streams": []}})

        eng.session = _SingleBadTitleSess()
        bad_streams = eng.get_streams("bad_title", season=0, episode=0, detail_path="bad", use_cache=False)
        assert bad_streams == []
        assert eng._native_stub_cooldown_until == 0.0

        # Immediately following title must still use Native v4 and succeed
        good_streams = eng.get_streams("good_title", season=0, episode=0, detail_path="good", use_cache=False)
        assert len(good_streams) == 1
        assert "good.mp4" in good_streams[0]["url"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_v4_visitor_login_proactively_rotates_on_max_requests_and_age():
    eng = _fresh_engine()
    try:
        tok_counter = 0

        class _CountSess:
            def post(self, url, headers=None, data=None, json=None, timeout=None):
                nonlocal tok_counter
                tok_counter += 1
                return _MockResp(200, {"code": 0, "data": {"token": f"proactive_tok_{tok_counter}"}})

            def get(self, url, headers=None, timeout=None):
                return _MockResp(200, {"code": 0, "data": {"list": []}})

        eng.session = _CountSess()
        eng._NATIVE_V4_SESSION_MAX_REQUESTS = 3

        dev1 = eng._native_v4_device_id
        for _ in range(3):
            eng._v4_api_request("GET", "/wefeed-mobile-bff/subject-api/resource/v2?subjectId=1")
        assert tok_counter == 1
        assert eng._native_v4_token == "proactive_tok_1"

        # 4th request exceeds max requests (3) -> proactively rotates identity & logs in again
        eng._v4_api_request("GET", "/wefeed-mobile-bff/subject-api/resource/v2?subjectId=2")
        assert tok_counter == 2
        assert eng._native_v4_token == "proactive_tok_2"
        assert eng._native_v4_device_id != dev1

        # Age expiry also triggers proactive rotation
        eng._native_v4_token_created_at = time.monotonic() - (eng._NATIVE_V4_SESSION_MAX_AGE_SEC + 10.0)
        dev2 = eng._native_v4_device_id
        eng._v4_api_request("GET", "/wefeed-mobile-bff/subject-api/resource/v2?subjectId=3")
        assert tok_counter == 3
        assert eng._native_v4_token == "proactive_tok_3"
        assert eng._native_v4_device_id != dev2
    finally:
        api.MovieBoxEngine.reset_instance()


def test_v4_api_request_403_retries_with_withheld_viewer_address_and_sticks():
    eng = _fresh_engine()
    try:
        tok_counter = 0
        seen_viewer_headers = []

        class _ViewerFallbackSess:
            def post(self, url, headers=None, data=None, json=None, timeout=None):
                nonlocal tok_counter
                tok_counter += 1
                return _MockResp(200, {"code": 0, "data": {"token": f"vt_{tok_counter}"}})

            def get(self, url, headers=None, timeout=None):
                viewer = (headers or {}).get("cloudfront-viewer-address")
                seen_viewer_headers.append(viewer)
                if viewer != api._NATIVE_V4_WITHHELD_VIEWER_ADDRESS:
                    return _MockResp(403, {"code": 403})
                return _MockResp(200, {"code": 0, "data": {"ok": True}})

        eng.session = _ViewerFallbackSess()
        res = eng._v4_api_request("GET", "/wefeed-mobile-bff/subject-api/resource/v2?subjectId=1")
        assert res == {"code": 0, "data": {"ok": True}}
        assert None in seen_viewer_headers
        assert api._NATIVE_V4_WITHHELD_VIEWER_ADDRESS in seen_viewer_headers
        assert eng._native_v4_prefer_withheld_viewer is True
    finally:
        api.MovieBoxEngine.reset_instance()


def test_trailer_normalization_reads_pascalcase_video_address_and_rejects_deprecation_stubs():
    # Native v4 returns PascalCase VideoAddress with a real trailer URL
    real_v4_trailer = {
        "VideoAddress": {
            "url": "https://macdn.aoneroom.com/media/vone/2025/06/14/42f75677eedeff09df3519ecd0d62502-sd.mp4",
            "duration": 67,
            "width": 848,
            "height": 456,
        },
        "cover": {"url": "https://pbcdn.aoneroom.com/media/vone/2025/06/14/42f75677eedeff09df3519ecd0d62502.jpg"},
    }
    norm = api.MovieBoxEngine._normalize_trailer_meta(real_v4_trailer, expected_subject_id="668906732189536040")
    assert norm is not None
    assert norm["url"] == "https://macdn.aoneroom.com/media/vone/2025/06/14/42f75677eedeff09df3519ecd0d62502-sd.mp4"
    assert norm["duration_sec"] == 67
    assert norm["width"] == 848
    assert norm["height"] == 456

    # Short 29s teaser trailers on /media/video/ or /media/vone/ must NOT be rejected as stubs
    short_real_trailer = {
        "videoAddress": {
            "url": "https://macdn.aoneroom.com/media/video/2022/11/04/5db865753dc05d893dc041dc1393c741-sd.mp4",
            "duration": 29,
            "width": 848,
            "height": 478,
        }
    }
    assert api.MovieBoxEngine._normalize_trailer_meta(short_real_trailer, expected_subject_id="123") is not None

    # H5 App Upgrade Notice stub clips must be rejected in both detail normalization and /home projection
    stub_trailer = {
        "videoAddress": {
            "url": "https://macdn.aoneroom.com/other/2026/10/10/80da52722ee7de7a4303290af6783424.mp4",
            "duration": 23,
            "width": 0,
            "height": 0,
        }
    }
    assert api.MovieBoxEngine._normalize_trailer_meta(stub_trailer, expected_subject_id="668906732189536040") is None
    assert api._project_home_trailer(stub_trailer) is None

    # /home projection preserves PascalCase VideoAddress too
    projected = api._project_home_trailer(real_v4_trailer)
    assert projected is not None
    assert projected["url"] == real_v4_trailer["VideoAddress"]["url"]
    assert projected["videoAddress"]["url"] == real_v4_trailer["VideoAddress"]["url"]









def test_subtitles_recover_after_empty_first_response_and_cache_success(monkeypatch):
    eng = _fresh_engine()
    try:
        replies = iter([
            {"data": []},
            {"data": [{"id": "en", "lan": "en", "url": "https://cdn.example/en.srt"}]},
        ])

        def native_response(method, path, *args, **kwargs):
            return next(replies) if "get-stream-captions" in path else {"data": []}

        monkeypatch.setattr(eng, "api_request", native_response)
        first = eng.get_subtitles("4410", stream_id="valid_stream", season=1, episode=2)
        second = eng.get_subtitles("4410", stream_id="valid_stream", season=1, episode=2)
        assert not first
        assert [track["code"] for track in second] == ["en"]
        assert eng.get_subtitles("4410", stream_id="valid_stream", season=1, episode=2) == second
    finally:
        api.MovieBoxEngine.reset_instance()
