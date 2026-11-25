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



