import base64
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

import api
import stream_expiry


def _engine():
    api.MovieBoxEngine.reset_instance()
    eng = api.MovieBoxEngine.get_instance()
    eng.bearer_token = "warm-tok"
    return eng


def _jwt(exp):
    def b(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{b({'alg': 'none'})}.{b({'exp': exp})}.sig"


def _st(url="https://bcdnxw.hakunaymatata.com/a.mp4", **kw):
    d = {"url": url, "quality_value": 720}
    d.update(kw)
    return d


def _ttl(streams, margin=30.0):
    return api.MovieBoxEngine._extract_stream_expiry_ttl(streams, 900.0, safety_margin=margin)


# ---------------- cache expiry ----------------

def test_url_expiry_minutes_ahead_caps_below_default():
    now = int(time.time())
    ttl = _ttl([_st(f"https://x.example/a.mp4?exp={now + 300}")])
    assert 255 <= ttl <= 270


def test_far_future_expiry_never_exceeds_15_minutes():
    ttl = _ttl([_st(f"https://x.example/a.mp4?exp={int(time.time()) + 86400}")])
    assert ttl == 900.0


def test_expiring_inside_safety_margin_is_not_cached():
    now = int(time.time())
    assert _ttl([_st(f"https://x.example/a.mp4?exp={now + 20}")], margin=30.0) == 0.0


def test_expiring_within_30_seconds_has_no_minimum_ttl():
    now = int(time.time())
    assert _ttl([_st(f"https://x.example/a.mp4?exp={now + 25}")], margin=5.0) <= 20.0
    assert _ttl([_st(f"https://x.example/a.mp4?exp={now + 25}")], margin=30.0) == 0.0


def test_past_expiry_is_not_cached():
    assert _ttl([_st(f"https://x.example/a.mp4?expires={int(time.time()) - 5}")]) == 0.0


def test_no_expiry_uses_conservative_15_minutes_not_one_hour():
    assert _ttl([_st()]) == 900.0
    assert api.MovieBoxEngine._STREAM_CACHE_TTL_SEC == 900.0
    assert api.MovieBoxEngine._extract_stream_expiry_ttl([_st()], 3600.0) == 900.0


@pytest.mark.parametrize("key", ["exp", "expires"])
def test_cookie_exp_and_expires(key):
    now = int(time.time())
    ttl = _ttl([_st(cookie=f"Edge-Cache-Cookie=urlprefix=abc:{key}={now + 200}:Signature=zz")])
    assert 160 <= ttl <= 175


def test_sign_cookie_and_cookie_header_detected():
    now = int(time.time())
    assert 100 <= _ttl([_st(signCookie=f"a=b; Expires={now + 150}")]) <= 125
    assert 100 <= _ttl([_st(headers={"Cookie": f"exp={now + 150}"})]) <= 125


def test_jwt_expiry_claim_in_cookie_and_url():
    now = int(time.time())
    assert 65 <= _ttl([_st(cookie=f"token={_jwt(now + 100)}")]) <= 75
    assert 65 <= _ttl([_st(f"https://x.example/a.mp4?token={_jwt(now + 100)}")]) <= 75
    assert stream_expiry.stream_expiry(_st(cookie="token=eyJbad.eyJbad.x"))[0] is None


def test_cloudfront_policy_epoch_time():
    now = int(time.time())
    policy = {"Statement": [{"Resource": "https://c/*", "Condition": {"DateLessThan": {"AWS:EpochTime": now + 120}}}]}
    raw = base64.b64encode(json.dumps(policy).encode()).decode().replace("+", "-").replace("=", "_").replace("/", "~")
    ts, kind = stream_expiry.stream_expiry(_st(cookie=f"CloudFront-Policy={raw}; CloudFront-Signature=s"))
    assert kind == "cookie" and abs(ts - (now + 120)) < 1


def test_millisecond_and_second_timestamps():
    now = time.time()
    assert stream_expiry.normalize_epoch(int(now + 100) * 1000) == pytest.approx(int(now + 100), abs=1)
    assert stream_expiry.normalize_epoch(int(now + 100)) == int(now + 100)
    assert stream_expiry.normalize_epoch(5) is None
    ttl = _ttl([_st(f"https://x.example/a.mp4?exp={int(now + 200) * 1000}")])
    assert 160 <= ttl <= 175


def test_past_t_param_is_issue_time_not_expiry():
    assert _ttl([_st(f"https://x.example/a.mp4?sign=s&t={int(time.time()) - 600}")]) == 900.0


def test_boundary_values():
    now = 2_000_000_000.0
    # exactly at the margin -> not cacheable; one second more -> cacheable
    assert stream_expiry.cache_ttl([_st(f"https://x/a.mp4?exp={int(now) + 30}")], 900, 30, now_wall=now)[0] == 0.0
    assert stream_expiry.cache_ttl([_st(f"https://x/a.mp4?exp={int(now) + 31}")], 900, 30, now_wall=now)[0] == pytest.approx(1.0)
    assert stream_expiry.candidate_unusable_reason(_st(f"https://x/a.mp4?exp={int(now)}"), now, 0) == "url_expired"


def test_multiple_candidates_use_earliest_expiry():
    now = int(time.time())
    ttl = _ttl([
        _st(f"https://x.example/a.mp4?exp={now + 800}"),
        _st(f"https://x.example/b.mp4?exp={now + 100}"),
        _st(cookie=f"exp={now + 400}"),
    ])
    assert 65 <= ttl <= 75


# ---------------- cache behaviour ----------------

def _prime(eng, streams, key=("1", 0, 0)):
    """Store via the real store path by invoking the cache insertion helper logic."""
    ttl, abs_deadline, _ = stream_expiry.cache_ttl(streams, eng._STREAM_CACHE_TTL_SEC)
    with eng._stream_cache_lock:
        eng._stream_cache[key] = (time.monotonic() + ttl, [dict(s) for s in streams])
        if abs_deadline is not None:
            eng._stream_abs_deadline[key] = abs_deadline
    return key


def test_cache_hit_after_signature_deadline_is_evicted():
    eng = _engine()
    try:
        key = _prime(eng, [_st(f"https://x.example/a.mp4?exp={int(time.time()) + 300}")])
        assert eng._stream_cache_lookup(key) is not None
        with eng._stream_cache_lock:
            eng._stream_abs_deadline[key] = time.time() - 1
        assert eng._stream_cache_lookup(key) is None
        assert key not in eng._stream_cache and key not in eng._stream_abs_deadline
    finally:
        api.MovieBoxEngine.reset_instance()


def test_cache_eviction_when_monotonic_ttl_reached_and_hit_does_not_extend():
    eng = _engine()
    try:
        key = _prime(eng, [_st()])
        before = eng._stream_cache[key][0]
        assert eng._stream_cache_lookup(key) is not None
        assert eng._stream_cache[key][0] == before
        with eng._stream_cache_lock:
            eng._stream_cache[key] = (time.monotonic() - 0.1, eng._stream_cache[key][1])
        assert eng._stream_cache_lookup(key) is None
    finally:
        api.MovieBoxEngine.reset_instance()


# ---------------- native fallback ----------------

class _Resp:
    def __init__(self, status=200, data=None, headers=None):
        self.status_code = status
        self._d = data if data is not None else {}
        self.headers = headers or {"Content-Type": "application/json"}
        self.url = "https://h5-api.aoneroom.com/"
        self.history = []
        self.text = ""

    def json(self):
        return self._d


def _setup_engine(monkeypatch, web_streams, native_streams, native_counter):
    eng = _engine()

    class Sess:
        def get(self, url, headers=None, timeout=None):
            if "/subject/play" in url:
                return _Resp(200, {"data": {"streams": web_streams}})
            return _Resp(404)

    def fake_api(method, path, body_dict=None, use_token=True, retry_auth=True):
        if "play-info" in path:
            native_counter.append(path)
            return {"data": {"streams": native_streams}}
        return {"data": {}}

    eng.session = Sess()
    monkeypatch.setattr(eng, "api_request", fake_api)
    return eng


NATIVE_OK = [{"id": "n1", "url": "https://bcdnw.hakunaymatata.com/n.mp4?sign=a", "format": "MP4", "resolution": 720, "size": 300_000_000, "duration": 5000}]


def _web(url, **kw):
    d = {"id": "w1", "url": url, "format": "MP4", "resolution": 720, "size": 300_000_000, "duration": 5000}
    d.update(kw)
    return d


def test_web_empty_triggers_native(monkeypatch):
    calls = []
    eng = _setup_engine(monkeypatch, [], NATIVE_OK, calls)
    try:
        streams = eng.get_streams("101", detail_path="x", use_cache=False)
        assert calls and any("n.mp4" in s["url"] for s in streams)
    finally:
        api.MovieBoxEngine.reset_instance()


def test_web_only_stubs_triggers_native(monkeypatch):
    calls = []
    stub = _web("https://macdn.aoneroom.com/other/2026/10/10/80da52722ee7de7a4303290af6783424.mp4", size=820_000, duration=23)
    eng = _setup_engine(monkeypatch, [stub], NATIVE_OK, calls)
    try:
        streams = eng.get_streams("102", detail_path="x", use_cache=False)
        assert calls
        assert not any("80da5272" in s["url"] for s in streams)
        assert any("n.mp4" in s["url"] for s in streams)
    finally:
        api.MovieBoxEngine.reset_instance()


def test_web_expired_signed_urls_trigger_native_and_are_dropped(monkeypatch):
    calls = []
    expired = _web(f"https://bcdnxw.hakunaymatata.com/old.mp4?sign=s&exp={int(time.time()) - 60}")
    eng = _setup_engine(monkeypatch, [expired], NATIVE_OK, calls)
    try:
        streams = eng.get_streams("103", detail_path="x", use_cache=False)
        assert calls
        urls = [s["url"] for s in streams]
        assert not any("old.mp4" in u for u in urls)
        assert any("n.mp4" in u for u in urls)
    finally:
        api.MovieBoxEngine.reset_instance()


def test_valid_web_streams_skip_native(monkeypatch):
    calls = []
    good = _web(f"https://bcdnxw.hakunaymatata.com/ok.mp4?sign=s&exp={int(time.time()) + 600}")
    eng = _setup_engine(monkeypatch, [good], NATIVE_OK, calls)
    try:
        streams = eng.get_streams("104", detail_path="x", use_cache=False)
        assert calls == []
        assert [s["url"] for s in streams] == [good["url"]]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_cooldown_respected(monkeypatch):
    calls = []
    eng = _setup_engine(monkeypatch, [], NATIVE_OK, calls)
    try:
        eng._native_stub_cooldown_until = time.monotonic() + 60
        eng.get_streams("105", detail_path="x", use_cache=False)
        assert calls == []
    finally:
        api.MovieBoxEngine.reset_instance()


def test_native_region_block_respected(monkeypatch):
    calls = []
    eng = _setup_engine(monkeypatch, [], NATIVE_OK, calls)
    try:
        monkeypatch.setattr(eng, "_is_native_region_blocked", lambda: True)
        eng.get_streams("106", detail_path="x", use_cache=False)
        assert calls == []
    finally:
        api.MovieBoxEngine.reset_instance()


def test_resolution_time_budget_bounds_native(monkeypatch):
    calls = []
    eng = _setup_engine(monkeypatch, [], NATIVE_OK, calls)
    try:
        monkeypatch.setattr(api, "_web_stream_budget", lambda: 2)
        monkeypatch.setattr(api, "_upstream_timeout", lambda: 3)
        real = time.monotonic
        # Pretend the web phase already consumed the whole budget.
        base = real()
        ticks = {"n": 0}

        def fake_mono():
            ticks["n"] += 1
            return base if ticks["n"] <= 2 else base + 100.0

        monkeypatch.setattr(api.time, "monotonic", fake_mono)
        eng.get_streams("107", detail_path="x", use_cache=False)
        assert calls == []
    finally:
        api.MovieBoxEngine.reset_instance()


def test_unusable_reasons_and_opaque_not_claimed_valid():
    assert stream_expiry.candidate_unusable_reason({"url": ""}) == "empty_url"
    assert stream_expiry.candidate_unusable_reason({"url": "javascript:x"}) == "malformed_url"
    assert stream_expiry.candidate_unusable_reason({"url": "https://c/x/index.mpd"}) == "missing_signed_cookie"
    assert stream_expiry.candidate_unusable_reason({"url": "https://c/x.mp4?sign=opaque"}) is None
    assert stream_expiry.stream_expiry({"url": "https://c/x.mp4?sign=opaque"})[0] is None


# ---------------- force refresh ----------------

def _counting_engine(monkeypatch):
    eng = _engine()
    state = {"n": 0}

    def fake_uncached(self=None, **kw):
        state["n"] += 1
        streams = [_st(f"https://bcdnxw.hakunaymatata.com/v{state['n']}.mp4?sign=s")]
        eng_ = eng
        key = (kw["subject_id"], kw.get("season", 0), kw.get("episode", 0))
        with eng_._stream_cache_lock:
            eng_._stream_cache[key] = (time.monotonic() + 900, streams)
        return streams

    monkeypatch.setattr(eng, "_get_streams_uncached", lambda **kw: fake_uncached(**kw))
    return eng, state


def test_normal_requests_use_cache(monkeypatch):
    eng, state = _counting_engine(monkeypatch)
    try:
        a = eng.get_streams("201")
        b = eng.get_streams("201")
        assert state["n"] == 1 and a == b
    finally:
        api.MovieBoxEngine.reset_instance()


def test_force_refresh_bypasses_and_replaces_stale_cache(monkeypatch):
    eng, state = _counting_engine(monkeypatch)
    try:
        first = eng.get_streams("202")
        fresh = eng.get_streams("202", force_refresh=True)
        assert state["n"] == 2
        assert fresh[0]["url"] != first[0]["url"]
        # fresh entry replaced the stale one for subsequent normal lookups
        assert eng.get_streams("202")[0]["url"] == fresh[0]["url"]
        assert state["n"] == 2
    finally:
        api.MovieBoxEngine.reset_instance()


def test_force_refresh_not_served_through_inflight_normal_singleflight(monkeypatch):
    eng = _engine()
    try:
        release = threading.Event()
        started = threading.Event()
        calls = []

        def slow_uncached(**kw):
            calls.append(kw["use_cache"])
            if kw["use_cache"]:
                started.set()
                release.wait(2)
                return [_st("https://bcdnxw.hakunaymatata.com/stale.mp4?sign=s")]
            return [_st("https://bcdnxw.hakunaymatata.com/fresh.mp4?sign=s")]

        monkeypatch.setattr(eng, "_get_streams_uncached", slow_uncached)
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("normal", eng.get_streams("203")))
        t.start()
        assert started.wait(2)
        forced = eng.get_streams("203", force_refresh=True)
        release.set()
        t.join(3)
        assert "fresh.mp4" in forced[0]["url"]
        assert False in calls
    finally:
        api.MovieBoxEngine.reset_instance()


def test_repeated_force_refresh_is_throttled(monkeypatch):
    eng, state = _counting_engine(monkeypatch)
    try:
        eng.get_streams("204", force_refresh=True)
        for _ in range(10):
            eng.get_streams("204", force_refresh=True)
        # one forced upstream resolution; the rest are served from the refreshed cache
        assert state["n"] == 1
    finally:
        api.MovieBoxEngine.reset_instance()


def test_force_refresh_endpoint_auth_and_flag(monkeypatch):
    eng, state = _counting_engine(monkeypatch)
    try:
        monkeypatch.setattr(api, "_DEFAULT_ENGINE", eng)
        monkeypatch.setattr(api, "engine", eng)
        monkeypatch.setattr(eng, "get_playback_markers", lambda *a, **k: {"intro_start_ms": None, "intro_end_ms": None, "recap_start_ms": None, "recap_end_ms": None})
        monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
        monkeypatch.setenv("MOVIEBOX_API_KEY", "k")
        client = TestClient(api.app)
        assert client.get("/api/stream/301?force_refresh=true").status_code == 401
        assert state["n"] == 0
        h = {"X-API-Key": "k"}
        assert client.get("/api/stream/301", headers=h).status_code == 200
        assert client.get("/api/stream/301", headers=h).status_code == 200
        assert state["n"] == 1
        assert client.get("/api/stream/301?force_refresh=true", headers=h).status_code == 200
        assert state["n"] == 2
    finally:
        api.MovieBoxEngine.reset_instance()


def test_logs_never_contain_signed_url(monkeypatch, caplog):
    calls = []
    secret = "SECRETSIG123"
    expired = _web(f"https://bcdnxw.hakunaymatata.com/old.mp4?sign={secret}&exp={int(time.time()) - 60}", )
    eng = _setup_engine(monkeypatch, [expired], NATIVE_OK, calls)
    try:
        with caplog.at_level("INFO", logger="moviebox_api"):
            eng.get_streams("401", detail_path="x", use_cache=False)
        assert secret not in caplog.text
        assert "rejected" in caplog.text
    finally:
        api.MovieBoxEngine.reset_instance()
