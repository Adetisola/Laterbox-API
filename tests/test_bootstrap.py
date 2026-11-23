import json
import logging

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import api
import main


class _FakeResp:
    def __init__(
        self,
        status_code=200,
        headers=None,
        json_data=None,
        url="",
        history=None,
    ):
        self.status_code = status_code
        self.headers = headers or {}
        self._json = json_data if json_data is not None else {}
        self.url = url
        self.history = history or []

    def json(self):
        return self._json


def _fresh_engine():
    api.MovieBoxEngine.reset_instance()
    return api.MovieBoxEngine.get_instance()


def test_bootstrap_primary_valid_x_user_and_cached_reuse(monkeypatch):
    eng = _fresh_engine()
    try:
        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "X-User": json.dumps({"token": "tok-primary-1"})},
                )

        eng.session = _Sess()
        assert eng.bootstrap_token() == "tok-primary-1"
        assert eng.bootstrap_token() == "tok-primary-1"
        assert calls == [api.BOOTSTRAP_URL]
        assert eng._active_bootstrap_strategy == "primary"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_missing_x_user_falls_back_to_h5(monkeypatch):
    eng = _fresh_engine()
    try:
        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                if url == api.BOOTSTRAP_URL:
                    return _FakeResp(status_code=200, url=url, headers={"Content-Type": "application/json"})
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "tok-h5-1"})},
                )

        eng.session = _Sess()
        assert eng.bootstrap_token() == "tok-h5-1"
        assert calls == [api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]
        assert eng._active_bootstrap_strategy == "h5_fallback"
        assert eng._last_bootstrap_outcome == "h5_fallback_ok"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_malformed_x_user_json_and_empty_token(monkeypatch):
    eng = _fresh_engine()
    try:
        class _MalformedBoth:
            def get(self, url, headers=None, timeout=None):
                return _FakeResp(status_code=200, url=url, headers={"x-user": "{bad-json"})

        eng.session = _MalformedBoth()
        with pytest.raises(HTTPException) as exc1:
            eng.bootstrap_token()
        assert exc1.value.status_code == 502
        assert "Invalid token payload" in exc1.value.detail

        class _EmptyBoth:
            def get(self, url, headers=None, timeout=None):
                return _FakeResp(status_code=200, url=url, headers={"x-user": json.dumps({"token": "   "})})

        eng.session = _EmptyBoth()
        with pytest.raises(HTTPException) as exc2:
            eng.bootstrap_token(force=True)
        assert exc2.value.status_code == 502
        assert "Empty token" in exc2.value.detail
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_upstream_403_falls_back_without_retrying_primary(monkeypatch):
    eng = _fresh_engine()
    try:
        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                if url == api.BOOTSTRAP_URL:
                    return _FakeResp(
                        status_code=403,
                        url=url,
                        headers={"Content-Type": "application/json"},
                        json_data={"code": 403, "reason": "FORBIDDEN"},
                    )
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "tok-h5-403"})},
                )

        eng.session = _Sess()
        assert eng.bootstrap_token() == "tok-h5-403"
        # Primary 403 must not be retried blindly
        assert calls == [api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_upstream_429_respects_retry_after_and_avoids_hammering(monkeypatch):
    eng = _fresh_engine()
    try:
        sleeps = []
        monkeypatch.setattr(api.time, "sleep", lambda sec: sleeps.append(sec))

        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                return _FakeResp(
                    status_code=429,
                    url=url,
                    headers={"Retry-After": "1.5", "Content-Type": "application/json"},
                )

        eng.session = _Sess()
        with pytest.raises(HTTPException) as exc:
            eng.bootstrap_token()
        assert exc.value.status_code == 503
        assert exc.value.headers.get("Retry-After") == "2"
        assert calls == [api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]
        assert sleeps == [1.5]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_upstream_5xx_retries_once_then_falls_back(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setattr(api.time, "sleep", lambda _s: None)
        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                if url == api.BOOTSTRAP_URL:
                    return _FakeResp(status_code=503, url=url, headers={"Content-Type": "text/plain"})
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "tok-h5-5xx"})},
                )

        eng.session = _Sess()
        assert eng.bootstrap_token() == "tok-h5-5xx"
        assert calls == [api.BOOTSTRAP_URL, api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_redirect_or_html_challenge_triggers_fallback(monkeypatch):
    eng = _fresh_engine()
    try:
        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                if url == api.BOOTSTRAP_URL:
                    return _FakeResp(
                        status_code=200,
                        url="https://challenge.example.com/verify",
                        history=[object()],
                        headers={"Content-Type": "text/html; charset=utf-8"},
                    )
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "tok-h5-chal"})},
                )

        eng.session = _Sess()
        assert eng.bootstrap_token() == "tok-h5-chal"
        assert calls == [api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_transport_failures_reset_session_and_fallback(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setattr(api.time, "sleep", lambda _s: None)
        calls = []

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                if url == api.BOOTSTRAP_URL:
                    raise TimeoutError("connect timed out")
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "tok-h5-net"})},
                )

        monkeypatch.setattr(eng, "_create_session", lambda: _Sess())
        eng.reset_session()
        assert eng.bootstrap_token() == "tok-h5-net"
        assert calls == [api.BOOTSTRAP_URL, api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_bootstrap_strategy_cache_and_periodic_primary_recovery(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setenv("MOVIEBOX_BOOTSTRAP_FALLBACK_TTL_SEC", "60")
        clock = {"now": 1000.0}
        monkeypatch.setattr(api.time, "monotonic", lambda: clock["now"])

        calls = []
        primary_recovered = {"ok": False}

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                calls.append(url)
                if url == api.BOOTSTRAP_URL:
                    if primary_recovered["ok"]:
                        return _FakeResp(
                            status_code=200,
                            url=url,
                            headers={"x-user": json.dumps({"token": "tok-prim-rec"})},
                        )
                    return _FakeResp(status_code=403, url=url)
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"x-user": json.dumps({"token": "tok-h5-cached"})},
                )

        eng.session = _Sess()
        # 1. Primary 403 -> switches to h5_fallback
        assert eng.bootstrap_token() == "tok-h5-cached"
        assert calls == [api.BOOTSTRAP_URL, api.H5_BOOTSTRAP_URL]

        # 2. Force refresh within TTL uses h5_fallback directly without hitting failing primary
        calls.clear()
        assert eng.bootstrap_token(force=True, stale_token="tok-h5-cached") == "tok-h5-cached"
        assert calls == [api.H5_BOOTSTRAP_URL]

        # 3. After TTL expires, periodic recovery tries primary again and restores it
        calls.clear()
        primary_recovered["ok"] = True
        clock["now"] += 61.0
        assert eng.bootstrap_token(force=True, stale_token="tok-h5-cached") == "tok-prim-rec"
        assert calls == [api.BOOTSTRAP_URL]
        assert eng._active_bootstrap_strategy == "primary"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_api_request_refreshes_expired_token_once_without_loop_and_redacts_logs(monkeypatch, caplog):
    eng = _fresh_engine()
    try:
        caplog.set_level(logging.INFO)
        eng.bearer_token = "stale-secret-token-xyz"
        bootstrap_calls = 0
        api_calls = 0

        class _Sess:
            def get(self, url, headers=None, timeout=None):
                nonlocal bootstrap_calls, api_calls
                if url == api.BOOTSTRAP_URL:
                    bootstrap_calls += 1
                    return _FakeResp(
                        status_code=200,
                        url=url,
                        headers={"x-user": json.dumps({"token": "fresh-secret-token-999"})},
                    )
                api_calls += 1
                # Always return 401 to verify retry_auth stops after 1 refresh
                return _FakeResp(status_code=401, url=url)

        eng.session = _Sess()
        with pytest.raises(HTTPException) as exc:
            eng.api_request("GET", "/wefeed-mobile-bff/subject-api/play-info?subjectId=123")

        assert exc.value.status_code == 502
        assert bootstrap_calls == 1
        assert api_calls == 2
        assert "fresh-secret-token-999" not in caplog.text
        assert "stale-secret-token-xyz" not in caplog.text
        assert "fresh-secret-token-999" not in exc.value.detail
    finally:
        api.MovieBoxEngine.reset_instance()


def test_appcheck_auth_failures_stay_401_distinct_from_upstream_502(monkeypatch):
    eng = _fresh_engine()
    try:
        monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
        monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
        client = TestClient(main.app)

        # Missing auth -> 401 from security layer
        assert client.get("/api/stream/8906247916759695608").status_code == 401

        # Authenticated request where upstream bootstrap fails -> 502 (not 401/403)
        class _BlockedSess:
            def get(self, url, headers=None, timeout=None):
                return _FakeResp(status_code=403, url=url)

        monkeypatch.setattr(eng, "_create_session", lambda: _BlockedSess())
        eng.reset_session()
        resp = client.get(
            "/api/stream/8906247916759695608",
            headers={"X-API-Key": "test-key"},
        )
        assert resp.status_code == 502
        assert "Failed to bootstrap MovieBox token" in resp.json()["detail"]
    finally:
        api.MovieBoxEngine.reset_instance()


def test_search_falls_back_to_h5_when_native_api_returns_403_and_refreshes_token(monkeypatch):
    eng = _fresh_engine()
    try:
        eng.bearer_token = "stale-h5-token"
        calls = []

        class _SearchSess:
            def get(self, url, headers=None, timeout=None):
                calls.append(("GET", url))
                if url == api.BOOTSTRAP_URL:
                    return _FakeResp(status_code=403, url=url)
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "fresh-h5-token"})},
                )

            def post(self, url, headers=None, data=None, json=None, timeout=None):
                calls.append(("POST", url, (headers or {}).get("Authorization")))
                if api.NATIVE_API_BASE in url:
                    return _FakeResp(
                        status_code=403,
                        url=url,
                        json_data={"code": 403, "reason": "FORBIDDEN", "message": "Service not available in current region"},
                    )
                if (headers or {}).get("Authorization") == "Bearer stale-h5-token":
                    return _FakeResp(
                        status_code=400,
                        url=url,
                        json_data={"code": 400, "reason": "PARAMS_ERROR", "message": "invalid token"},
                    )
                return _FakeResp(
                    status_code=200,
                    url=url,
                    json_data={
                        "code": 0,
                        "data": {
                            "items": [
                                {
                                    "subjectId": "6391474290696802080",
                                    "subjectType": 1,
                                    "title": "Inception",
                                    "releaseDate": "2010-07-16",
                                    "duration": 8880,
                                    "imdbRatingValue": "8.8",
                                    "genre": "Action,Sci-Fi",
                                    "countryName": "United States",
                                    "detailPath": "inception-2010",
                                    "cover": {"url": "https://cdn.example/inception.jpg"},
                                }
                            ]
                        },
                    },
                )

        # Ensure _FakeResp supports .text for invalid token detection
        _FakeResp.text = "invalid token"
        eng.session = _SearchSess()
        items = eng.search("Inception", page=1, per_page=5)
        assert len(items) == 1
        assert items[0]["subject_id"] == "6391474290696802080"
        assert items[0]["title"] == "Inception"
        assert items[0]["type"] == "Movie"
        assert any(c[0] == "POST" and f"{api.API_BASE}/subject/search" in c[1] for c in calls)
        assert calls[-1][2] == "Bearer fresh-h5-token"
    finally:
        if hasattr(_FakeResp, "text"):
            delattr(_FakeResp, "text")
        api.MovieBoxEngine.reset_instance()


def test_curl_cffi_transport_failure_fails_over_to_httpx(monkeypatch):
    eng = _fresh_engine()
    try:
        class _FakeCurlSession:
            __module__ = "curl_cffi.requests.session"

            def get(self, url, headers=None, timeout=None):
                raise RuntimeError("curl: (6) Timeout while contacting DNS servers")

            def close(self):
                pass

        class _FakeHttpxSession:
            def get(self, url, headers=None, timeout=None):
                return _FakeResp(
                    status_code=200,
                    url=url,
                    headers={"Content-Type": "application/json", "x-user": json.dumps({"token": "httpx-tok"})},
                )

        eng.http_backend = "curl_cffi"
        eng.session = _FakeCurlSession()
        monkeypatch.setattr(eng, "_create_httpx_session", lambda timeout=None: _FakeHttpxSession())

        resp = eng._http_get(api.H5_BOOTSTRAP_URL, timeout=10)
        assert resp.status_code == 200
        assert eng._prefer_httpx is True
    finally:
        api.MovieBoxEngine.reset_instance()


def test_web_domains_prioritizes_h5_api_first():
    assert api.WEB_DOMAINS[0] == "https://h5-api.aoneroom.com"

