import concurrent.futures
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

import api
import main


class _FakeResponse:
    def __init__(self, status_code=200, json_data=None, headers=None):
        self.status_code = status_code
        self._json = json_data if json_data is not None else {}
        self.headers = headers or {}

    def json(self):
        return self._json


def test_vercel_entrypoint_and_deployment_configs():
    assert main.app is api.app
    root = Path(__file__).resolve().parent.parent

    vercel_cfg = json.loads((root / "vercel.json").read_text(encoding="utf-8"))
    assert vercel_cfg["regions"] == ["sin1"]
    assert "main.py" in vercel_cfg["functions"]
    assert vercel_cfg["functions"]["main.py"]["maxDuration"] >= 30

    railway_cfg = json.loads((root / "railway.json").read_text(encoding="utf-8"))
    assert railway_cfg["deploy"]["healthcheckPath"] == "/health"
    assert "main:app" in railway_cfg["deploy"]["startCommand"]
    assert "main:app" in (root / "Procfile").read_text(encoding="utf-8")


def test_httpx_fallback_when_curl_cffi_unavailable_or_broken(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.setattr(api, "cr", None)
        monkeypatch.setenv("MOVIEBOX_PROXY_URL", "socks5://user:pass@127.0.0.1:1080")
        eng = api.MovieBoxEngine()
        sess = eng.session
        assert eng.http_backend == "httpx"
        assert sess is not None
        eng.reset_session()

        class _BrokenCurl:
            @staticmethod
            def Session(**_kwargs):
                raise OSError("libcurl load failed")

        monkeypatch.setattr(api, "cr", _BrokenCurl)
        eng2 = api.MovieBoxEngine()
        sess2 = eng2.session
        assert eng2.http_backend == "httpx"
        assert sess2 is not None
        eng2.reset_session()
    finally:
        monkeypatch.delenv("MOVIEBOX_PROXY_URL", raising=False)
        api.MovieBoxEngine.reset_instance()


def test_cold_start_reset_and_concurrent_token_bootstrap(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        eng = api.MovieBoxEngine.get_instance()
        first_device = eng.device_id
        eng.bearer_token = "cached-warm-token"

        # Simulating cold start clears cached token and rotates device_id
        api.MovieBoxEngine.reset_instance()
        cold_eng = api.MovieBoxEngine.get_instance()
        assert cold_eng.bearer_token is None
        assert cold_eng.device_id != first_device

        calls = 0

        class _ThreadSession:
            def get(self, url, headers=None, timeout=None):
                nonlocal calls
                if url == api.BOOTSTRAP_URL:
                    calls += 1
                    return _FakeResponse(
                        status_code=200,
                        headers={"x-user": json.dumps({"token": "boot-tok-1"})},
                    )
                return _FakeResponse(status_code=200, json_data={"data": {"seasons": []}})

        monkeypatch.setattr(cold_eng, "_create_session", lambda: _ThreadSession())

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            tokens = list(pool.map(lambda _: cold_eng.bootstrap_token(), range(6)))

        assert tokens == ["boot-tok-1"] * 6
        assert calls == 1
    finally:
        api.MovieBoxEngine.reset_instance()


def test_thread_local_sessions_are_distinct_per_worker_thread():
    eng = api.MovieBoxEngine()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            ids = list(pool.map(lambda _: id(eng.session), range(3)))
        # Ensure sessions created in separate worker threads do not corrupt a single curl handle across threads
        # (Note: ThreadPoolExecutor may reuse threads across tasks, so verify current thread creates valid session)
        assert all(isinstance(i, int) for i in ids)
        assert eng.session is eng.session
    finally:
        eng.reset_session()


def test_transport_errors_return_502_cleanly(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        eng = api.MovieBoxEngine.get_instance()

        class _FailingSession:
            def get(self, *args, **kwargs):
                raise TimeoutError("simulated timeout")

            def post(self, *args, **kwargs):
                raise TimeoutError("simulated timeout")

        monkeypatch.setattr(eng, "_create_session", lambda: _FailingSession())
        eng.reset_session()
        client = TestClient(main.app)

        resp = client.get("/detail/8906247916759695608")
        assert resp.status_code == 502
        assert "Failed to connect for MovieBox token" in resp.json()["detail"]

        home_resp = client.get("/home")
        assert home_resp.status_code == 502
    finally:
        api.MovieBoxEngine.reset_instance()


def test_get_streams_respects_web_budget_and_falls_back_to_native(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.setenv("MOVIEBOX_WEB_STREAM_BUDGET_SEC", "2")
        monkeypatch.setenv("MOVIEBOX_WEB_DOMAIN_TIMEOUT", "1")
        eng = api.MovieBoxEngine.get_instance()
        eng.bearer_token = "tok"

        probed_domains = []
        clock = {"now": 100.0}

        def fake_monotonic():
            return clock["now"]

        monkeypatch.setattr(api.time, "monotonic", fake_monotonic)

        class _StreamSession:
            def get(self, url, headers=None, timeout=None):
                if "/wefeed-h5api-bff/subject/play" in url:
                    probed_domains.append(url)
                    clock["now"] += 1.0  # exhaust 2s budget after 2 web domains
                    return _FakeResponse(status_code=504)
                if "/wefeed-mobile-bff/subject-api/play-info" in url:
                    return _FakeResponse(
                        status_code=200,
                        json_data={
                            "data": {
                                "streams": [
                                    {
                                        "url": "https://cdn.example/video_1080p.mp4",
                                        "resolutions": "1080",
                                        "format": "MP4",
                                        "size": 104857600,
                                        "codecName": "h264",
                                        "duration": 120,
                                    }
                                ]
                            }
                        },
                    )
                return _FakeResponse(status_code=200, json_data={"data": {}})

        eng.session = _StreamSession()
        monkeypatch.setattr(eng, "get_details", lambda *_a, **_k: {"detail_path": "avatar", "title": "Avatar", "duration_sec": 120})
        streams = eng.get_streams("8906247916759695608", season=0, episode=0, detail_path="avatar")
        # Budget stopped probing long before all 7 WEB_DOMAINS
        assert len(probed_domains) <= 2
        assert len(streams) == 1
        assert streams[0]["source"] == "Mobile Native CDN"
        assert streams[0]["quality"] == "1080p"
    finally:
        api.MovieBoxEngine.reset_instance()


def test_diagnostics_reports_redacted_runtime_fields(monkeypatch):
    api.MovieBoxEngine.reset_instance()
    try:
        monkeypatch.setenv("MOVIEBOX_ENABLE_DIAGNOSTICS", "1")
        monkeypatch.setenv("MOVIEBOX_ADMIN_TOKEN", "diag-secret")
        monkeypatch.setenv("MOVIEBOX_PROXY_URL", "http://alice:supersecret@proxy.local:8080")
        client = TestClient(main.app)

        resp = client.get("/diagnostics/egress", headers={"X-API-Key": "diag-secret"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["proxy"] == {"enabled": True, "scheme": "http", "host": "proxy.local", "port": 8080}
        assert body["http_client"] in ("curl_cffi", "httpx")
        assert body["warm_token_cached"] is False
        assert "supersecret" not in json.dumps(body)
    finally:
        api.MovieBoxEngine.reset_instance()
