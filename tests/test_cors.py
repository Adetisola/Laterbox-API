from fastapi.testclient import TestClient

import api
import security

SITE = "https://laterbox-website.vercel.app"
EVIL = "https://evil.example"


def test_origin_parsing_never_yields_wildcard(monkeypatch):
    monkeypatch.delenv("MOVIEBOX_CORS_DEV_ORIGINS", raising=False)
    monkeypatch.delenv("MOVIEBOX_CORS_ORIGINS", raising=False)
    assert security.get_cors_origins() == [SITE]

    monkeypatch.setenv("MOVIEBOX_CORS_ORIGINS", "*")
    assert security.get_cors_origins() == [SITE]

    monkeypatch.setenv("MOVIEBOX_CORS_ORIGINS", "https://a.example/, *, https://*.b.example")
    assert security.get_cors_origins() == ["https://a.example"]


def test_dev_origins_are_opt_in_and_separate(monkeypatch):
    monkeypatch.delenv("MOVIEBOX_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("MOVIEBOX_CORS_DEV_ORIGINS", raising=False)
    assert "http://localhost:3000" not in security.get_cors_origins()
    monkeypatch.setenv("MOVIEBOX_CORS_DEV_ORIGINS", "http://localhost:3000")
    assert security.get_cors_origins() == [SITE, "http://localhost:3000"]


def test_preflight_allowed_origin_for_website_routes():
    client = TestClient(api.app)
    for path in ("/home", "/search", "/detail/123"):
        resp = client.options(
            path,
            headers={
                "Origin": SITE,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "authorization,content-type,x-api-key,x-firebase-appcheck",
            },
        )
        assert resp.status_code == 200, path
        assert resp.headers["access-control-allow-origin"] == SITE
        assert "GET" in resp.headers["access-control-allow-methods"]
        allowed = resp.headers["access-control-allow-headers"].lower()
        for h in ("authorization", "content-type", "x-api-key", "x-firebase-appcheck"):
            assert h in allowed
        assert "access-control-allow-credentials" not in resp.headers


def test_preflight_post_allowed():
    resp = TestClient(api.app).options(
        "/movies/metadata/runtimes",
        headers={"Origin": SITE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"},
    )
    assert resp.status_code == 200
    assert "POST" in resp.headers["access-control-allow-methods"]


def test_preflight_untrusted_origin_rejected():
    resp = TestClient(api.app).options(
        "/home", headers={"Origin": EVIL, "Access-Control-Request-Method": "GET"}
    )
    assert resp.status_code == 400
    assert "access-control-allow-origin" not in resp.headers


def test_success_response_has_cors_only_for_trusted_origin():
    client = TestClient(api.app)
    ok = client.get("/health", headers={"Origin": SITE})
    assert ok.status_code == 200
    assert ok.headers["access-control-allow-origin"] == SITE
    bad = client.get("/health", headers={"Origin": EVIL})
    assert "access-control-allow-origin" not in bad.headers


def test_error_response_has_cors_and_auth_still_enforced(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "my-api-key")
    client = TestClient(api.app)

    for path in ("/home", "/search?q=avatar"):
        denied = client.get(path, headers={"Origin": SITE})
        assert denied.status_code == 401
        assert denied.headers["access-control-allow-origin"] == SITE

        # CORS headers never substitute for credentials
        evil = client.get(path, headers={"Origin": EVIL})
        assert evil.status_code == 401
        assert "access-control-allow-origin" not in evil.headers

    # Preflight itself carries no data and must not be gated by auth
    pre = client.options("/home", headers={"Origin": SITE, "Access-Control-Request-Method": "GET"})
    assert pre.status_code == 200


def test_android_style_requests_without_origin_unaffected(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "my-api-key")
    client = TestClient(api.app)
    resp = client.get("/detail/not$valid", headers={"X-API-Key": "my-api-key"})
    assert resp.status_code == 400  # auth passed; no Origin header needed
    assert "access-control-allow-origin" not in resp.headers
    assert client.get("/health").status_code == 200
