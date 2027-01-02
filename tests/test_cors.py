import api
import security
from tests.test_support import make_test_client

SITE_CUSTOM = "https://laterbox.xyz"
SITE_WWW = "https://www.laterbox.xyz"
ADMIN_CUSTOM = "https://admin.laterbox.xyz"
SITE = "https://laterbox-website.vercel.app"
CONTROL_CENTRE = "https://laterbox-control-centre.vercel.app"
DEFAULT_ORIGINS = [SITE_CUSTOM, SITE_WWW, ADMIN_CUSTOM, SITE, CONTROL_CENTRE]
EVIL = "https://evil.example"


def test_origin_parsing_never_yields_wildcard(monkeypatch):
    monkeypatch.delenv("MOVIEBOX_CORS_DEV_ORIGINS", raising=False)
    monkeypatch.delenv("MOVIEBOX_CORS_ORIGINS", raising=False)
    assert security.get_cors_origins() == DEFAULT_ORIGINS

    monkeypatch.setenv("MOVIEBOX_CORS_ORIGINS", "*")
    assert security.get_cors_origins() == DEFAULT_ORIGINS

    monkeypatch.setenv("MOVIEBOX_CORS_ORIGINS", "https://a.example/, *, https://*.b.example")
    assert security.get_cors_origins() == ["https://a.example"]


def test_dev_origins_are_opt_in_and_separate(monkeypatch):
    monkeypatch.delenv("MOVIEBOX_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("MOVIEBOX_CORS_DEV_ORIGINS", raising=False)
    assert "http://localhost:3000" not in security.get_cors_origins()
    monkeypatch.setenv("MOVIEBOX_CORS_DEV_ORIGINS", "http://localhost:3000")
    assert security.get_cors_origins() == [*DEFAULT_ORIGINS, "http://localhost:3000"]


def test_preflight_allowed_origin_for_website_routes():
    client = make_test_client(api.app)
    for origin in DEFAULT_ORIGINS:
        for path in ("/home", "/search", "/detail/123"):
            resp = client.options(
                path,
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "authorization,content-type,x-api-key,x-firebase-appcheck",
                },
            )
            assert resp.status_code == 200, (origin, path)
            assert resp.headers["access-control-allow-origin"] == origin
            assert "GET" in resp.headers["access-control-allow-methods"]
            allowed = resp.headers["access-control-allow-headers"].lower()
            for h in ("authorization", "content-type", "x-api-key", "x-firebase-appcheck"):
                assert h in allowed
            assert "access-control-allow-credentials" not in resp.headers


def test_preflight_control_centre_admin_routes_and_session_header():
    client = make_test_client(api.app)
    for path, method in (
        ("/config/v1/admin/overview", "GET"),
        ("/config/v1/admin/publish", "POST"),
        ("/config/v1/admin/draft", "PUT"),
    ):
        resp = client.options(
            path,
            headers={
                "Origin": CONTROL_CENTRE,
                "Access-Control-Request-Method": method,
                "Access-Control-Request-Headers": "authorization,content-type,x-firebase-session",
            },
        )
        assert resp.status_code == 200, (path, method)
        assert resp.headers["access-control-allow-origin"] == CONTROL_CENTRE
        assert method in resp.headers["access-control-allow-methods"]
        allowed = resp.headers["access-control-allow-headers"].lower()
        assert "x-firebase-session" in allowed
        assert "authorization" in allowed
        assert "content-type" in allowed
        assert "access-control-allow-credentials" not in resp.headers


def test_preflight_post_allowed():
    resp = make_test_client(api.app).options(
        "/movies/metadata/runtimes",
        headers={"Origin": SITE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"},
    )
    assert resp.status_code == 200
    assert "POST" in resp.headers["access-control-allow-methods"]


def test_preflight_untrusted_origin_rejected():
    client = make_test_client(api.app)
    for bad_origin in (
        EVIL,
        "http://laterbox.xyz",
        "https://laterbox.xyz.evil.example",
        "http://laterbox-control-centre.vercel.app",
        "https://laterbox-control-centre.vercel.app.evil.example",
        "https://laterbox-website.vercel.app.evil.example",
    ):
        resp = client.options(
            "/config/v1/admin/overview",
            headers={"Origin": bad_origin, "Access-Control-Request-Method": "GET"},
        )
        assert resp.status_code == 400, bad_origin
        assert "access-control-allow-origin" not in resp.headers


def test_success_response_has_cors_only_for_trusted_origin():
    client = make_test_client(api.app)
    for origin in DEFAULT_ORIGINS:
        ok = client.get("/health", headers={"Origin": origin})
        assert ok.status_code == 200
        assert ok.headers["access-control-allow-origin"] == origin
    bad = client.get("/health", headers={"Origin": EVIL})
    assert "access-control-allow-origin" not in bad.headers


def test_error_response_has_cors_and_auth_still_enforced(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "my-api-key")
    client = make_test_client(api.app)

    for origin in DEFAULT_ORIGINS:
        for path in ("/home", "/search?q=avatar"):
            denied = client.get(path, headers={"Origin": origin})
            assert denied.status_code == 401
            assert denied.headers["access-control-allow-origin"] == origin

            # CORS headers never substitute for credentials
            evil = client.get(path, headers={"Origin": EVIL})
            assert evil.status_code == 401
            assert "access-control-allow-origin" not in evil.headers

        # Preflight itself carries no data and must not be gated by auth
        pre = client.options("/home", headers={"Origin": origin, "Access-Control-Request-Method": "GET"})
        assert pre.status_code == 200


def test_android_style_requests_without_origin_unaffected(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "my-api-key")
    client = make_test_client(api.app)
    resp = client.get("/detail/not$valid", headers={"X-API-Key": "my-api-key"})
    assert resp.status_code == 400  # auth passed; no Origin header needed
    assert "access-control-allow-origin" not in resp.headers
    assert client.get("/health").status_code == 200
