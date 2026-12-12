from fastapi.testclient import TestClient
import api, security

PROTECTED = ["/home", "/movies", "/tv-series", "/detail/1", "/episodes/1", "/staff/1",
             "/api/stream/1", "/api/stream/1/captions", "/search"]


def test_no_shared_cdn_policy_for_any_path():
    for p in PROTECTED:
        assert not api._cdn_cacheable_path(p)


def test_no_public_cdn_header_even_with_auth_override():
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    try:
        c = TestClient(api.app)
        for p in ["/health", "/home", "/movies", "/tv-series", "/detail/1", "/episodes/1", "/staff/1"]:
            r = c.get(p)
            assert "vercel-cdn-cache-control" not in r.headers
            assert "public" not in r.headers.get("cache-control", "")
    finally:
        api.app.dependency_overrides.clear()


def test_protected_routes_still_require_auth(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "test-key")
    c = TestClient(api.app)
    for p in ["/home", "/movies", "/tv-series", "/detail/1", "/episodes/1", "/api/stream/1"]:
        r = c.get(p)
        assert r.status_code == 401
        assert "vercel-cdn-cache-control" not in r.headers
