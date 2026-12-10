from fastapi.testclient import TestClient
import api, security


def _client(monkeypatch):
    api.app.dependency_overrides[security.require_api_auth] = lambda: None
    return TestClient(api.app)


def test_cdn_header_only_on_catalogue_200(monkeypatch):
    c = _client(monkeypatch)
    try:
        r = c.get("/health")
        assert "vercel-cdn-cache-control" not in r.headers
    finally:
        api.app.dependency_overrides.clear()


def test_cdn_path_matcher():
    assert api._cdn_cacheable_path("/home") and api._cdn_cacheable_path("/detail/123")
    assert not api._cdn_cacheable_path("/api/stream/1/captions")
    assert not api._cdn_cacheable_path("/search")
