from fastapi.testclient import TestClient

import api


def test_health_is_public_and_does_not_leak_proxy_details(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_API_KEY", "secret-client-key")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    client = TestClient(api.app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
    assert resp.headers.get("x-content-type-options") == "nosniff"


def test_diagnostics_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MOVIEBOX_ENABLE_DIAGNOSTICS", raising=False)
    monkeypatch.setenv("MOVIEBOX_API_KEY", "secret-client-key")
    client = TestClient(api.app)

    resp = client.get("/diagnostics/egress", headers={"X-API-Key": "secret-client-key"})
    assert resp.status_code == 404


def test_diagnostics_requires_admin_token_when_enabled(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_ENABLE_DIAGNOSTICS", "1")
    monkeypatch.delenv("MOVIEBOX_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    client = TestClient(api.app)

    # Fails closed if enabled without any admin/api token
    assert client.get("/diagnostics/egress").status_code == 403

    monkeypatch.setenv("MOVIEBOX_ADMIN_TOKEN", "admin-secret")
    assert client.get("/diagnostics/egress").status_code == 401
    assert client.get("/diagnostics/egress", headers={"X-API-Key": "wrong"}).status_code == 401

    ok = client.get("/diagnostics/egress", headers={"Authorization": "Bearer admin-secret"})
    assert ok.status_code == 200
    assert "proxy" in ok.json()


def test_api_key_protection_and_fail_closed(monkeypatch):
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.delenv("MOVIEBOX_API_KEY", raising=False)
    client = TestClient(api.app)

    assert client.get("/detail/123").status_code == 503

    monkeypatch.setenv("MOVIEBOX_API_KEY", "my-api-key")
    assert client.get("/detail/123").status_code == 401
    assert client.get("/search?q=avatar").status_code == 401
    assert client.get("/search?q=avatar", headers={"X-API-Key": "wrong"}).status_code == 401

    # With valid key, invalid subject_id should be rejected with 400
    assert client.get("/detail/not$valid", headers={"X-API-Key": "my-api-key"}).status_code == 400
    assert client.get("/episodes/bad;id", headers={"Authorization": "Bearer my-api-key"}).status_code == 400
