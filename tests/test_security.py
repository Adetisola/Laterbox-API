import json
import time

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

import api
import security


def _generate_rsa_jwk(kid: str = "test-kid-1"):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private_key.public_key()))
    public_jwk["kid"] = kid
    public_jwk["use"] = "sig"
    public_jwk["alg"] = "RS256"
    return private_key, public_jwk


def _mint_appcheck_token(
    private_key,
    kid: str = "test-kid-1",
    project_number: str = "936855916350",
    app_id: str = "1:936855916350:android:faef1568ffc100c3a4a66f",
    exp_offset: int = 3600,
    aud=None,
    iss: str = None,
) -> str:
    now = int(time.time())
    payload = {
        "sub": app_id,
        "aud": aud if aud is not None else [f"projects/{project_number}", "projects/laterbox-test"],
        "iss": iss if iss is not None else f"https://firebaseappcheck.googleapis.com/{project_number}",
        "iat": now,
        "exp": now + exp_offset,
    }
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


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
    monkeypatch.delenv("FIREBASE_PROJECT_NUMBER", raising=False)
    client = TestClient(api.app)

    assert client.get("/detail/123").status_code == 503

    monkeypatch.setenv("MOVIEBOX_API_KEY", "my-api-key")
    assert client.get("/detail/123").status_code == 401
    assert client.get("/search?q=avatar").status_code == 401
    assert client.get("/search?q=avatar", headers={"X-API-Key": "wrong"}).status_code == 401

    # With valid key, invalid subject_id should be rejected with 400 and emit Deprecation header
    bad_detail = client.get("/detail/not$valid", headers={"X-API-Key": "my-api-key"})
    assert bad_detail.status_code == 400
    assert bad_detail.headers.get("deprecation") == "true"

    bad_ep = client.get("/episodes/bad;id", headers={"Authorization": "Bearer my-api-key"})
    assert bad_ep.status_code == 400
    assert bad_ep.headers.get("deprecation") == "true"

    website_header_ep = client.get("/episodes/bad;id", headers={"X-Laterbox-Api-Key": "my-api-key"})
    assert website_header_ep.status_code == 400
    assert website_header_ep.headers.get("deprecation") == "true"


def test_appcheck_verification_claims_and_jwks_caching(monkeypatch):
    security.reset_jwks_cache()
    priv1, jwk1 = _generate_rsa_jwk("kid-1")
    priv2, jwk2 = _generate_rsa_jwk("kid-2")
    fetch_count = {"n": 0}
    current_keys = [jwk1]

    def fake_fetch():
        fetch_count["n"] += 1
        return {"keys": list(current_keys)}

    monkeypatch.setattr(security, "_fetch_appcheck_jwks", fake_fetch)
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_REQUIRE_AUTH", "1")
    monkeypatch.setenv("MOVIEBOX_API_KEY", "legacy-key")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    eng = api.MovieBoxEngine.get_instance()
    monkeypatch.setattr(eng, "search", lambda query, page=1, per_page=20: {"query": query, "page": page, "results": []})

    client = TestClient(api.app)

    # 1. Valid App Check token -> 200 without Deprecation header; caches JWKS across calls
    valid_token = _mint_appcheck_token(priv1, kid="kid-1")
    r1 = client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": valid_token})
    assert r1.status_code == 200
    assert "deprecation" not in r1.headers
    r2 = client.get("/search?q=dune", headers={"X-Firebase-AppCheck": valid_token})
    assert r2.status_code == 200
    assert fetch_count["n"] == 1

    # 2. Expired token -> 401
    expired = _mint_appcheck_token(priv1, kid="kid-1", exp_offset=-120)
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": expired}).status_code == 401

    # 3. Wrong audience -> 401
    wrong_aud = _mint_appcheck_token(priv1, kid="kid-1", aud=["projects/111111111"])
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": wrong_aud}).status_code == 401

    # 4. Wrong issuer -> 401
    wrong_iss = _mint_appcheck_token(priv1, kid="kid-1", iss="https://firebaseappcheck.googleapis.com/111111111")
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": wrong_iss}).status_code == 401

    # 5. Disallowed app ID -> 401
    wrong_app = _mint_appcheck_token(priv1, kid="kid-1", app_id="1:936855916350:android:otherapp")
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": wrong_app}).status_code == 401

    # 5b. Invalid signature (wrong private key for known kid) -> 401
    wrong_priv, _ = _generate_rsa_jwk("kid-1")
    bad_sig = _mint_appcheck_token(wrong_priv, kid="kid-1")
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": bad_sig}).status_code == 401

    # 5c. Malformed token & non-RS256 algorithm -> 401
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": "not-a-jwt"}).status_code == 401
    hs_token = jwt.encode({"sub": "1:936855916350:android:faef1568ffc100c3a4a66f"}, "secret", algorithm="HS256", headers={"kid": "kid-1"})
    assert client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": hs_token}).status_code == 401

    # 6. Key rotation: unknown kid forces JWKS refresh once past min-refresh window
    current_keys.append(jwk2)
    security._jwks_fetched_at -= 120.0
    rotated_token = _mint_appcheck_token(priv2, kid="kid-2")
    r_rot = client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": rotated_token})
    assert r_rot.status_code == 200
    assert fetch_count["n"] == 2

    # 7. Diagnostics strictly rejects App Check token and still requires admin key
    monkeypatch.setenv("MOVIEBOX_ENABLE_DIAGNOSTICS", "1")
    monkeypatch.setenv("MOVIEBOX_ADMIN_TOKEN", "admin-only-token")
    assert client.get("/diagnostics/egress", headers={"X-Firebase-AppCheck": valid_token}).status_code == 401
    assert client.get("/diagnostics/egress", headers={"X-API-Key": "admin-only-token"}).status_code == 200


def test_dual_accept_legacy_deprecation_and_strict_appcheck_cutover(monkeypatch):
    security.reset_jwks_cache()
    priv1, jwk1 = _generate_rsa_jwk("kid-cutover")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk1]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv(
        "MOVIEBOX_APPCHECK_ALLOWED_APP_IDS",
        "1:936855916350:android:faef1568ffc100c3a4a66f",
    )
    monkeypatch.setenv("MOVIEBOX_API_KEY", "legacy-secret")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")
    monkeypatch.delenv("MOVIEBOX_REQUIRE_APPCHECK", raising=False)
    eng = api.MovieBoxEngine.get_instance()
    monkeypatch.setattr(eng, "search", lambda query, page=1, per_page=20: {"query": query, "page": page, "results": []})

    client = TestClient(api.app)

    # Neither App Check nor legacy key -> 401
    assert client.get("/search?q=avatar").status_code == 401

    # Dual-accept accepts legacy X-API-Key with Deprecation header
    legacy_resp = client.get("/search?q=avatar", headers={"X-API-Key": "legacy-secret"})
    assert legacy_resp.status_code == 200
    assert legacy_resp.headers.get("deprecation") == "true"

    # Strict App Check cutover rejects legacy X-API-Key and missing token while allowing valid App Check
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    assert client.get("/search?q=avatar").status_code == 401
    assert client.get("/search?q=avatar", headers={"X-API-Key": "legacy-secret"}).status_code == 401

    valid_token = _mint_appcheck_token(priv1, kid="kid-cutover")
    strict_ok = client.get("/search?q=avatar", headers={"X-Firebase-AppCheck": valid_token})
    assert strict_ok.status_code == 200
    assert "deprecation" not in strict_ok.headers

