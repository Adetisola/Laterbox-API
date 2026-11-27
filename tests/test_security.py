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
    assert strict_ok.headers.get("x-laterbox-auth-path") == "appcheck"
    assert "deprecation" not in strict_ok.headers


def test_firebase_guest_auth_allowlist_separation_and_error_classification(monkeypatch):
    security.reset_jwks_cache()
    security.reset_guest_rate_limits()
    priv1, jwk1 = _generate_rsa_jwk("kid-guest-sep")
    monkeypatch.setattr(security, "_fetch_appcheck_jwks", lambda: {"keys": [jwk1]})
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", "1")

    from config import auth as config_auth

    class _FakeExpiredError(Exception):
        pass

    class _FakeRevokedError(Exception):
        pass

    class _FakeInvalidError(Exception):
        pass

    class _FakeAuth:
        ExpiredIdTokenError = _FakeExpiredError
        RevokedIdTokenError = _FakeRevokedError
        UserDisabledError = _FakeRevokedError
        InvalidIdTokenError = _FakeInvalidError
        CertificateFetchError = RuntimeError

        @staticmethod
        def verify_id_token(token: str, app=None, check_revoked: bool = True):
            assert check_revoked is True
            if token == "guest-ok":
                return {"uid": "anon-uid-1", "sub": "anon-uid-1", "firebase": {"sign_in_provider": "anonymous"}}
            if token == "guest-expired":
                raise _FakeExpiredError("expired")
            if token == "guest-revoked":
                raise _FakeRevokedError("revoked")
            if token == "non-anon":
                return {"uid": "admin-or-user", "firebase": {"sign_in_provider": "password"}, "admin": True}
            raise _FakeInvalidError("bad token")

    monkeypatch.setattr(config_auth, "firebase_admin", object())
    monkeypatch.setattr(config_auth, "fb_auth", _FakeAuth)
    monkeypatch.setattr(config_auth, "get_firebase_app", lambda: object())

    from config import service as config_service
    from config.repository import InMemoryConfigRepository

    config_service.set_config_repository_for_testing(InMemoryConfigRepository())
    try:
        eng = api.MovieBoxEngine.get_instance()
        monkeypatch.setattr(eng, "search", lambda query, page=1, per_page=20: {"query": query, "page": page, "results": []})
        monkeypatch.setattr(eng, "get_details", lambda sid: {"id": sid, "title": "Sample"})
        monkeypatch.setattr(eng, "get_streams", lambda sid, season=0, episode=0, detail_path=None: [])
        monkeypatch.setattr(eng, "get_playback_markers", lambda sid, season=0, episode=0: {})

        client = TestClient(api.app)

        # Allowed endpoints succeed with firebase_guest header
        ok_search = client.get("/search?q=batman", headers={"X-Firebase-Auth": "guest-ok"})
        assert ok_search.status_code == 200
        assert ok_search.headers.get("x-laterbox-auth-path") == "firebase_guest"

        ok_cfg = client.get("/config/v1/published", headers={"X-Firebase-Auth": "guest-ok"})
        assert ok_cfg.status_code == 200
        assert ok_cfg.headers.get("x-laterbox-auth-path") == "firebase_guest"
    finally:
        config_service.set_config_repository_for_testing(None)

    ok_stream = client.get("/api/stream/12345", headers={"X-Firebase-Auth": "guest-ok"})
    assert ok_stream.status_code == 200

    # Restricted endpoints fail closed with 403 for guest tokens
    restricted_root = client.get("/", headers={"X-Firebase-Auth": "guest-ok"})
    assert restricted_root.status_code == 403
    assert restricted_root.json()["detail"]["code"] == "guest_endpoint_restricted"

    restricted_eval = client.post(
        "/ai/v1/capabilities/evaluate",
        json={"clientVersionCode": 70},
        headers={"X-Firebase-Auth": "guest-ok"},
    )
    assert restricted_eval.status_code == 403
    assert restricted_eval.json()["detail"]["code"] == "guest_endpoint_restricted"

    restricted_admin = client.get("/config/v1/admin/overview", headers={"X-Firebase-Auth": "guest-ok"})
    assert restricted_admin.status_code == 401  # admin requires admin session cookie/bearer

    # Bounded guest AI/TTS routes succeed with valid guest tokens while titles & action-result fail closed (403)
    guest_manifest = client.get("/ai/v1/capabilities/manifest", headers={"X-Firebase-Auth": "guest-ok"})
    assert guest_manifest.status_code == 200
    assert guest_manifest.headers.get("x-laterbox-auth-path") == "firebase_guest"
    assert guest_manifest.json()["manifestVersion"] == 3

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    guest_titles = client.post(
        "/ai/v1/titles/generate",
        json={"firstUserMessage": "Recommend a classic mystery movie"},
        headers={"X-Firebase-Auth": "guest-ok"},
    )
    assert guest_titles.status_code == 403
    assert guest_titles.json()["detail"]["code"] == "guest_endpoint_restricted"

    guest_action = client.post(
        "/ai/v1/chat/action-result",
        json={
            "conversationId": "conv-guest-1",
            "actionType": "OPEN_MOVIES_HOME",
            "status": "executed",
            "detail": "Opened Movies & TV",
        },
        headers={"X-Firebase-Auth": "guest-ok"},
    )
    assert guest_action.status_code == 403
    assert guest_action.json()["detail"]["code"] == "guest_endpoint_restricted"

    guest_stream = client.post(
        "/ai/v1/chat/stream",
        json={
            "conversationId": "conv-guest-1",
            "messages": [{"role": "user", "text": "Hello"}],
        },
        headers={"X-Firebase-Auth": "guest-ok"},
    )
    assert guest_stream.status_code == 200
    assert "event: response_start" in guest_stream.text

    from ai import tts as ai_tts

    ai_tts.reset_tts_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeGuestTestKey12345")

    class _FakeTtsResp:
        status_code = 200
        is_success = True

        @staticmethod
        def json():
            import base64

            pcm = b"\x00\x00" * 100
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "data": base64.b64encode(pcm).decode("ascii"),
                                        "mimeType": "audio/L16;rate=24000;channels=1",
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    class _FakeTtsClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return _FakeTtsResp()

    monkeypatch.setattr(ai_tts._get_httpx(), "Client", _FakeTtsClient)
    guest_tts = client.post(
        "/api/assistant/tts",
        json={"text": "Hello from Laterbox"},
        headers={"X-Firebase-Auth": "guest-ok"},
    )
    assert guest_tts.status_code == 200
    assert guest_tts.headers.get("x-laterbox-auth-path") == "firebase_guest"

    # Verified App Check can still access AI manifest cleanly
    valid_appcheck = _mint_appcheck_token(priv1, kid="kid-guest-sep")
    appcheck_ai = client.get("/ai/v1/capabilities/manifest", headers={"X-Firebase-AppCheck": valid_appcheck})
    assert appcheck_ai.status_code == 200
    assert appcheck_ai.headers.get("x-laterbox-auth-path") == "appcheck"

    # Never silently downgrade when an invalid App Check token is supplied alongside a guest token
    no_downgrade = client.get(
        "/search?q=batman",
        headers={"X-Firebase-AppCheck": "bad-appcheck-jwt", "X-Firebase-Auth": "guest-ok"},
    )
    assert no_downgrade.status_code == 401

    # Distinct error classifications: expired, revoked, non-anonymous provider, invalid, missing, disabled, 503 server error
    exp_resp = client.get("/search?q=batman", headers={"X-Firebase-Auth": "guest-expired"})
    assert exp_resp.status_code == 401
    assert exp_resp.json()["detail"]["code"] == "guest_token_expired"

    rev_resp = client.get("/search?q=batman", headers={"X-Firebase-Auth": "guest-revoked"})
    assert rev_resp.status_code == 401
    assert rev_resp.json()["detail"]["code"] == "guest_session_revoked"

    non_anon_resp = client.get("/search?q=batman", headers={"X-Firebase-Auth": "non-anon"})
    assert non_anon_resp.status_code == 401
    assert non_anon_resp.json()["detail"]["code"] == "guest_provider_invalid"

    inv_resp = client.get("/search?q=batman", headers={"X-Firebase-Auth": "garbage"})
    assert inv_resp.status_code == 401
    assert inv_resp.json()["detail"]["code"] == "guest_token_invalid"

    assert client.get("/search?q=batman").status_code == 401

    # Unconfigured Firebase Admin on server returns 503 (never 401)
    from fastapi import HTTPException

    def _raise_503():
        raise HTTPException(status_code=503, detail="not configured")

    monkeypatch.setattr(config_auth, "get_firebase_app", _raise_503)
    unconfigured = client.get("/search?q=batman", headers={"X-Firebase-Auth": "guest-ok"})
    assert unconfigured.status_code == 503
    assert unconfigured.json()["detail"]["code"] == "auth_service_unavailable"


def test_firebase_guest_rate_limits_abuse_controls_updates_and_version_426(monkeypatch):
    security.reset_guest_rate_limits()
    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", "1")
    monkeypatch.setitem(security._GUEST_CATEGORY_LIMITS, "updates", (2, 4, 60.0))

    import updates
    from config import service as config_service
    from config.models import ConfigPayload, VersionPolicy

    monkeypatch.setattr(
        security,
        "verify_firebase_guest_id_token",
        lambda tok: (
            {"uid": tok.split(":", 1)[1], "firebase": {"sign_in_provider": "anonymous"}}
            if tok.startswith("uid:")
            else (_ for _ in ()).throw(
                __import__("fastapi").HTTPException(status_code=401, detail={"code": "guest_token_invalid"})
            )
        ),
    )
    monkeypatch.setattr(
        updates,
        "_get_latest_release_cached",
        lambda repo, force_refresh=False, tag=None: (
            {
                "repository": repo,
                "tag_name": "v1.0.69",
                "version_name": "1.0.69",
                "target_version_code": 202,
                "name": "Laterbox v1.0.69",
                "body": "Notes",
                "assets": [{"id": 99, "name": "Laterbox.apk", "size": 100, "download_path": "/updates/laterbox/assets/99/download-url"}],
            },
            "hit",
        ),
    )
    monkeypatch.setattr(updates, "_resolve_asset_redirect_url", lambda repo, asset_id: "https://objects.githubusercontent.com/test.apk")

    client = TestClient(api.app)

    # Updater metadata and asset download-url succeed with guest auth and respect per-UID and per-IP limits
    assert client.get("/updates/laterbox/latest", headers={"X-Firebase-Auth": "uid:guest1", "X-Real-IP": "1.2.3.4"}).status_code == 200
    assert client.get("/updates/laterbox/assets/99/download-url", headers={"X-Firebase-Auth": "uid:guest1", "X-Real-IP": "1.2.3.4"}).status_code == 200
    uid_limited = client.get("/updates/laterbox/latest", headers={"X-Firebase-Auth": "uid:guest1", "X-Real-IP": "1.2.3.4"})
    assert uid_limited.status_code == 429
    assert uid_limited.headers.get("retry-after") is not None

    # Rotating UID from same IP hits IP cap (4 requests total -> 5th blocked)
    assert client.get("/updates/laterbox/latest", headers={"X-Firebase-Auth": "uid:guest2", "X-Real-IP": "1.2.3.4"}).status_code == 200
    assert client.get("/updates/laterbox/latest", headers={"X-Firebase-Auth": "uid:guest3", "X-Real-IP": "1.2.3.4"}).status_code == 200
    ip_limited = client.get("/updates/laterbox/latest", headers={"X-Firebase-Auth": "uid:guest4", "X-Real-IP": "1.2.3.4"})
    assert ip_limited.status_code == 429

    # Version enforcement (HTTP 426) still enforced on guest auth!
    cfg = ConfigPayload(
        versionPolicy=VersionPolicy(
            minimumSupportedVersionCode=200,
            recommendedVersionCode=202,
            enforcementEnabled=True,
            enforcementMode="enforce",
            minimumSupportedTag="v1.0.67",
            recommendedTag="v1.0.69",
        )
    )
    monkeypatch.setattr(config_service, "get_enforcement_version_policy_if_configured", lambda: cfg.versionPolicy)
    eng = api.MovieBoxEngine.get_instance()
    monkeypatch.setattr(eng, "search", lambda query, page=1, per_page=20: {"query": query, "results": []})

    blocked_426 = client.get(
        "/search?q=dune",
        headers={"X-Firebase-Auth": "uid:fresh", "X-Laterbox-Version-Code": "66", "X-Real-IP": "9.9.9.9"},
    )
    assert blocked_426.status_code == 426
    assert blocked_426.json()["detail"]["code"] == "UNSUPPORTED_APP_VERSION"

    # Brute-force bad token attempts trigger auth failure rate limit (429)
    for _ in range(security._GUEST_FAILURE_MAX_ATTEMPTS):
        assert client.get("/search?q=dune", headers={"X-Firebase-Auth": "bad", "X-Real-IP": "8.8.8.8"}).status_code == 401
    brute_limited = client.get("/search?q=dune", headers={"X-Firebase-Auth": "bad", "X-Real-IP": "8.8.8.8"})
    assert brute_limited.status_code == 429
    assert brute_limited.json()["detail"]["code"] == "auth_rate_limited"


def test_guest_ai_routes_enforce_dedicated_rate_limits(monkeypatch):
    security.reset_guest_rate_limits()
    assert security._GUEST_CATEGORY_LIMITS["ai_manifest"] == (30, 60, 60.0)
    assert security._GUEST_CATEGORY_LIMITS["chat"] == (20, 40, 60.0)
    assert security._GUEST_CATEGORY_LIMITS["tts"] == (20, 40, 60.0)
    assert "ai_titles" not in security._GUEST_CATEGORY_LIMITS
    assert "ai_action" not in security._GUEST_CATEGORY_LIMITS
    assert ("POST", "/ai/v1/titles/generate") not in security.GUEST_ALLOWED_ROUTES
    assert ("POST", "/ai/v1/chat/action-result") not in security.GUEST_ALLOWED_ROUTES

    monkeypatch.setenv("FIREBASE_PROJECT_NUMBER", "936855916350")
    monkeypatch.setenv("MOVIEBOX_REQUIRE_APPCHECK", "1")
    monkeypatch.setenv("MOVIEBOX_ALLOW_LEGACY_API_KEY", "0")
    monkeypatch.setenv("MOVIEBOX_ALLOW_GUEST_AUTH", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setitem(security._GUEST_CATEGORY_LIMITS, "ai_manifest", (2, 4, 60.0))

    monkeypatch.setattr(
        security,
        "verify_firebase_guest_id_token",
        lambda tok: {"uid": tok.split(":", 1)[1], "firebase": {"sign_in_provider": "anonymous"}},
    )

    client = TestClient(api.app)
    headers = {"X-Firebase-Auth": "uid:ai-guest-1", "X-Real-IP": "5.6.7.8"}

    # Closed AI routes fail closed with 403 before consuming guest rate limits
    assert client.post(
        "/ai/v1/titles/generate",
        json={"firstUserMessage": "Find sci-fi"},
        headers=headers,
    ).status_code == 403
    assert client.post(
        "/ai/v1/chat/action-result",
        json={"conversationId": "c1", "actionType": "OPEN_MOVIES_HOME", "status": "executed"},
        headers=headers,
    ).status_code == 403

    # ai_manifest has its own dedicated bucket (2 per UID, 3rd returns 429 with Retry-After)
    for _ in range(2):
        assert client.get("/ai/v1/capabilities/manifest", headers=headers).status_code == 200
    r_manifest_limit = client.get("/ai/v1/capabilities/manifest", headers=headers)
    assert r_manifest_limit.status_code == 429
    assert r_manifest_limit.headers.get("retry-after") is not None
